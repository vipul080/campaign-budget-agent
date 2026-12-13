"""Provider-agnostic model client: response cache, pacing, retries and a usage ledger.

Configuration (environment variables; a repo-root .env is read if a variable is unset):
  LLM_PROVIDER     ollama (local, no key) | gemini (free tier) | anthropic
  OLLAMA_HOST      default http://localhost:11434
  OLLAMA_NUM_CTX   context window for local models (default 8192)
  LLM_MODEL        default gemini-3.8-flash / claude-sonnet-5-5
  GEMINI_API_KEY   or ANTHROPIC_API_KEY
  LLM_RPM          requests per minute to pace at (default 8; free-tier limits are per project and unpublished)
  LLM_TIER         free (default for gemini) | paid  -> decides whether recorded cost is $0
  LLM_CACHE_DIR    default code/cache/llm
  LLM_OFFLINE=1    never call the API; a cache miss raises CacheMiss

Reproducibility comes from the cache, not from temperature: every response is
stored under a hash of (provider, model, system prompt, contents incl. media
hashes, schema, generation config). Replaying a run with the cache gives the
same output.csv byte for byte.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import re
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

CODE_DIR = Path(__file__).resolve().parents[1]
ROOT = CODE_DIR.parent

# Published paid-tier list prices (USD per 1M tokens), used only for the
# "equivalent paid cost" column. Source: Gemini API pricing page, read 2026-12-12.
PAID_PRICES = {
    "gemini-3.8-flash": {"input": 0.75, "output": 3.75},
    "gemini-3.6-flash": {"input": 0.75, "output": 3.75},
}


class CacheMiss(RuntimeError):
    pass


class DailyQuotaExhausted(RuntimeError):
    pass


def load_dotenv(path: Path = ROOT / ".env") -> None:
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


@dataclass
class Part:
    text: Optional[str] = None
    path: Optional[str] = None
    mime: Optional[str] = None

    def key(self) -> str:
        if self.text is not None:
            return "t:" + self.text
        data = Path(self.path).read_bytes()
        return f"f:{self.mime}:{hashlib.sha256(data).hexdigest()}"


class _Pacer:
    def __init__(self, rpm: float):
        self.interval = 60.0 / max(rpm, 0.1)
        self.lock = threading.Lock()
        self.next_at = 0.0

    def wait(self):
        with self.lock:
            now = time.time()
            at = max(now, self.next_at)
            self.next_at = at + self.interval
        if at > now:
            time.sleep(at - now)

    def push_back(self, seconds: float):
        with self.lock:
            self.next_at = max(self.next_at, time.time() + seconds)


class LLMClient:
    def __init__(self, provider: Optional[str] = None, models: Optional[list[str]] = None):
        """provider/models override LLM_PROVIDER/LLM_MODEL(S); used for the Gemini review tier."""
        load_dotenv()
        self.provider = (provider or os.environ.get("LLM_PROVIDER", "ollama")).lower()
        same = provider is None or provider.lower() == os.environ.get("LLM_PROVIDER", "ollama").lower()
        self.model = (models[0] if models else None) or (os.environ.get("LLM_MODEL") if same else None) or {
            "gemini": "gemini-3.8-flash", "ollama": "qwen3:8b", "anthropic": "claude-sonnet-5-5"}[self.provider]
        self.tier = os.environ.get("LLM_TIER", {"gemini": "free", "ollama": "local"}.get(self.provider, "paid"))
        self.offline = os.environ.get("LLM_OFFLINE") == "1"
        self.cache_dir = Path(os.environ.get("LLM_CACHE_DIR", CODE_DIR / "cache" / "llm"))
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.pacer = _Pacer(float(os.environ.get("LLM_RPM", "8")))
        self.num_ctx = int(os.environ.get("OLLAMA_NUM_CTX", "8192"))
        self.max_retries = int(os.environ.get("LLM_MAX_RETRIES", "6"))
        self.ledger: list[dict] = []
        self.ledger_lock = threading.Lock()
        self._client = None
        # Model rotation: LLM_MODELS="a,b,c" tries models in order and moves on when one hits its
        # per-model daily quota. Exhausted models are remembered until the quota day (Pacific) changes.
        env_models = [m.strip() for m in os.environ.get("LLM_MODELS", "").split(",") if m.strip()] if same else []
        self.models = list(models or []) or env_models or [self.model]
        self.model = self.models[0]
        self._exhausted_path = self.cache_dir.parent / "exhausted_models.json"
        self._rot_lock = threading.Lock()

    # ------------------------------------------------------------ quota-day bookkeeping
    @staticmethod
    def _quota_day() -> str:
        # RPD quotas reset at midnight Pacific time; UTC-8 is close enough to name the day.
        return time.strftime("%Y-%m-%d", time.gmtime(time.time() - 8 * 3600))

    def _exhausted(self) -> set:
        try:
            d = json.loads(self._exhausted_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return set()
        return set(d.get("models", [])) if d.get("day") == self._quota_day() else set()

    def _mark_exhausted(self, model: str):
        with self._rot_lock:
            ex = self._exhausted() | {model}
            self._exhausted_path.write_text(json.dumps({"day": self._quota_day(), "models": sorted(ex)}), encoding="utf-8")

    # ------------------------------------------------------------ provider clients
    def _gemini(self):
        if self._client is None:
            from google import genai
            key = os.environ.get("GEMINI_API_KEY")
            if not key:
                raise RuntimeError("GEMINI_API_KEY is not set (environment or repo-root .env)")
            self._client = genai.Client(api_key=key)
        return self._client

    def _anthropic(self):
        if self._client is None:
            import anthropic
            self._client = anthropic.Anthropic()
        return self._client

    # ------------------------------------------------------------ public API
    def generate(self, *, system: str, parts: list[Part], schema: Optional[type] = None,
                 tag: str = "", case_id: str = "", max_output_tokens: int = 8192) -> tuple[Any, dict]:
        cfg = {"max_output_tokens": max_output_tokens, "temperature": 0}
        schema_json = schema.model_json_schema() if schema is not None else None
        part_keys = [p.key() for p in parts]

        def key(model):
            return hashlib.sha256(json.dumps({
                "provider": self.provider, "model": model, "system": system,
                "parts": part_keys, "schema": schema_json, "cfg": cfg}, sort_keys=True).encode()).hexdigest()

        # replay: any model in the rotation that already answered this exact request
        for m in self.models:
            h = key(m)
            path = self.cache_dir / f"{h}.json"
            if path.exists():
                rec = json.loads(path.read_text(encoding="utf-8"))
                self._record(rec, case_id, tag, from_cache=True, key=h)
                return self._parse(rec["text"], schema), rec["usage"]
        if self.offline:
            raise CacheMiss(f"no cached response for {tag} {case_id}")
        last = None
        for m in self.models:
            if m in self._exhausted():
                continue
            try:
                text, usage, parsed = self._call_with_retries(m, system, parts, schema, cfg)
            except DailyQuotaExhausted as e:
                self._mark_exhausted(m)
                last = e
                continue
            h = key(m)
            rec = {"provider": self.provider, "model": m, "tier": self.tier, "tag": tag,
                   "case_id": case_id, "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                   "text": text, "usage": usage}
            path = self.cache_dir / f"{h}.json"
            tmp = path.with_suffix(f".{threading.get_ident()}.tmp")
            tmp.write_text(json.dumps(rec, ensure_ascii=False), encoding="utf-8")
            tmp.replace(path)
            self._record(rec, case_id, tag, from_cache=False, key=h)
            return parsed, usage
        raise DailyQuotaExhausted(f"every model in the rotation is out of daily quota: {self.models}") from last

    # ------------------------------------------------------------ internals
    @staticmethod
    def _parse(text: str, schema):
        if schema is None:
            return text
        t = text.strip()
        t = re.sub(r"^```(?:json)?\s*|\s*```$", "", t)
        return schema.model_validate_json(t)

    def _record(self, rec: dict, case_id: str, tag: str, from_cache: bool, key: str = ""):
        u = rec["usage"]
        with self.ledger_lock:
            self.ledger.append({"key": key, "case_id": case_id or rec.get("case_id"), "tag": tag or rec.get("tag"),
                                "provider": rec["provider"], "model": rec["model"], "tier": rec.get("tier"),
                                "from_cache": from_cache, "created": rec.get("created"), **u})

    def _call_with_retries(self, model, system, parts, schema, cfg):
        delay = 5.0
        bad_json = 0
        for attempt in range(self.max_retries + 1):
            self.pacer.wait()
            try:
                if self.provider == "gemini":
                    text, usage = self._call_gemini(model, system, parts, schema, cfg)
                elif self.provider == "ollama":
                    text, usage = self._call_ollama(model, system, parts, schema, cfg)
                else:
                    text, usage = self._call_anthropic(model, system, parts, schema, cfg)
            except DailyQuotaExhausted:
                raise
            except Exception as e:  # noqa: BLE001
                code, retry_after, daily = self._classify(e)
                if daily:
                    raise DailyQuotaExhausted(str(e)[:300]) from e
                if code not in (429, 500, 502, 503, 504) or attempt == self.max_retries:
                    raise
                wait = retry_after if retry_after else delay * (1 + random.random() * 0.25)
                self.pacer.push_back(wait)
                time.sleep(wait)
                delay = min(delay * 2, 120)
                continue
            try:
                return text, usage, self._parse(text, schema)
            except Exception:  # noqa: BLE001  malformed JSON: one more try on the same model
                bad_json += 1
                if bad_json > 1:
                    raise
        raise RuntimeError("retries exhausted")

    def _classify(self, e) -> tuple[Optional[int], Optional[float], bool]:
        """Use the structured google.rpc details: RetryInfo.retryDelay and QuotaFailure quotaIds.

        The quota is treated as exhausted for the day only when every violated quota is a per-day quota.
        """
        code = getattr(e, "code", None) or getattr(e, "status_code", None)
        retry, quota_ids = None, []
        details = getattr(e, "details", None) or {}
        for d in (details.get("error", {}) if isinstance(details, dict) else {}).get("details", []):
            if "retryDelay" in d:
                try:
                    retry = float(str(d["retryDelay"]).rstrip("s")) + 1
                except ValueError:
                    pass
            for v in d.get("violations", []) or []:
                if v.get("quotaId"):
                    quota_ids.append(v["quotaId"])
        if code == 429:
            log = self.cache_dir.parent / "rate_limit_events.jsonl"
            with self.ledger_lock, open(log, "a", encoding="utf-8") as f:
                f.write(json.dumps({"at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "model": self.model,
                                    "quota_ids": quota_ids, "retry_delay_s": retry,
                                    "message": str(getattr(e, "message", e))[:600]}) + "\n")
        daily = code == 429 and bool(quota_ids) and all("PerDay" in q for q in quota_ids)
        return code, retry, daily

    def _call_gemini(self, model, system, parts, schema, cfg):
        from google.genai import types
        contents = []
        for p in parts:
            if p.text is not None:
                contents.append(types.Part.from_text(text=p.text))
            else:
                contents.append(types.Part.from_bytes(data=Path(p.path).read_bytes(), mime_type=p.mime))
        kw = dict(system_instruction=system, temperature=cfg["temperature"],
                  max_output_tokens=cfg["max_output_tokens"])
        if schema is not None:
            kw.update(response_mime_type="application/json", response_schema=schema)
        r = self._gemini().models.generate_content(model=model, contents=contents,
                                                   config=types.GenerateContentConfig(**kw))
        u = r.usage_metadata
        usage = {"input_tokens": u.prompt_token_count or 0, "output_tokens": u.candidates_token_count or 0,
                 "thinking_tokens": u.thoughts_token_count or 0, "total_tokens": u.total_token_count or 0}
        if not r.text:
            raise RuntimeError(f"empty response (finish={r.candidates[0].finish_reason if r.candidates else None})")
        return r.text, usage

    def _call_ollama(self, model, system, parts, schema, cfg):
        """Ollama /api/chat with a JSON-schema `format`. Images are sent as base64; videos must be
        turned into frames by the caller (Ollama has no video input)."""
        import base64
        import urllib.request
        host = os.environ.get("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
        text_parts, images = [], []
        for p in parts:
            if p.text is not None:
                text_parts.append(p.text)
            elif (p.mime or "").startswith("image/"):
                images.append(base64.b64encode(Path(p.path).read_bytes()).decode())
        msg = {"role": "user", "content": "\n\n".join(text_parts)}
        if images:
            msg["images"] = images
        body = {"model": model, "stream": False, "think": False,
                "messages": [{"role": "system", "content": system}, msg],
                "options": {"temperature": 0, "seed": 7, "num_ctx": self.num_ctx,
                            "num_predict": cfg["max_output_tokens"]},
                "keep_alive": os.environ.get("OLLAMA_KEEP_ALIVE", "5m")}
        if schema is not None:
            body["format"] = schema.model_json_schema()
        req = urllib.request.Request(f"{host}/api/chat", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        t0 = time.time()
        try:
            with urllib.request.urlopen(req, timeout=float(os.environ.get("OLLAMA_TIMEOUT", "600"))) as r:
                data = json.loads(r.read().decode())
        except urllib.error.HTTPError as e:
            err = RuntimeError(f"ollama HTTP {e.code}: {e.read().decode()[:300]}")
            err.code = 503 if e.code >= 500 else e.code
            raise err from e
        usage = {"input_tokens": data.get("prompt_eval_count", 0), "output_tokens": data.get("eval_count", 0),
                 "thinking_tokens": 0, "total_tokens": data.get("prompt_eval_count", 0) + data.get("eval_count", 0),
                 "seconds": round(time.time() - t0, 2),
                 "load_seconds": round((data.get("load_duration") or 0) / 1e9, 2)}
        return data["message"]["content"], usage

    def unload(self, model: Optional[str] = None):
        """Free the model's memory now (Ollama keep_alive=0) so two models are never resident together."""
        if self.provider != "ollama":
            return
        import urllib.request
        host = os.environ.get("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
        body = json.dumps({"model": model or self.model, "keep_alive": 0}).encode()
        try:
            urllib.request.urlopen(urllib.request.Request(f"{host}/api/generate", data=body,
                                                          headers={"Content-Type": "application/json"}), timeout=60).read()
        except Exception:  # noqa: BLE001
            pass

    def _call_anthropic(self, model, system, parts, schema, cfg):
        import base64
        content = []
        for p in parts:
            if p.text is not None:
                content.append({"type": "text", "text": p.text})
            elif p.mime.startswith("image/"):
                content.append({"type": "image", "source": {"type": "base64", "media_type": p.mime,
                                                             "data": base64.b64encode(Path(p.path).read_bytes()).decode()}})
            else:
                content.append({"type": "text", "text": f"[{p.mime} attachment omitted: provider has no video input]"})
        if schema is not None:
            content.append({"type": "text", "text": "Return only JSON matching this schema:\n" +
                            json.dumps(schema.model_json_schema())})
        r = self._anthropic().messages.create(model=model, max_tokens=cfg["max_output_tokens"], system=system,
                                              messages=[{"role": "user", "content": content}])
        text = "".join(b.text for b in r.content if getattr(b, "type", "") == "text")
        usage = {"input_tokens": r.usage.input_tokens, "output_tokens": r.usage.output_tokens,
                 "thinking_tokens": 0, "total_tokens": r.usage.input_tokens + r.usage.output_tokens}
        return text, usage

    # ------------------------------------------------------------ usage report
    def write_usage(self, n_requests: int, path: Path = CODE_DIR / "evaluation" / "usage_report.md",
                    ledger_path: Path = CODE_DIR / "evaluation" / "usage_ledger.jsonl") -> None:
        led = self.ledger
        ledger_path.parent.mkdir(parents=True, exist_ok=True)
        with open(ledger_path, "w", encoding="utf-8", newline="\n") as f:
            for r in led:
                f.write(json.dumps(r) + "\n")
        by_model: dict[str, dict] = {}
        seen_keys: set = set()
        reuse = 0
        for r in led:
            if r.get("key") in seen_keys:
                reuse += 1          # same response reused (shared media description or replay); count once
                continue
            seen_keys.add(r.get("key"))
            m = by_model.setdefault(f"{r['provider']}/{r['model']}", {"calls": 0, "fresh": 0, "cached": 0, "in": 0,
                                                                     "out": 0, "think": 0, "tier": r.get("tier")})
            m["calls"] += 1
            m["cached" if r["from_cache"] else "fresh"] += 1
            m["in"] += r["input_tokens"]
            m["out"] += r["output_tokens"]
            m["think"] += r["thinking_tokens"]

        def cost(model_key, m, paid_equiv=False):
            name = model_key.split("/", 1)[1]
            p = PAID_PRICES.get(name)
            if not paid_equiv and m["tier"] in ("free", "local"):
                return 0.0
            if not p:
                return None
            return (m["in"] * p["input"] + (m["out"] + m["think"]) * p["output"]) / 1e6

        lines = ["# Token usage and cost", "",
                 f"Run covering {n_requests} requests. Each distinct model response used by the run is counted once "
                 "with the token counts recorded when the API call was made. 'Fresh' calls were made during this "
                 "invocation; 'from cache' responses were made by an earlier invocation of the same pipeline and "
                 "replayed from the response cache. Thinking tokens are reported separately (billed as output on paid "
                 f"tiers). Shared responses reused by several cases (media descriptions) were reused {{reuse}} times "
                 "and are not double counted.", "",
                 "| Provider/model | Tier | Calls | Fresh API calls | From cache | Input tokens | Output tokens | "
                 "Thinking tokens | Total tokens | Actual cost (USD) | Paid-tier equivalent (USD) |",
                 "|---|---|---|---|---|---|---|---|---|---|---|"]
        tot = {"calls": 0, "in": 0, "out": 0, "think": 0, "cost": 0.0, "equiv": 0.0}
        for k, m in sorted(by_model.items()):
            c, eq = cost(k, m), cost(k, m, True)
            tt = m["in"] + m["out"] + m["think"]
            lines.append(f"| {k} | {m['tier']} | {m['calls']} | {m['fresh']} | {m['cached']} | {m['in']:,} | "
                         f"{m['out']:,} | {m['think']:,} | {tt:,} | {'n/a' if c is None else f'{c:.4f}'} | "
                         f"{'n/a' if eq is None else f'{eq:.4f}'} |")
            tot["calls"] += m["calls"]; tot["in"] += m["in"]; tot["out"] += m["out"]; tot["think"] += m["think"]
            tot["cost"] += c or 0; tot["equiv"] += eq or 0
        tt = tot["in"] + tot["out"] + tot["think"]
        n = max(n_requests, 1)
        lines += ["", "## Totals", "",
                  f"- Model calls: {tot['calls']} ({tot['calls'] / n:.2f} per request)",
                  f"- Input tokens: {tot['in']:,} · output tokens: {tot['out']:,} · thinking tokens: {tot['think']:,}",
                  f"- Total tokens: {tt:,} · average per request: {tt / n:,.0f}",
                  f"- Actual cost: ${tot['cost']:.4f} · per request: ${tot['cost'] / n:.6f}",
                  f"- Paid-tier equivalent: ${tot['equiv']:.4f} · per request: ${tot['equiv'] / n:.6f}", "",
                  "Actual cost is $0: local calls ran on Ollama on the participant's machine and Gemini calls (if any) "
                  "used the free tier with no billing. The paid-tier column applies a published list price to the "
                  "same tokens for comparison only (n/a where the model has no paid price).", "",
                  "Per-call records: `evaluation/usage_ledger.jsonl`."]
        path.write_text("\n".join(lines).replace("{reuse}", str(reuse)) + "\n", encoding="utf-8")
