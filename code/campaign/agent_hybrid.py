"""Hybrid agent: deterministic rules for every case, a local (or free) model only where it adds value.

* rules.decide() always runs and produces edits + all text fields.
* classify() picks the cases that need judgement (creative requirements, bespoke questions).
  Only those go to the model, which returns ONLY typed edits with verbatim quotes or evidence IDs.
* Model edits are merged with rule edits and validated by the pipeline; ungrounded or unknown-target
  edits are rejected and recorded in the trace. If the model is unavailable or fails, the case keeps
  the rules output (fallback) and the trace says so.
* Media is described once per asset by the vision model (images directly, videos as timestamped
  frames), cached, and the vision model is unloaded before the text model runs.

Escalation tier (free Gemini, optional): used only where the local model struggles.
* Disagreement queue: when the local model's accepted edits change the funded plan relative to the rules,
  the case is queued and, if Gemini quota (or a cached review) is available, Gemini reviews the dispute.
  The verdict is recorded; allocations stay with the rules (MODEL_ALLOC_EDITS=1 applies local edits that
  Gemini confirms). Without a review, DISAGREE_DEFAULT applies (rules by default). See code/runs/benchmark_qwen3_8b_samples_nomedia.json.
* Local failure: if the local model errors on a flagged case, Gemini is asked instead.
* Media: if the local vision model fails on an asset, Gemini describes it (videos natively).
Gemini is never called for routine cases. Out of quota, no key, LLM_OFFLINE=1 or GEMINI_DISABLE=1 all
degrade to the local/rules result; nothing blocks the output. The queue is written to
code/runs/disagreement_queue.jsonl.

Trace field `decision_source` states, per case, what was deterministic, cached or model-assisted.
"""
from __future__ import annotations

import copy
import json
import mimetypes
import re
import os
import shutil
import subprocess
import tempfile
import threading
from pathlib import Path
from typing import Optional

from pydantic import BaseModel, Field

from . import creative, rules
from .agent_llm import FlatEdit, MediaDescription
from .context import CaseContext
from .engine import apply_unit_values
from .llm import LLMClient, Part
from .solver import SetUnitValue, solve

PROMPTS = Path(__file__).resolve().parents[1] / "prompts"
DATASET = Path(__file__).resolve().parents[2] / "dataset"
FRAMES = Path(__file__).resolve().parents[1] / "cache" / "frames"
SHEETS = Path(__file__).resolve().parents[1] / "cache" / "handoff_sheets"   # shipped in code.zip for exact replay
QUEUE = Path(__file__).resolve().parents[1] / "runs" / "disagreement_queue.jsonl"
GEMINI_DEFAULT_MODELS = "gemini-3.8-flash,gemini-3.7-flash,gemini-3.6-flash,gemini-3.5-flash-lite"


class Treatment(BaseModel):
    element: str
    treatment: str


class HandoffCheck(BaseModel):
    visible_details: str = Field(description="What is visibly in the image that bears on the requirement.")
    meets_requirement: str = Field(description='"yes", "no" or "unclear"')


IMAGE_EXT = {".jpg", ".jpeg", ".png", ".webp"}
VIDEO_EXT = {".mp4", ".mov", ".webm"}


class LocalEdits(BaseModel):
    question_reading: str = Field(description="One sentence: the special rules the question states, quoted.")
    edits: list[FlatEdit]


def _fmt(x):
    if x is None:
        return "null"
    return f"{x:g}" if isinstance(x, float) else str(x)


def compact_case(ctx: CaseContext, rule_out: dict, media: dict) -> str:
    r = ctx.req
    lines = [f"QUESTION: {r['question']}",
             f"objective={r['objective']} success_event={r['success_event']} budget=${r['budget_usd']} as_of={r['as_of']} "
             f"secondary={r['secondary_metric']} {r['secondary_operator']} {r['secondary_limit_pct']}%",
             "CELLS (ad/scope: eligible, spend, outcomes, primary, secondary, meets_limit, cap):"]
    for c in ctx.cells:
        lines.append(f"- {c.ad_id}/{c.scope_id}: eligible={int(c.eligible)} spend={_fmt(c.spend_usd)} "
                     f"outcomes={_fmt(c.outcomes)}({c.outcome_status}) primary={_fmt(c.primary.value)} "
                     f"secondary={_fmt(c.secondary.value)}%({c.secondary.status}) meets={c.meets_limit} cap={_fmt(c.cap)}")
    if ctx.limits:
        lines.append("AD LIMIT NOTES (id scope/ad $max effective: reason):")
        for l in ctx.limits:
            lines.append(f"- {l['limit_id']} {l['scope_id']}/{l['ad_id']} ${_fmt(l['max_spend_usd'])} {l['effective_on']}: {l['reason']}")
    ads = {c.ad_id for c in ctx.cells}
    lines.append("ADS:")
    for a in sorted(ads):
        ad = ctx.ads.get(a, {})
        lines.append(f"- {a}: copy=\"{(ad.get('ad_copy') or '')[:220]}\" cta=\"{ad.get('cta') or ''}\"")
        d = media.get(a)
        if d and not d.get("error"):
            lines.append(f"  media: {d.get('summary', '')[:300]} | framing: {d.get('framing_notes', '')[:200]} | "
                         f"text: {'; '.join(d.get('on_screen_text', []))[:200]}")
    if rule_out.get("edits"):
        lines.append("ALREADY APPLIED BY RULES (do not repeat): " +
                     json.dumps([{k: v for k, v in e.items() if k in ("op", "ad_id", "n", "usd", "ad_ids")} for e in rule_out["edits"]]))
    return "\n".join(lines)


class HybridAgent:
    accepts_feedback = False

    def __init__(self, ds, text_client: Optional[LLMClient] = None, vision_client: Optional[LLMClient] = None):
        self.ds = ds
        self.enabled = os.environ.get("LLM_DISABLE") != "1"
        self.text = text_client or LLMClient()
        vm = os.environ.get("LLM_VISION_MODEL") or ("qwen3-vl:4b" if self.text.provider == "ollama" else self.text.model)
        self.vision = vision_client or LLMClient()
        self.vision.models = [vm]
        self.vision.model = vm
        self.vision.num_ctx = int(os.environ.get("VISION_NUM_CTX", "16384"))   # 8 video frames need > 8k
        self.system = (PROMPTS / "local_edits_system.md").read_text(encoding="utf-8")
        self.media_system = (PROMPTS / "media_system.md").read_text(encoding="utf-8")
        self._media_lock = threading.Lock()
        self._model_lock = threading.Lock()       # one model call at a time on a laptop
        self.review_system = (PROMPTS / "review_edits_system.md").read_text(encoding="utf-8")
        self.handoff_system = (PROMPTS / "handoff_check_system.md").read_text(encoding="utf-8")
        self.reviewer: Optional[LLMClient] = None
        if self.enabled and os.environ.get("GEMINI_DISABLE") != "1" and self.text.provider != "gemini":
            gm = [m.strip() for m in os.environ.get("GEMINI_MODELS", GEMINI_DEFAULT_MODELS).split(",") if m.strip()]
            self.reviewer = LLMClient(provider="gemini", models=gm)
        self.disagree_default = os.environ.get("DISAGREE_DEFAULT", "rules")
        self.creative_system = (PROMPTS / "creative_system.md").read_text(encoding="utf-8")
        self.treatment_system = (PROMPTS / "treatment_system.md").read_text(encoding="utf-8")
        self.creative_enabled = os.environ.get("CREATIVE_DISABLE") != "1"
        self._memo: dict = {}
        self._memo_val: dict = {}
        self._memo_lock = threading.Lock()
        self.queue: list[dict] = []
        self._queue_lock = threading.Lock()
        self.name = f"hybrid(rules + {self.text.provider}/{self.text.model}" + (
            f" + review gemini/{self.reviewer.model})" if self.reviewer else ")")

    def write_usage(self, n):
        self.text.ledger.extend(self.vision.ledger)
        if self.reviewer:
            self.text.ledger.extend(self.reviewer.ledger)
        self.text.write_usage(n)
        QUEUE.parent.mkdir(parents=True, exist_ok=True)
        with open(QUEUE, "w", encoding="utf-8", newline="\n") as f:
            for q in sorted(self.queue, key=lambda q: q["case_id"]):
                f.write(json.dumps(q, ensure_ascii=False) + "\n")

    # ---------------------------------------------------------- helpers
    @staticmethod
    def _plan(ctx: CaseContext, raw: list) -> tuple[tuple, list]:
        """Solve on a copy with these edits; returns (normalised allocation, rejected edits)."""
        from .pipeline import parse_edits
        ok, rej = parse_edits(raw, ctx)
        cells = copy.deepcopy(ctx.cells)
        apply_unit_values(cells, {e.ad_id: e.usd for e in ok if isinstance(e, SetUnitValue)}, ctx.req["objective"])
        allocs, _, _, _ = solve(cells, float(ctx.req["budget_usd"]), ctx.req["objective"], ok)
        return tuple(sorted((a["ad_variant_id"], a["scope"]["scope_id"], round(float(a["allocation_usd"]), 2))
                            for a in allocs)), rej

    @staticmethod
    def _new_edits(res_edits, have: set, source: str) -> list[dict]:
        added = []
        for e in res_edits:
            d = {k: v for k, v in e.model_dump().items() if v is not None}
            if (d["op"], d.get("ad_id"), d.get("scope_id")) not in have:
                d["source"] = source
                added.append(d)
        return added

    def _call(self, client: LLMClient, system: str, prompt: str, case_id: str, tag: str):
        n_before = len(client.ledger)
        res, usage = client.generate(system=system, parts=[Part(text=prompt)], schema=LocalEdits,
                                     tag=tag, case_id=case_id, max_output_tokens=1024)
        rec = client.ledger[n_before] if len(client.ledger) > n_before else {}
        return res, usage, f"{client.provider}/{rec.get('model', client.model)}", "cache" if rec.get("from_cache") else "fresh"

    # ---------------------------------------------------------- media
    _ffmpeg_exe: Optional[str] = None

    @classmethod
    def ffmpeg(cls) -> Optional[str]:
        """First ffmpeg that actually runs: $FFMPEG, imageio-ffmpeg's bundled binary, then PATH."""
        if cls._ffmpeg_exe is None:
            cands = [os.environ.get("FFMPEG")]
            try:
                import imageio_ffmpeg
                cands.append(imageio_ffmpeg.get_ffmpeg_exe())
            except Exception:  # noqa: BLE001
                pass
            cands.append(shutil.which("ffmpeg"))
            cls._ffmpeg_exe = ""
            for c in filter(None, cands):
                try:
                    if subprocess.run([c, "-version"], capture_output=True, timeout=20).returncode == 0:
                        cls._ffmpeg_exe = c
                        break
                except (OSError, subprocess.TimeoutExpired):
                    continue
        return cls._ffmpeg_exe or None

    def _frames(self, video: Path, n: int = 8) -> list[tuple[str, Path]]:
        out = FRAMES / video.stem
        out.mkdir(parents=True, exist_ok=True)
        got = sorted(out.glob("f_*.jpg"))
        if not got:
            exe = self.ffmpeg()
            if not exe:
                return []
            subprocess.run([exe, "-loglevel", "error", "-i", str(video), "-vf", "fps=1,scale=448:-2",
                            "-frames:v", str(n), str(out / "f_%02d.jpg")], check=False)
            got = sorted(out.glob("f_*.jpg"))
        return [(f"00:{i:02d}", p) for i, p in enumerate(got)]

    def describe(self, rel: str, case_id: str) -> dict:
        """Memoised per asset for the run (failures included, so a failing asset is not retried per case)."""
        with self._memo_lock:
            ev = self._memo.get(rel)
            if ev is None:
                ev = self._memo[rel] = threading.Event()
                owner = True
            else:
                owner = False
        if not owner:
            ev.wait()
            r = self._memo_val[rel]
            if isinstance(r, Exception):
                raise r
            return r
        try:
            r = self._describe(rel, case_id)
        except Exception as e:  # noqa: BLE001
            r = e
        self._memo_val[rel] = r
        ev.set()
        if isinstance(r, Exception):
            raise r
        return r

    def _describe(self, rel: str, case_id: str) -> dict:
        """rel may hold several newline-separated paths (carousel ads); up to three are described."""
        paths = [x.strip() for x in rel.splitlines() if x.strip()]
        if len(paths) > 1:
            descs = []
            for x in paths[:3]:
                try:
                    descs.append(self.describe(x, case_id))
                except Exception as e:  # noqa: BLE001
                    descs.append({"error": str(e)[:120]})
            ok = [d for d in descs if not d.get("error")]
            if not ok:
                return descs[0]
            return {"summary": " | ".join(f"card {i + 1}: {d['summary']}" for i, d in enumerate(ok)),
                    "timeline": [], "on_screen_text": [t for d in ok for t in d.get("on_screen_text", [])],
                    "people_objects_setting": [t for d in ok for t in d.get("people_objects_setting", [])],
                    "framing_notes": " | ".join(d.get("framing_notes", "") for d in ok), "cards": len(paths)}
        p = DATASET / rel
        if not p.exists():
            return {"error": f"missing {rel}"}
        mime = mimetypes.guess_type(p.name)[0] or ""
        local_err = None
        try:
            parts = []
            if mime.startswith("video/") and self.reviewer is not None and os.environ.get("VISION_LOCAL_VIDEO") != "1":
                # benchmark: local qwen3-vl failed on video (context/runaway reasoning); Gemini reads it natively
                raise RuntimeError("video routed to Gemini (VISION_LOCAL_VIDEO=1 to try locally)")
            if mime.startswith("video/"):
                frames = self._frames(p)
                if not frames:
                    raise RuntimeError("ffmpeg not available for video frames")
                for ts, fp in frames:
                    parts += [Part(text=f"Frame at {ts} (one frame per second from the start):"),
                              Part(path=str(fp), mime="image/jpeg")]
            else:
                parts.append(Part(path=str(p), mime=mime))
            parts.append(Part(text=f"Describe this ad creative ({p.name})."))
            with self._media_lock:
                # qwen3-vl reasons before answering even with think=false; leave room for both
                d, _ = self.vision.generate(system=self.media_system, parts=parts, schema=MediaDescription,
                                            tag="describe_media", case_id=case_id,
                                            max_output_tokens=int(os.environ.get("VISION_MAX_TOKENS", "3072")))
            out = d.model_dump()
            if out.get("summary", "").strip():
                out["described_by"] = f"{self.vision.provider}/{self.vision.model}"
                return out
            local_err = "empty description"
        except Exception as e:  # noqa: BLE001
            local_err = f"{type(e).__name__}: {str(e)[:120]}"
        if self.reviewer is None:
            raise RuntimeError(f"local vision failed: {local_err}")
        # escalate: Gemini reads the original file (videos natively)
        parts = [Part(path=str(p), mime=mime), Part(text=f"Describe this ad creative ({p.name}).")]
        # same request shape as the earlier Gemini agent, so its cached descriptions replay without quota
        d, _ = self.reviewer.generate(system=self.media_system, parts=parts, schema=MediaDescription,
                                      tag="describe_media_review", case_id=case_id)
        out = d.model_dump()
        out["described_by"] = f"gemini/{self.reviewer.model} (local vision: {local_err})"
        return out

    # ---------------------------------------------------------- decide
    def _served_sheet(self, rel: str, ad: str, w: tuple) -> Optional[Path]:
        """One contact sheet of frames sampled in order from the served playback window (at most 8, about 1 a second).
        Kept under cache/handoff_sheets so a replay sends the model byte-identical images."""
        out = SHEETS / f"{ad}_{w[0]}_{w[1]}.jpg"
        if out.exists():
            return out
        exe = self.ffmpeg()
        if not exe:
            return None
        SHEETS.mkdir(parents=True, exist_ok=True)
        dur = max(0.001, (w[1] - w[0]) / 1000)
        n = max(1, min(8, int(dur) + 1))
        cols, rows = min(n, 4), (n + 3) // 4
        subprocess.run([exe, "-loglevel", "error", "-y", "-ss", f"{w[0] / 1000:.3f}", "-to", f"{w[1] / 1000:.3f}",
                        "-i", str(DATASET / rel), "-vf",
                        f"fps={n / dur:.4f},scale=320:-2,tile={cols}x{rows}:padding=6:color=white",
                        "-frames:v", "1", str(out)], check=False)
        return out if out.exists() else None

    def _handoff_images(self, ctx: CaseContext, out: dict) -> list:
        """Signed creative handoff vs the served image: the local vision model reads each eligible single-image ad
        against the signed requirement text. An ad is excluded only when it clearly fails ("no") and another eligible
        ad in the same placement clearly passes ("yes"). Videos, carousels and copy-only requirements are skipped
        (copy language is decided deterministically in rules). Results are cached like every model call."""
        checks = []
        if not self.enabled:
            return checks
        for sid, (lid, text) in rules.signed_handoffs(ctx).items():
            if re.search(r"\bbody copy\b", text, re.I):
                continue
            ads = sorted({c.ad_id for c in ctx.cells if c.eligible and c.scope_id == sid})
            verdicts = {}
            for a in ads:
                rel = (ctx.ads.get(a, {}).get("media_path") or "").strip()
                p = DATASET / rel
                video = bool(rel) and "\n" not in rel and p.suffix.lower() in VIDEO_EXT and p.exists()
                if not video and (not rel or "\n" in rel or p.suffix.lower() not in IMAGE_EXT or not p.exists()):
                    verdicts[a] = ("skipped", "not a single image or video")
                    continue
                try:
                    if video:
                        # the local 4B vision model could not read frame sheets reliably (benchmark in log.txt), so a
                        # served video window goes to Gemini only; no Gemini (offline, quota, no key) means no exclusion
                        if os.environ.get("VIDEO_HANDOFF_DISABLE") == "1" or self.reviewer is None:
                            verdicts[a] = ("skipped", "video check needs Gemini")
                            continue
                        cell = next(c for c in ctx.cells if c.ad_id == a and c.scope_id == sid)
                        w = rules.served_window_ms(ctx, cell)
                        sheet = self._served_sheet(rel, a, w) if w else None
                        if sheet is None:
                            verdicts[a] = ("skipped", "no served window")
                            continue
                        def ts(ms):
                            return f"{int(ms // 60000):02d}:{(ms % 60000) / 1000:04.1f}"
                        client, parts, tag = self.reviewer, [
                            Part(path=str(sheet), mime="image/jpeg"),
                            Part(text=f"The image shows frames sampled in order (left to right, top to bottom) from the "
                                      f"served playback window {ts(w[0])}-{ts(w[1])} ({(w[1] - w[0]) / 1000:.1f} s) of a "
                                      f"video ad.\nSigned placement requirement: {text}\nDoes this served window meet it?")
                        ], "handoff_check_video"
                    else:
                        mime = mimetypes.guess_type(p.name)[0] or "image/jpeg"
                        client, parts, tag = self.vision, [
                            Part(path=str(p), mime=mime),
                            Part(text=f"Signed placement requirement: {text}\nDoes this served image meet it?")], "handoff_check"
                    with self._media_lock:
                        r, _ = client.generate(
                            system=self.handoff_system, schema=HandoffCheck, tag=tag,
                            case_id=ctx.req["case_id"], max_output_tokens=int(os.environ.get("VISION_MAX_TOKENS", "3072")),
                            parts=parts)
                    v = (r.meets_requirement or "").strip().lower()
                    verdicts[a] = (v if v in ("yes", "no", "unclear") else "unclear", r.visible_details.strip())
                except Exception as e:  # noqa: BLE001  (offline cache miss, model down): no exclusion
                    verdicts[a] = ("error", f"{type(e).__name__}: {str(e)[:100]}")
            passing = [a for a, (v, _) in verdicts.items() if v == "yes"]
            failing = [a for a, (v, _) in verdicts.items() if v == "no"]
            acted = bool(passing and failing)
            checks.append({"scope_id": sid, "limit_id": lid, "requirement": text, "acted": acted,
                           "verdicts": {a: {"verdict": v, "visible": d} for a, (v, d) in verdicts.items()}})
            if not acted:
                continue
            for a in failing:
                out["edits"].append({"op": "exclude_cell", "ad_id": a, "scope_id": sid, "evidence_id": lid,
                                     "reason": f"served image does not meet signed handoff {lid}"})
            vid = all(Path((ctx.ads[x].get("media_path") or "").split("\n")[0]).suffix.lower() in VIDEO_EXT
                      for x in passing + failing)
            if vid:
                def win(x):
                    cell = next(c for c in ctx.cells if c.ad_id == x and c.scope_id == sid)
                    w = rules.served_window_ms(ctx, cell)
                    from .creative import _ts
                    return f"{_ts(w[0])}–{_ts(w[1])}" if w else "served window"

                req_words = {w for w in re.findall(r"[a-z0-9]+", text.lower()) if len(w) > 3}

                def seen(x):
                    """the observed sentence that speaks to the requirement (ties go to the later, concluding one)"""
                    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", re.sub(r"\s+", " ", verdicts[x][1]))
                             if s.strip()]
                    if not sents:
                        return "no detail recorded"
                    best = max(range(len(sents)), key=lambda i: (len(req_words & set(re.findall(
                        r"[a-z0-9]+", sents[i].lower()))), i))
                    d = sents[best].rstrip(".")
                    return (d[:220].rsplit(" ", 1)[0] + "…") if len(d) > 220 else d
                out["notes"].append(
                    f"Signed handoff {lid} requires: {text.rstrip('.')}. Frames from the served windows: "
                    + "; ".join(f"{x} {win(x)} meets it ({seen(x)})" for x in passing) + "; "
                    + "; ".join(f"{x} {win(x)} does not ({seen(x)})" for x in failing)
                    + f", so {', '.join(failing)} {'is' if len(failing) == 1 else 'are'} excluded from {sid}.")
                for x in passing:
                    out["extra_refs"].append({"source_id": x, "detail": f"Served window {win(x)} meets signed handoff {lid}."})
            else:
                out["notes"].append(f"Signed handoff {lid} requires: {text.rstrip('.')}. The served image of "
                                    f"{', '.join(passing)} meets it; {', '.join(failing)} does not, so "
                                    f"{'it is' if len(failing) == 1 else 'they are'} excluded from {sid}.")
                for x in passing:
                    out["extra_refs"].append({"source_id": x, "detail": f"Served image meets signed handoff {lid}."})
            out["rules"].append("signed_handoff_image")
        return checks

    def _allocate(self, ctx: CaseContext, default: dict) -> dict:
        out = rules.decide(ctx, default, self.ds)
        handoff = self._handoff_images(ctx, out)
        cls = rules.classify(ctx)
        src = {"allocation": "deterministic engine", "family": cls["family"], "rules": list(out["rules"]),
               "model": None, "model_response": None, "why_model": cls["why"]}
        out["decision_source"] = src
        if handoff:
            src["signed_handoff_check"] = handoff
        if not (self.enabled and cls["needs_llm"]):
            src["model"] = "not used (" + ("disabled" if not self.enabled else "rules cover this case") + ")"
            return out
        cid = ctx.req["case_id"]
        media, local_err, res = {}, None, None
        try:
            for a in {c.ad_id for c in ctx.cells}:
                mp = ctx.ads.get(a, {}).get("media_path")
                if mp:
                    media[a] = self.describe(mp, cid)
            if media and self.text.provider == "ollama" and self.vision.model != self.text.model:
                self.vision.unload()
            prompt = compact_case(ctx, out, media)
            with self._model_lock:
                res, usage, src["model"], src["model_response"] = self._call(
                    self.text, self.system, prompt, cid, "local_edits")
            out["usage"] = [{"tag": "local_edits", **usage}]
        except Exception as e:  # noqa: BLE001  local server down, bad JSON twice, timeout, cache miss offline
            local_err = f"{type(e).__name__}: {str(e)[:120]}"
            src["model"] = f"local model failed ({local_err})"
            prompt = compact_case(ctx, out, {a: d for a, d in media.items() if not d.get("error")})

        have = {(e["op"], e.get("ad_id"), e.get("scope_id")) for e in out["edits"]}
        rules_plan, _ = self._plan(ctx, out["edits"])
        local_added = []
        if res is not None:
            cand = self._new_edits(res.edits, have, "model")
            local_plan, rej = self._plan(ctx, out["edits"] + cand)
            bad = {json.dumps(r["edit"], sort_keys=True) for r in rej}
            local_added = [d for d in cand if json.dumps(d, sort_keys=True) not in bad]
            if rej:
                src["model_rejected"] = rej   # dropped here so the pipeline does not loop on them
            local_plan, _ = self._plan(ctx, out["edits"] + local_added)
            if local_plan == rules_plan:
                # agreement (or no-op edits): keep the local reading, nothing to escalate
                out["edits"] += local_added
                out["question_reading"] = res.question_reading
                src["model_edits"] = len(local_added)
                return out
            reason = "local model changes the funded plan"
        else:
            local_plan = None
            reason = "local model failed"

        # ---- disagreement queue / escalation
        entry = {"case_id": cid, "family": cls["family"], "reason": reason, "local_error": local_err,
                 "rules_plan": rules_plan, "local_plan": local_plan, "local_edits": local_added,
                 "review": None, "resolution": None}
        review = None
        if self.reviewer is not None:
            rprompt = prompt + "\nLOCAL MODEL PROPOSED: " + (json.dumps(local_added) if res is not None
                                                             else "(local model failed; propose edits yourself)")
            try:
                review, rusage, rmodel, rresp = self._call(self.reviewer, self.review_system, rprompt, cid, "review_edits")
                out.setdefault("usage", []).append({"tag": "review_edits", **rusage})
                src["review"] = {"model": rmodel, "response": rresp}
            except Exception as e:  # noqa: BLE001  quota, no key, offline cache miss, network
                entry["review"] = f"unavailable ({type(e).__name__}: {str(e)[:100]})"
                src["review"] = entry["review"]
        if review is not None:
            r_added = self._new_edits(review.edits, have, "review")
            r_plan, rej = self._plan(ctx, out["edits"] + r_added)
            bad = {json.dumps(r["edit"], sort_keys=True) for r in rej}
            r_added = [d for d in r_added if json.dumps(d, sort_keys=True) not in bad]
            r_plan, _ = self._plan(ctx, out["edits"] + r_added)
            verdict = ("agrees with local model" if local_plan is not None and r_plan == local_plan else
                       "agrees with rules" if r_plan == rules_plan else "own reading")
            entry.update(review=src["review"], review_edits=r_added, review_plan=r_plan)
            if verdict == "agrees with local model" and os.environ.get("MODEL_ALLOC_EDITS") == "1":
                # two independent models reach the same grounded plan -> apply it
                out["edits"] += r_added
                out["question_reading"] = review.question_reading
                entry["resolution"] = "reviewed: agrees with local model (applied)"
                src["model_edits"] = len(r_added)
            else:
                # benchmark: single-model allocation edits regressed baseline-correct cases -> keep rules
                # full run: the two "confirmed" edits were both invented block rules (case_122, case_352),
                # so model edits never change allocations unless MODEL_ALLOC_EDITS=1
                entry["resolution"] = f"reviewed: {verdict} (kept rules)"
                src["model_edits"] = 0
        elif res is not None and self.disagree_default == "local":
            out["edits"] += local_added
            out["question_reading"] = res.question_reading
            entry["resolution"] = "unresolved: kept local model (DISAGREE_DEFAULT=local)"
            src["model_edits"] = len(local_added)
        else:
            entry["resolution"] = "unresolved: kept rules"
            src["model_edits"] = 0
        src["disagreement"] = entry["resolution"]
        with self._queue_lock:
            self.queue = [q for q in self.queue if q["case_id"] != cid] + [entry]
        return out

    # ---------------------------------------------------------- creative recommendations
    def __call__(self, ctx: CaseContext, default: dict, feedback=None) -> dict:
        out = self._with_creative(ctx, default)
        try:
            self._treatment(ctx, out)
        except Exception as e:  # noqa: BLE001  never let this step break a case
            out["decision_source"]["treatment"] = f"skipped ({type(e).__name__}: {str(e)[:100]})"
        return out

    def _treatment(self, ctx: CaseContext, out: dict) -> None:
        """Arm B for a proposed test whose change is only stated as a direction (the client's question or request):
        the local text model writes one concrete treatment; code validates it (target ad only, no new numbers or
        offers, differs from the served copy, on topic). Rejected or failed answers leave the deterministic arm."""
        from .proposals import asked_change, treatment_ok
        props = out.get("proposed_comparisons") or []
        # opt-in: on the Mac benchmark qwen3:8b wrote acceptable arm-B treatments for 1 of 4 cases (invented offers,
        # no new line) at 90-190 s a case, so the scored run uses the deterministic treatment in proposals.as_change
        if not (self.enabled and props) or os.environ.get("TREATMENT_MODEL") != "1":
            return
        if props[0].get("varied") and props[0]["varied"] != ["one creative change"]:
            return  # the engine already names a specific change
        target = re.match(r"Current (ad_\d+)", props[0]["arms"][0])
        target = target.group(1) if target else None
        q = ctx.req["question"]
        if not target or re.search(r"\brerun\b", q, re.I):
            return  # a rerun varies the sentence the completed arms differed on (deterministic)
        if any(c.get("ad_variant_id") == target for c in out.get("creative_recommendations") or []):
            return  # an accepted creative recommendation already gives the concrete change
        asked = asked_change(q)
        ad = ctx.ads.get(target, {})
        direction = asked[0] if asked else (f"one change to {target} most likely to raise "
                                            f"{ctx.req.get('success_event') or 'the qualifying outcome'}")
        media = Path((ad.get("media_path") or "").split("\n")[0]).suffix.lower()
        prompt = (f"Change to test: {direction}\nAd: {target}\nMedia type: "
                  f"{'video' if media in VIDEO_EXT else 'image' if media in IMAGE_EXT else 'none'}\n"
                  f"Current copy: {ad.get('ad_copy') or ''}\nCTA: {ad.get('cta') or ''}\n"
                  f"Qualifying outcome: {ctx.req.get('success_event') or ''}\nQuestion from the client: {q}")
        src = out["decision_source"]
        try:
            with self._model_lock:
                n0 = len(self.text.ledger)
                res, usage = self.text.generate(system=self.treatment_system, parts=[Part(text=prompt)],
                                                schema=Treatment, tag="treatment", case_id=ctx.req["case_id"],
                                                max_output_tokens=512)
            out.setdefault("usage", []).append({"tag": "treatment", **usage})
            ok, why = treatment_ok(res.treatment, res.element, target, ctx, asked[0] if asked else None)
            src["treatment"] = {"element": res.element, "treatment": res.treatment, "accepted": ok, "why": why}
            if ok:
                out["proposal_treatment"] = {"target": target, "element": res.element.strip().lower()[:40],
                                             "treatment": res.treatment.strip()}
        except Exception as e:  # noqa: BLE001  offline cache miss, model down: keep the deterministic arm
            src["treatment"] = f"error ({type(e).__name__}: {str(e)[:100]})"

    def _with_creative(self, ctx: CaseContext, default: dict) -> dict:
        out = self._allocate(ctx, default)
        if not (self.enabled and self.creative_enabled and creative.asks_for_creative(ctx.req["question"])
                and not out.get("creative_recommendations")):
            return out
        src = out["decision_source"]
        cid = ctx.req["case_id"]
        media = {}
        want = {c.ad_id for c in ctx.cells} | {a for a in ctx.ads if a in ctx.req["question"]}
        if re.search(r"\b(peer|competitor|rival|their)\b", ctx.req["question"], re.I):
            want |= {a for a, ad in ctx.ads.items() if ad.get("ad_source") not in (None, "", "campaign")}
        for a, ad in ctx.ads.items():
            if a in want and ad.get("media_path"):
                try:
                    media[a] = self.describe(ad["media_path"], cid)
                except Exception as e:  # noqa: BLE001
                    media[a] = {"error": f"{type(e).__name__}: {str(e)[:100]}"}
        if media and self.text.provider == "ollama":
            self.vision.unload()
        try:
            # signed-handoff notes stay out of the creative prompt (they decide eligibility, not creative ideas)
            notes = [n for n in out.get("notes") or [] if not n.startswith(("Signed handoff ", "Test slot check "))]
            prompt = creative.build_prompt(ctx, self.ds, media, notes)
        except Exception as e:  # noqa: BLE001  never let the creative step break a case
            src["creative"] = f"skipped ({type(e).__name__}: {str(e)[:100]})"
            return out
        tried = []
        order = {"local": self.text, "gemini": self.reviewer}
        clients = [order[k.strip()] for k in os.environ.get("CREATIVE_ORDER", "local,gemini").split(",")
                   if order.get(k.strip()) is not None]
        for client in clients:
            try:
                with self._model_lock:
                    n0 = len(client.ledger)
                    res, usage = client.generate(system=self.creative_system, parts=[Part(text=prompt)],
                                                 schema=creative.CreativeRecs, tag="creative", case_id=cid,
                                                 max_output_tokens=1024)
                rec = client.ledger[n0] if len(client.ledger) > n0 else {}
                good, bad = creative.validate(res.recommendations, ctx, self.ds, media, prompt)
                excluded = {e.get("ad_id") for e in out.get("edits") or []
                            if e.get("op") == "exclude_cell" and str(e.get("reason", "")).startswith(
                                ("signed handoff", "served image does not meet signed handoff"))}
                for g in [g for g in good if g.get("ad_variant_id") in excluded]:
                    good.remove(g)
                    bad.append({"rec": g, "error": f"{g.get('ad_variant_id')} is excluded by a signed handoff"})
                tried.append({"model": f"{client.provider}/{rec.get('model', client.model)}",
                              "response": "cache" if rec.get("from_cache") else "fresh",
                              "accepted": len(good), "rejected": bad})
                out.setdefault("usage", []).append({"tag": "creative", **usage})
                if good:
                    src["creative_model_reasons"] = [g.pop("model_reason", None) for g in good]
                    out["creative_recommendations"] = good
                    break
            except Exception as e:  # noqa: BLE001  quota, offline cache miss, bad JSON, server down
                tried.append({"model": client.provider, "error": f"{type(e).__name__}: {str(e)[:100]}"})
        src["creative"] = tried or "not attempted"
        return out
