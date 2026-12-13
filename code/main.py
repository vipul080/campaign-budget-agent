"""Generate output.csv for every scored marketing request.

Usage (from the repository root):
    python code/main.py                       # scored requests -> output.csv
    python code/main.py --agent mock          # rule-based agent, no API calls
    python code/main.py --requests dataset/sample_marketing_requests.csv --out code/runs/sample_output.csv
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from campaign.data import Dataset, read_requests  # noqa: E402
from campaign.pipeline import run_case  # noqa: E402
from campaign.render import HEADER  # noqa: E402


def get_agent(name: str, ds):
    if name == "mock":
        from campaign import agent_mock
        return agent_mock.decide
    if name == "rules":
        from campaign import rules
        return lambda ctx, default, **kw: rules.decide(ctx, default, ds)
    from campaign.agent_hybrid import HybridAgent
    return HybridAgent(ds)


def preflight(agent_name: str) -> str:
    """Say up front which model tiers this run can actually use, so a run without models is never mistaken for
    the full hybrid agent (model steps that cannot run fall back to the deterministic plan, per case)."""
    import os
    import urllib.request
    if agent_name != "hybrid":
        return f"agent={agent_name}: deterministic rules only, no model calls"
    if os.environ.get("LLM_DISABLE") == "1":
        return "agent=hybrid with LLM_DISABLE=1: model calls switched off, every case uses the deterministic plan"
    lines = ["agent=hybrid"]
    if os.environ.get("LLM_OFFLINE") == "1":
        lines.append("LLM_OFFLINE=1: replaying a local response cache only; no model is called "
                     "(with no cache this equals --agent rules)")
        return "; ".join(lines)
    host = os.environ.get("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
    want = {os.environ.get("LLM_MODEL", "qwen3:8b"), os.environ.get("LLM_VISION_MODEL", "qwen3-vl:4b")}
    try:
        with urllib.request.urlopen(f"{host}/api/tags", timeout=5) as r:
            have = {m["name"] for m in json.loads(r.read().decode()).get("models", [])}
        missing = sorted(want - have)
        lines.append("Ollama reachable" + (f", MISSING {missing} (run: ollama pull ...)" if missing else
                                          f", models {sorted(want)} present"))
    except Exception:  # noqa: BLE001
        lines.append(f"Ollama NOT reachable at {host}: local text and image steps will fall back to the rules")
    key = bool(os.environ.get("GEMINI_API_KEY")) or any(
        ln.startswith("GEMINI_API_KEY=") and len(ln.strip()) > len("GEMINI_API_KEY=")
        for f in (ROOT / ".env",) if f.exists() for ln in f.read_text(encoding="utf-8").splitlines())
    if os.environ.get("GEMINI_DISABLE") == "1":
        lines.append("Gemini disabled: video handoff checks and review fall back to the rules")
    else:
        lines.append("Gemini key " + ("found" if key else "NOT found: video handoff checks and review fall back "
                                                         "to the rules"))
    return "; ".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--requests", default=str(ROOT / "dataset" / "marketing_requests.csv"))
    ap.add_argument("--dataset", default=str(ROOT / "dataset"))
    ap.add_argument("--out", default=str(ROOT / "output.csv"))
    ap.add_argument("--traces", default=str(Path(__file__).resolve().parent / "traces"))
    ap.add_argument("--agent", default="hybrid", choices=["hybrid", "rules", "mock"],
                    help="hybrid: rules + local/remote LLM only where classify() says it adds value")
    ap.add_argument("--cases", nargs="*", help="only these case_ids (debugging)")
    ap.add_argument("--workers", type=int, default=4, help="parallel cases; requests stay paced by LLM_RPM")
    args = ap.parse_args(argv)

    ds = Dataset.load(Path(args.dataset))
    reqs = read_requests(Path(args.requests))
    if args.cases:
        reqs = [r for r in reqs if r["case_id"] in set(args.cases)]
    agent = get_agent(args.agent, ds)
    print(preflight(args.agent), file=sys.stderr)
    tdir = Path(args.traces)
    tdir.mkdir(parents=True, exist_ok=True)
    from concurrent.futures import ThreadPoolExecutor, as_completed
    from campaign.llm import DailyQuotaExhausted

    def one(req):
        row, trace = run_case(ds, req, agent)
        (tdir / f"{req['case_id']}.json").write_text(json.dumps(trace, ensure_ascii=False, indent=1, default=str),
                                                    encoding="utf-8")
        return req["case_id"], row

    results, errors = {}, {}
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as ex:
        futs = {ex.submit(one, r): r["case_id"] for r in reqs}
        for fut in as_completed(futs):
            cid = futs[fut]
            try:
                results[cid] = fut.result()[1]
            except DailyQuotaExhausted as e:
                errors[cid] = f"daily quota exhausted: {e}"
                for f in futs:
                    f.cancel()
            except Exception as e:  # noqa: BLE001
                errors[cid] = f"{type(e).__name__}: {e}"[:300]
            done = len(results) + len(errors)
            if done % 25 == 0 or done == len(reqs):
                print(f"{len(results)}/{len(reqs)} cases done, {len(errors)} failed", file=sys.stderr)
    if hasattr(agent, "write_usage"):
        agent.write_usage(len(reqs))
    if errors:
        for cid, e in sorted(errors.items())[:10]:
            print(f"  {cid}: {e}", file=sys.stderr)
        print(f"{len(errors)} cases did not finish; output.csv was NOT written. Responses so far are cached, "
              "so rerunning the same command resumes where it stopped.", file=sys.stderr)
        return 2
    rows = [results[r["case_id"]] for r in reqs]
    with open(args.out, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=HEADER, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {len(rows)} rows to {args.out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
