"""Benchmark the vision model on hand-checked creative facts (code/tools/vision_cases.json).

Scores whether descriptions contain the real features (synonym groups), avoid false claims
(hallucination checks) and put timed video facts at the right timestamps. Plausible but generic
descriptions score low.

Usage (repo root):
  GEMINI_DISABLE=1 python code/tools/benchmark_vision.py      # local vision model only
Writes code/runs/benchmark_vision_<model>.json.
"""
from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))

from campaign.agent_hybrid import HybridAgent  # noqa: E402
from campaign.data import Dataset  # noqa: E402


def start_seconds(entry: str):
    m = re.match(r"\s*(\d{1,2}):(\d{2})(?:\.(\d+))?", entry)
    return None if not m else int(m.group(1)) * 60 + int(m.group(2)) + (float("0." + m.group(3)) if m.group(3) else 0)


def score(desc: dict, lab: dict) -> dict:
    text = json.dumps(desc, ensure_ascii=False).lower()
    has = lambda k: re.search(r"(?<![a-z])" + re.escape(k.strip()) + r"(?![a-z])", text) is not None  # noqa: E731
    must = [{"group": g[0], "found": any(has(k) for k in g)} for g in lab.get("must", [])]
    bad = [k for k in lab.get("must_not", []) if has(k)]
    timed = []
    for t in lab.get("timed", []):
        hits = [e for e in desc.get("timeline", []) if any(k in e.lower() for k in t["any"])]
        starts = [start_seconds(e) for e in hits]
        ok = any(s is not None and t["lo"] <= s <= t["hi"] for s in starts)
        timed.append({"fact": t["fact"], "ok": ok, "starts_found": starts})
    return {"must_found": sum(m["found"] for m in must), "must_total": len(must), "missing": [m["group"] for m in must if not m["found"]],
            "hallucinations": bad, "timed": timed}


def main():
    labs = json.loads((ROOT / "code" / "tools" / "vision_cases.json").read_text(encoding="utf-8"))["assets"]
    agent = HybridAgent(Dataset.load(ROOT / "dataset"))
    res = []
    for rel, lab in labs.items():
        t0 = time.time()
        try:
            d = agent.describe(rel, "vision_benchmark")
            err = d.get("error")
        except Exception as e:  # noqa: BLE001
            d, err = {}, f"{type(e).__name__}: {str(e)[:160]}"
        s = score(d, lab) if not err else {"must_found": 0, "must_total": len(lab.get("must", [])), "missing": [],
                                           "hallucinations": [], "timed": []}
        r = {"asset": rel, "seconds": round(time.time() - t0, 1), "error": err, **s, "description": d}
        res.append(r)
        tm = " ".join(f"[{t['fact']}: {'OK' if t['ok'] else 'MISS'} {t['starts_found']}]" for t in s["timed"])
        print(f"{Path(rel).name[:40]:40s} facts {s['must_found']}/{s['must_total']} halluc={s['hallucinations']} "
              f"missing={s['missing']} {tm} t={r['seconds']}s {err or ''}", flush=True)
    ok = [r for r in res if not r["error"]]
    summ = {"model": agent.vision.model, "assets": len(res), "errors": len(res) - len(ok),
            "fact_recall": round(sum(r["must_found"] for r in ok) / max(1, sum(r["must_total"] for r in ok)), 3),
            "assets_with_hallucination": sum(bool(r["hallucinations"]) for r in ok),
            "timed_facts_ok": sum(t["ok"] for r in ok for t in r["timed"]),
            "timed_facts_total": sum(len(r["timed"]) for r in res),
            "avg_seconds": round(sum(r["seconds"] for r in res) / max(1, len(res)), 1)}
    print(json.dumps(summ, indent=1))
    out = ROOT / "code" / "runs" / f"benchmark_vision_{agent.vision.model.replace(':', '_')}.json"
    out.write_text(json.dumps({"summary": summ, "results": res}, indent=1, ensure_ascii=False), encoding="utf-8")
    print("wrote", out)


if __name__ == "__main__":
    main()
