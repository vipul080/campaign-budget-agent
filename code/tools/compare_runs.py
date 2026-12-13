"""Compare a candidate run with the known-good deterministic run and the worked samples.

    python code/tools/compare_runs.py CANDIDATE.csv CANDIDATE_TRACES_DIR [BASELINE.csv] [SAMPLE_RUN.csv]

Reports allocation changes vs the baseline, creative-recommendation coverage, grounding failures
(rejected model edits / creative recommendations), unresolved disagreements and model fallbacks, and
the 37 worked samples against gold. Writes code/runs/compare_report.md.
"""
from __future__ import annotations

import csv
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))
from campaign.creative import asks_for_creative  # noqa: E402


def rows(p):
    return {r["case_id"]: r for r in csv.DictReader(open(p, encoding="utf-8"))}


def alloc(r):
    return sorted((a["ad_variant_id"], a["scope"]["scope_id"], float(a["allocation_usd"])) for a in json.loads(r["allocations_json"]))


def main():
    cand_p, tdir = Path(sys.argv[1]), Path(sys.argv[2])
    base_p = Path(sys.argv[3]) if len(sys.argv) > 3 else ROOT / "code" / "runs" / "rules_output_safe.csv"
    samp_p = Path(sys.argv[4]) if len(sys.argv) > 4 else None
    cand, base = rows(cand_p), rows(base_p)
    reqs = rows(ROOT / "dataset" / "marketing_requests.csv")
    L = [f"# Run comparison: `{cand_p.name}` vs `{base_p.name}`", ""]
    missing = sorted(set(reqs) - set(cand))
    L += [f"- Rows: {len(cand)} (scored requests {len(reqs)}; missing {len(missing)}{': ' + ', '.join(missing[:10]) if missing else ''})"]

    changed = [c for c in reqs if c in cand and alloc(cand[c]) != alloc(base[c])]
    un_changed = [c for c in reqs if c in cand and cand[c]["unallocated_budget_usd"] != base[c]["unallocated_budget_usd"]]
    L += ["", "## Allocation changes vs baseline", "",
          f"- Cases whose allocation differs: **{len(changed)}**; unallocated differs: {len(un_changed)}"]
    for c in changed:
        L.append(f"  - {c}: baseline {alloc(base[c])} -> candidate {alloc(cand[c])}")

    def has_cr(r):
        return bool(json.loads(r["creative_recommendations_json"]))
    asks = [c for c in reqs if asks_for_creative(reqs[c]["question"])]
    L += ["", "## Creative recommendation coverage", "",
          f"- Rows with creative recommendations: baseline {sum(has_cr(base[c]) for c in reqs)}, "
          f"candidate {sum(has_cr(cand[c]) for c in reqs if c in cand)}",
          f"- Questions asking for a creative change: {len(asks)}; covered: baseline "
          f"{sum(has_cr(base[c]) for c in asks)}, candidate {sum(has_cr(cand[c]) for c in asks if c in cand)}"]

    src_counts, cr_by, cr_rej, edit_rej, fallbacks, disagree = Counter(), Counter(), Counter(), 0, Counter(), Counter()
    for c in reqs:
        f = tdir / f"{c}.json"
        if not f.exists():
            continue
        t = json.loads(f.read_text(encoding="utf-8"))
        ag = [s for s in t["steps"] if s["kind"] == "agent"]
        if not ag:
            continue
        src = ag[-1]["output"].get("decision_source") or {}
        m = str(src.get("model"))
        src_counts["model used" if m.startswith(("ollama", "gemini")) else
                   "local model failed" if m.startswith("local model failed") else "rules only"] += 1
        if m.startswith("local model failed"):
            fallbacks[m.split("(")[1].split(":")[0] if "(" in m else m] += 1
        edit_rej += len(src.get("model_rejected") or [])
        if src.get("disagreement"):
            disagree[src["disagreement"]] += 1
        for tr in src.get("creative") or [] if isinstance(src.get("creative"), list) else []:
            if tr.get("accepted"):
                cr_by[tr["model"]] += 1
            for r in tr.get("rejected") or []:
                cr_rej[r["error"].split(":")[0][:60]] += 1
            if tr.get("error"):
                cr_rej["call failed: " + tr["error"].split(":")[0]] += 1
    L += ["", "## Model use, grounding failures and unresolved cases", "",
          "- Decision source: " + ", ".join(f"{k} {v}" for k, v in src_counts.most_common()),
          f"- Model allocation edits rejected by the grounding/schema check: {edit_rej}",
          "- Disagreement outcomes: " + (", ".join(f"{k} {v}" for k, v in disagree.most_common()) or "none"),
          "- Local model failures: " + (", ".join(f"{k} {v}" for k, v in fallbacks.most_common()) or "none"),
          "- Creative recommendations accepted, by model: " + (", ".join(f"{k} {v}" for k, v in cr_by.most_common()) or "none"),
          "- Creative recommendations rejected / failed: " + (", ".join(f"{k} {v}" for k, v in cr_rej.most_common()) or "none")]

    if samp_p and samp_p.exists():
        samp, gold = rows(samp_p), rows(ROOT / "dataset" / "sample_output.csv")
        ok = [c for c in gold if c in samp and alloc(samp[c]) == alloc(gold[c])]
        L += ["", "## Worked samples vs gold", "",
              f"- Allocations matching gold: **{len(ok)}/{len(gold)}**"]
        for c in sorted(set(gold) - set(ok)):
            L.append(f"  - {c}: gold {alloc(gold[c])} vs ours {alloc(samp[c]) if c in samp else 'missing'}")
    out = ROOT / "code" / "runs" / "compare_report.md"
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
