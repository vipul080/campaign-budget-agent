"""Print the question, cells, limits, comparisons and the produced plan for given case IDs."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))

from campaign.context import build_context  # noqa: E402
from campaign.data import Dataset, read_requests  # noqa: E402

ds = Dataset.load(ROOT / "dataset")
reqs = {r["case_id"]: r for f in ("marketing_requests.csv", "sample_marketing_requests.csv")
        for r in read_requests(ROOT / "dataset" / f)}
trace_dir = Path(sys.argv[sys.argv.index("--traces") + 1]) if "--traces" in sys.argv else ROOT / "code" / "runs" / "mock_traces"
for cid in [a for a in sys.argv[1:] if a.startswith("case_")]:
    req = reqs[cid]
    ctx = build_context(ds, req)
    print("=" * 100)
    print(cid, {k: v for k, v in req.items() if k != "question"})
    print("Q:", req["question"])
    for s in ctx.scopes:
        print(f"  SCOPE {s['scope_id']} elig={s['eligible']} cap={s['max_spend_usd']} {s['region']}/{s['channel']}/{s['os']}/{s['audience']}/{s['language']}")
    for c in ctx.cells:
        print(f"  CELL {c.ad_id}/{c.scope_id} elig={int(c.eligible)} spend={c.spend_usd} outs={c.outcomes}({c.outcome_status}) "
              f"prim={c.primary.value} sec={c.secondary.value}({c.secondary.status} {c.secondary.numerator}/{c.secondary.denominator}) "
              f"meets={c.meets_limit} cap={c.cap} dels={c.delivery_ids}")
    for l in ctx.limits:
        print(f"  LIMIT {l['limit_id']} {l['scope_id']}/{l['ad_id']} ${l['max_spend_usd']} cap={l['remaining_capacity']} eff={l['effective_on']} rep={l['reported_on']} :: {l['reason'][:220]}")
    for cmp in ctx.comparisons:
        print(f"  AB {cmp.comparison_id} rep={cmp.reported_on} flags={cmp.validity_flags}")
        for a in cmp.arms:
            print(f"     {a.arm_id} {a.ad_ids} {a.delivery_ids} spend={a.spend_usd} outs={a.outcomes} prim={a.primary_value} sec={a.secondary_value} meets={a.meets_limit}")
            print(f"        assign: {a.assignment_method[:300]}")
            print(f"        change: {a.changed_element[:300]}")
            print(f"        fixed : {a.held_fixed[:300]}")
    if ctx.hidden_after_cutoff:
        print("  NOT VISIBLE:", ctx.hidden_after_cutoff[:12])
    tp = trace_dir / f"{cid}.json"
    if tp.exists():
        t = json.loads(tp.read_text(encoding="utf-8"))
        print("  PLAN:", t["final_row"]["allocations_json"], "unalloc", t["final_row"]["unallocated_budget_usd"])
        for s in t["steps"]:
            if s["name"] == "final_plan":
                print("  EDITS:", s["edits"])
