"""Diff the deterministic default allocation against the 37 worked sample plans."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))

from campaign.data import Dataset, read_requests  # noqa: E402
from campaign.engine import build_cells, default_allocation  # noqa: E402

ds = Dataset.load(ROOT / "dataset")
reqs = {r["case_id"]: r for r in read_requests(ROOT / "dataset" / "sample_marketing_requests.csv")}
gold = {r["case_id"]: r for r in read_requests(ROOT / "dataset" / "sample_output.csv")}

verbose = "-v" in sys.argv
only = [a for a in sys.argv[1:] if a.startswith("case_")]
ok = 0
for cid, req in reqs.items():
    if only and cid not in only:
        continue
    cells = build_cells(ds, req)
    allocs, un, log = default_allocation(cells, float(req["budget_usd"]))
    mine = sorted((a["ad_variant_id"], a["scope"]["scope_id"], float(a["allocation_usd"])) for a in allocs)
    g = json.loads(gold[cid]["allocations_json"])
    theirs = sorted((a["ad_variant_id"], a["scope"]["scope_id"], float(a["allocation_usd"])) for a in g)
    match = mine == theirs
    ok += match
    if not match or verbose:
        print(f"{'OK ' if match else 'BAD'} {cid} {req['objective']} budget={req['budget_usd']}")
        print("   mine  ", mine, "unalloc", un)
        print("   gold  ", theirs, "unalloc", gold[cid]["unallocated_budget_usd"])
        if verbose or only:
            for c in cells:
                print(f"     {c.ad_id}/{c.scope_id} elig={c.eligible} spend={c.spend_usd} outs={c.outcomes}"
                      f"({c.outcome_status}) prim={c.primary.value} sec={c.secondary.value}({c.secondary.status})"
                      f" meets={c.meets_limit} cap={c.cap} [scope {c.scope_cap}, ad {c.ad_cap}]")
print(f"{ok}/{len(only) or len(reqs)} allocations match")

# ---- metric-level comparison
bad = tot = 0
for cid, req in reqs.items():
    cells = {(c.ad_id, c.scope_id): c for c in build_cells(ds, req)}
    for g in json.loads(gold[cid]["decision_metrics_json"]):
        tot += 1
        c = cells.get((g["ad_variant_id"], g["scope"]["scope_id"]))
        if c is None:
            bad += 1; print("METRIC missing cell", cid, g["ad_variant_id"], g["scope"]); continue
        gp, gs = g.get("primary") or {}, g.get("secondary") or {}
        diffs = []
        def ne(a, b):
            if a is None or b is None: return a is not b
            return abs(float(a) - float(b)) > 0.011
        if ne(c.primary.value, gp.get("value")) or c.primary.status != gp.get("status"):
            diffs.append(f"primary mine={c.primary.value}/{c.primary.status} gold={gp.get('value')}/{gp.get('status')}")
        if ne(c.secondary.value, gs.get("value")) or c.secondary.status != gs.get("status") or c.meets_limit != gs.get("meets_limit"):
            diffs.append(f"secondary mine={c.secondary.value}/{c.secondary.status}/{c.meets_limit} gold={gs.get('value')}/{gs.get('status')}/{gs.get('meets_limit')}")
        if diffs:
            bad += 1; print("METRIC", cid, req["objective"], g["ad_variant_id"], g["scope"]["scope_id"], "; ".join(diffs))
print(f"metrics: {tot-bad}/{tot} gold metric entries match")
