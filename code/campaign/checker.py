"""Proof checker: hard rules every output row must satisfy.

Used twice: inside the pipeline (reject and retry) and by the evaluator.
Each check returns (name, ok, detail).
"""
from __future__ import annotations

import json
from typing import Any

from .context import CaseContext

STATUSES = {"confirmed", "pending", "unavailable", "partial_window", "projected"}


def check_row(ctx: CaseContext, row: dict) -> list[tuple[str, bool, str]]:
    req = ctx.req
    out: list[tuple[str, bool, str]] = []
    add = lambda n, ok, d="": out.append((n, bool(ok), d))
    budget = float(req["budget_usd"])
    try:
        allocs = json.loads(row["allocations_json"]) if isinstance(row["allocations_json"], str) else row["allocations_json"]
        metrics = json.loads(row["decision_metrics_json"]) if isinstance(row["decision_metrics_json"], str) else row["decision_metrics_json"]
        refs = json.loads(row["evidence_refs_json"]) if isinstance(row["evidence_refs_json"], str) else row["evidence_refs_json"]
        comps = json.loads(row["comparisons_json"]) if isinstance(row["comparisons_json"], str) else row["comparisons_json"]
        creatives = json.loads(row["creative_recommendations_json"]) if isinstance(row["creative_recommendations_json"], str) else row["creative_recommendations_json"]
    except Exception as e:  # noqa: BLE001
        add("json_parses", False, str(e))
        return out
    add("json_parses", True)
    for name, v in (("allocations", allocs), ("metrics", metrics), ("refs", refs), ("comparisons", comps), ("creatives", creatives)):
        add(f"{name}_array_of_objects", isinstance(v, list) and all(isinstance(x, dict) for x in v))

    total = sum(float(a.get("allocation_usd", 0)) for a in allocs)
    un = float(row["unallocated_budget_usd"])
    add("budget_sum", abs(total + un - budget) < 0.011, f"allocated {total} + unallocated {un} vs budget {budget}")
    add("non_negative", all(float(a.get("allocation_usd", 0)) > 0 for a in allocs) and un >= -1e-9)

    scope_use: dict[str, float] = {}
    for a in allocs:
        ad, sid, amt = a.get("ad_variant_id"), (a.get("scope") or {}).get("scope_id"), float(a.get("allocation_usd", 0))
        c = ctx.cell(ad, sid)
        if c is None:
            add("alloc_cell_exists", False, f"{ad}/{sid} has no delivery evidence in this case")
            continue
        add("alloc_eligible", c.eligible, f"{ad}/{sid} scope eligible={c.eligible}")
        add("alloc_within_cap", c.cap is None or amt <= c.cap + 1e-9, f"{ad}/{sid} ${amt} vs cap {c.cap}")
        add("alloc_guardrail_confirmed", c.meets_limit is True,
            f"{ad}/{sid} secondary {c.secondary.value} ({c.secondary.status}) meets={c.meets_limit}")
        add("alloc_primary_confirmed", c.outcome_status == "confirmed", f"{ad}/{sid} outcomes {c.outcome_status}")
        scope_use[sid] = scope_use.get(sid, 0) + amt
    for sid, used in scope_use.items():
        s = next((s for s in ctx.scopes if s["scope_id"] == sid), None)
        cap = s and s["max_spend_usd"]
        add("scope_cap", cap is None or used <= cap + 1e-9, f"{sid} ${used} vs scope cap {cap}")

    for m in metrics:
        for k in ("primary", "secondary"):
            st = (m.get(k) or {}).get("status")
            add("metric_status_vocab", st in STATUSES, f"{m.get('ad_variant_id')} {k} status {st}")
            v = (m.get(k) or {}).get("value")
            add("pending_is_null", not (st in ("pending", "unavailable") and v is not None),
                f"{m.get('ad_variant_id')} {k} {st} value {v}")
    ref_ids = [r.get("source_id") for r in refs]
    bad = [r for r in ref_ids if r not in ctx.evidence_ids]
    add("refs_visible_at_cutoff", not bad, f"refs not in the case evidence visible at {req['as_of']}: {bad}" if bad else "")
    add("refs_nonempty", len(ref_ids) > 0)
    for cmp in comps:
        if cmp.get("status") == "analyzed":
            add("analyzed_comparison_visible", cmp.get("comparison_id") in ctx.evidence_ids, str(cmp.get("comparison_id")))
        for k in ("arms", "varied", "held_fixed"):
            add("comparison_lists", isinstance(cmp.get(k), list) and all(isinstance(x, str) for x in cmp.get(k) or []),
                f"{cmp.get('comparison_id')} {k}")
        if cmp.get("status") == "proposed":
            add("proposed_has_rule", bool(cmp.get("decision_rule")), "proposed test needs a decision_rule")
    add("rationale_present", bool((row.get("rationale") or "").strip()))
    return out


def failures(checks) -> list[tuple[str, bool, str]]:
    return [c for c in checks if not c[1]]
