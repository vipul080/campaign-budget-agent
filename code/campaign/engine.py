"""Deterministic evidence engine: as_of snapshot, per-cell metrics, caps, default allocation.

A *cell* is one (ad_id, scope_id) pair inside a case. Every number the plan
reports is computed here; the LLM never does arithmetic.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Optional

from .data import Dataset


def _f(x) -> Optional[float]:
    if x is None or x == "":
        return None
    return float(x)


def visible(row: dict, as_of: str, key: str = "reported_on") -> bool:
    return row.get(key) is not None and row[key] <= as_of


@dataclass
class Metric:
    name: str
    value: Optional[float]
    unit: str
    status: str                       # confirmed | pending | unavailable | partial_window | projected
    source_ids: list = field(default_factory=list)
    numerator: Optional[float] = None
    denominator: Optional[float] = None


@dataclass
class Cell:
    case_id: str
    ad_id: str
    scope_id: str
    eligible: bool
    eligibility_reason: str
    delivery_ids: list
    spend_usd: float
    outcomes: Optional[float]
    outcome_status: str
    primary: Metric
    secondary: Metric
    meets_limit: Optional[bool]
    scope_cap: Optional[float]
    ad_cap: Optional[float]
    ad_cap_source: Optional[str]
    cap: Optional[float]
    score: Optional[float]            # higher is better, objective-dependent
    notes: list = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


# ---------------------------------------------------------------- reports

def latest_visible(rows: list[dict], as_of: str) -> Optional[dict]:
    vis = [r for r in rows if visible(r, as_of)]
    if not vis:
        return None
    return sorted(vis, key=lambda r: (r["reported_on"], r.get("report_id", "")))[-1]


def outcome_for_delivery(ds: Dataset, delivery_id: str, event: str, as_of: str):
    rows = [o for o in ds.outcomes_by_delivery.get(delivery_id, [])
            if o["event"] == event and o["stage"] == "outcome"]
    r = latest_visible(rows, as_of)
    if r is None:
        return None, "unavailable", None
    if r["count"] is None or (r["settles_on"] and r["settles_on"] > as_of):
        return None, "pending", r
    return float(r["count"]), "confirmed", r


def secondary_for_delivery(ds: Dataset, delivery_id: str, metric: str, as_of: str):
    rows = [o for o in ds.secondary_by_delivery.get(delivery_id, []) if o["metric"] == metric]
    r = latest_visible(rows, as_of)
    if r is None:
        return None, None, "unavailable", None
    if r["numerator"] is None or (r["settles_on"] and r["settles_on"] > as_of):
        return None, r["denominator"], "pending", r
    return float(r["numerator"]), float(r["denominator"] or 0), "confirmed", r


def ad_limit(ds: Dataset, scope_id: str, ad_id: str, as_of: str):
    rows = [l for l in ds.limits_by_scope.get(scope_id, [])
            if l["ad_id"] == ad_id and visible(l, as_of) and (l["effective_on"] or "") <= as_of]
    if not rows:
        return None, None
    r = sorted(rows, key=lambda l: (l["effective_on"] or "", l["reported_on"], l["limit_id"]))[-1]
    return _f(r["max_spend_usd"]), r


# ---------------------------------------------------------------- cells

def build_cells(ds: Dataset, req: dict) -> list[Cell]:
    as_of = req["as_of"]
    event = req["success_event"]
    sec_name = req["secondary_metric"]
    op = req["secondary_operator"]
    limit = _f(req["secondary_limit_pct"])
    objective = req["objective"]
    value = _f(req.get("outcome_value_usd"))
    incentive = _f(req.get("incentive_cost_usd"))

    cells: list[Cell] = []
    for scope in ds.scopes_by_case.get(req["case_id"], []):
        sid = scope["scope_id"]
        dels = [d for d in ds.deliveries_by_scope.get(sid, []) if d["delivery_date"] <= as_of]
        by_ad: dict[str, list] = {}
        for d in dels:
            by_ad.setdefault(d["ad_id"], []).append(d)
        for ad_id, ds_ in sorted(by_ad.items()):
            spend = sum(d["spend_usd"] or 0 for d in ds_)
            outs, ostat, osrc = 0.0, "confirmed", []
            num, den, sstat, ssrc = 0.0, 0.0, "confirmed", []
            for d in ds_:
                c, st, r = outcome_for_delivery(ds, d["delivery_id"], event, as_of)
                if r is not None:
                    osrc.append(r["report_id"])
                if st != "confirmed":
                    ostat = st if ostat == "confirmed" else ostat
                else:
                    outs += c
                n, dn, st2, r2 = secondary_for_delivery(ds, d["delivery_id"], sec_name, as_of)
                if r2 is not None:
                    ssrc.append(r2["report_id"])
                if st2 != "confirmed":
                    sstat = st2 if sstat == "confirmed" else sstat
                else:
                    num += n
                    den += dn
            # primary
            if ostat != "confirmed":
                pval = None
            elif objective == "cost_per_outcome":
                pval = round(spend / outs, 2) if outs else None
            elif objective == "max_confirmed_outcomes":
                pval = outs
            elif objective == "net_value":
                pval = None if value is None else round(outs * (value - (incentive or 0)) - spend, 2)
            else:
                pval = None
            punit = {"cost_per_outcome": "USD", "max_confirmed_outcomes": "count",
                     "net_value": "USD"}.get(objective, "")
            pstat = ostat if not (ostat == "confirmed" and pval is None and objective == "cost_per_outcome") else "unavailable"
            primary = Metric(objective, pval, punit, pstat, osrc)
            # secondary
            if sstat == "confirmed" and den:
                sval = round(100.0 * num / den, 2)
            else:
                sval = None
                if sstat == "confirmed":
                    sstat = "unavailable"
            secondary = Metric(sec_name, sval, "percent", sstat, ssrc, num if sstat == "confirmed" else None, den or None)
            meets = None
            if sval is not None and limit is not None:
                meets = sval <= limit if op == "<=" else sval >= limit if op == ">=" else \
                    sval < limit if op == "<" else sval > limit
            # eligibility & caps
            eligible = scope["eligible"] == 1
            reason = "scope eligible" if eligible else "scope not eligible"
            scap = _f(scope["max_spend_usd"])
            acap, lim = ad_limit(ds, sid, ad_id, as_of)
            caps = [c for c in (scap, acap) if c is not None]
            cap = min(caps) if caps else None
            # score: higher is better
            score = None
            if outs and spend and ostat == "confirmed":
                if objective in ("cost_per_outcome", "max_confirmed_outcomes"):
                    score = outs / spend
                elif objective == "net_value" and value is not None:
                    score = outs * (value - (incentive or 0)) / spend
            cells.append(Cell(req["case_id"], ad_id, sid, eligible, reason,
                              [d["delivery_id"] for d in ds_], spend, outs if ostat == "confirmed" else None,
                              ostat, primary, secondary, meets, scap, acap,
                              lim["limit_id"] if lim else None, cap, score))
    return cells


# ---------------------------------------------------------------- allocation

def default_allocation(cells: list[Cell], budget: float) -> tuple[list[dict], float, list[str]]:
    """Greedy fill under per-cell and per-scope caps (exact for a linear objective)."""
    log = []
    fundable = [c for c in cells if c.eligible and c.meets_limit is True and c.score and c.score > 0]
    fundable.sort(key=lambda c: (-c.score, c.scope_id, c.ad_id))
    remaining = budget
    scope_used: dict[str, float] = {}
    allocs = []
    for c in fundable:
        if remaining <= 0:
            break
        room = remaining
        if c.cap is not None:
            room = min(room, c.cap)
        if c.scope_cap is not None:
            room = min(room, c.scope_cap - scope_used.get(c.scope_id, 0))
        room = float(int(room)) if room == int(room) else round(room, 2)
        if room <= 0:
            log.append(f"skip {c.ad_id}/{c.scope_id}: no cap room")
            continue
        allocs.append({"ad_variant_id": c.ad_id, "scope": {"scope_id": c.scope_id}, "allocation_usd": room})
        scope_used[c.scope_id] = scope_used.get(c.scope_id, 0) + room
        remaining -= room
        log.append(f"fund {c.ad_id}/{c.scope_id} ${room} (score {c.score:.4f})")
    return allocs, round(remaining, 2), log


# ---------------------------------------------------------------- deterministic question helpers

def conditional_zero_test(cells: list[Cell], question: str) -> Optional[dict]:
    """'Recommend a follow-up creative test for ad_N only if the current cohort has a settled count of zero.'

    Returns None when the question has no such clause, otherwise whether the
    condition holds at the cutoff and why. Only eligible-scope cells count as the
    current cohort; a pending count does not satisfy 'settled'.
    """
    import re
    m = re.search(r"follow-up creative test for (ad_\d+) only if the current cohort has a settled count of zero", question)
    if not m:
        return None
    ad = m.group(1)
    cohort = [c for c in cells if c.ad_id == ad and c.eligible] or [c for c in cells if c.ad_id == ad]
    statuses = {c.outcome_status for c in cohort}
    total = sum(c.outcomes or 0 for c in cohort if c.outcome_status == "confirmed")
    holds = bool(cohort) and statuses == {"confirmed"} and total == 0
    if not cohort:
        why = f"{ad} has no delivery in this case"
    elif statuses != {"confirmed"}:
        why = f"{ad} cohort count is {'/'.join(sorted(statuses))}, not settled"
    else:
        why = f"{ad} cohort settled at {int(total)} qualifying outcomes"
    return {"ad_id": ad, "condition_met": holds, "reason": why,
            "sources": [s for c in cohort for s in c.primary.source_ids], "quote": m.group(0)}


def apply_unit_values(cells: list[Cell], unit_values: dict, objective: str) -> None:
    """Question-stated contribution per unit replaces a missing outcome value for net_value."""
    if objective != "net_value":
        return
    for c in cells:
        v = unit_values.get(c.ad_id)
        if v is None or c.outcomes is None:
            continue
        c.primary.value = round(c.outcomes * v - c.spend_usd, 2)
        c.primary.status = "confirmed"
        c.score = c.outcomes * v / c.spend_usd if c.spend_usd else None
        c.notes.append(f"unit value ${v} from question")
