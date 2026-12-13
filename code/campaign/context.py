"""Per-case fact sheet: everything the agent and the renderer need, cut at as_of.

All IDs listed here form the case's evidence set. The proof checker rejects any
evidence reference that is not in this set.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from .data import Dataset
from .engine import Cell, build_cells, visible


@dataclass
class ArmResult:
    arm_id: str
    delivery_ids: list
    ad_ids: list
    scope_ids: list
    spend_usd: float
    outcomes: Optional[float]
    outcome_status: str
    primary_value: Optional[float]
    secondary_value: Optional[float]
    secondary_status: str
    secondary_num: Optional[float]
    secondary_den: Optional[float]
    meets_limit: Optional[bool]
    assignment_method: str
    changed_element: str
    held_fixed: str


@dataclass
class Comparison:
    comparison_id: str
    reported_on: str
    arms: list
    validity_flags: list = field(default_factory=list)
    in_case_scope: bool = True


@dataclass
class CaseContext:
    req: dict
    brief: str
    brief_file: str
    scopes: list
    cells: list
    comparisons: list
    segments: list
    ads: dict
    limits: list
    evidence_ids: set
    hidden_after_cutoff: list          # report IDs that exist but are not visible at as_of

    def cell(self, ad_id: str, scope_id: str) -> Optional[Cell]:
        for c in self.cells:
            if c.ad_id == ad_id and c.scope_id == scope_id:
                return c
        return None


def _arm_metrics(ds: Dataset, req: dict, delivery_ids: list) -> dict:
    """Pool an arm's deliveries using the same rules as cells."""
    from .engine import outcome_for_delivery, secondary_for_delivery
    as_of = req["as_of"]
    spend = outs = num = den = 0.0
    ostat = sstat = "confirmed"
    for did in delivery_ids:
        d = ds.deliveries[did]
        spend += d["spend_usd"] or 0
        c, st, _ = outcome_for_delivery(ds, did, req["success_event"], as_of)
        if st == "confirmed":
            outs += c
        elif ostat == "confirmed":
            ostat = st
        n, dn, st2, _ = secondary_for_delivery(ds, did, req["secondary_metric"], as_of)
        if st2 == "confirmed":
            num += n
            den += dn
        elif sstat == "confirmed":
            sstat = st2
    pval = None
    if ostat == "confirmed":
        if req["objective"] == "cost_per_outcome":
            pval = round(spend / outs, 2) if outs else None
        else:
            pval = outs
    sval = round(100 * num / den, 2) if sstat == "confirmed" and den else None
    limit = float(req["secondary_limit_pct"]) if req["secondary_limit_pct"] else None
    op = req["secondary_operator"]
    meets = None
    if sval is not None and limit is not None:
        meets = {"<=": sval <= limit, ">=": sval >= limit, "<": sval < limit, ">": sval > limit}.get(op)
    return dict(spend_usd=round(spend, 2), outcomes=outs if ostat == "confirmed" else None,
                outcome_status=ostat, primary_value=pval, secondary_value=sval,
                secondary_status=sstat if (sstat != "confirmed" or den) else "unavailable",
                secondary_num=num if sstat == "confirmed" else None,
                secondary_den=den or None, meets_limit=meets)


VALIDITY_PATTERNS = [
    ("not randomized", ("self-select", "not random", "opted in", "opt-in", "responded to", "sequential",
                        "before-and-after", "pre/post")),
    ("arms overlap", ("overlap", "same subjects", "not mutually exclusive", "could see both",
                      "additional device assignment")),
    ("element not isolated", ("changed in both", " and featured ", "was chosen for the edition", "also changed")),
    ("vague change description", ("changed the presentation",)),
]


def build_context(ds: Dataset, req: dict) -> CaseContext:
    as_of = req["as_of"]
    cid = req["case_id"]
    scopes = ds.scopes_by_case.get(cid, [])
    cells = build_cells(ds, req)
    evidence: set[str] = {cid, req["campaign_id"]}
    hidden: list[str] = []
    scope_ids = {s["scope_id"] for s in scopes}
    evidence |= scope_ids
    case_deliveries = [d for s in scopes for d in ds.deliveries_by_scope.get(s["scope_id"], [])]
    ad_ids = set()
    for d in case_deliveries:
        if d["delivery_date"] > as_of:
            continue
        evidence.add(d["delivery_id"])
        ad_ids.add(d["ad_id"])
        for o in ds.outcomes_by_delivery.get(d["delivery_id"], []) + ds.secondary_by_delivery.get(d["delivery_id"], []):
            (evidence.add(o["report_id"]) if visible(o, as_of) else hidden.append(o["report_id"]))
    limits = []
    for sid in scope_ids:
        for l in ds.limits_by_scope.get(sid, []):
            if visible(l, as_of):
                evidence.add(l["limit_id"])
                limits.append(l)
            else:
                hidden.append(l["limit_id"])
    # comparisons touching this case's deliveries
    comps: dict[str, list] = {}
    case_dids = {d["delivery_id"] for d in case_deliveries}
    for t in ds.ab_rows:
        if t["delivery_id"] in case_dids:
            comps.setdefault(t["comparison_id"], [])
    for t in ds.ab_rows:
        if t["comparison_id"] in comps:
            comps[t["comparison_id"]].append(t)
    comparisons = []
    for comp_id, rows in sorted(comps.items()):
        rep = max(r["reported_on"] for r in rows)
        if rep > as_of:
            hidden.append(comp_id)
            continue
        evidence.add(comp_id)
        arms: dict[str, list] = {}
        for r in rows:
            arms.setdefault(r["arm_id"], []).append(r)
        arm_results = []
        flags = set()
        for arm_id, ars in sorted(arms.items()):
            dids = [a["delivery_id"] for a in ars]
            for did in dids:
                evidence.add(did)
                ad_ids.add(ds.deliveries[did]["ad_id"])
                for o in ds.outcomes_by_delivery.get(did, []) + ds.secondary_by_delivery.get(did, []):
                    if visible(o, as_of):
                        evidence.add(o["report_id"])
            m = _arm_metrics(ds, req, dids)
            text = " ".join((ars[0]["assignment_method"] or "", ars[0]["changed_element"] or "", ars[0]["held_fixed"] or "")).lower()
            for flag, pats in VALIDITY_PATTERNS:
                if any(p in text for p in pats):
                    flags.add(flag)
            bad_scopes = [ds.deliveries[x]["scope_id"] for x in dids
                          if ds.scopes.get(ds.deliveries[x]["scope_id"], {}).get("eligible") != 1]
            if bad_scopes:
                flags.add(f"{arm_id} pools deliveries from non-eligible scopes {sorted(set(bad_scopes))}")
            arm_results.append(ArmResult(
                arm_id, dids, sorted({ds.deliveries[x]["ad_id"] for x in dids}),
                sorted({ds.deliveries[x]["scope_id"] for x in dids}), assignment_method=ars[0]["assignment_method"] or "",
                changed_element=ars[0]["changed_element"] or "", held_fixed=ars[0]["held_fixed"] or "", **m))
        comparisons.append(Comparison(comp_id, rep, arm_results, sorted(flags)))
    segments = []
    for d in case_deliveries:
        for s in ds.segments_by_delivery.get(d["delivery_id"], []):
            if visible(s, as_of):
                evidence.add(s["segment_report_id"])
                segments.append(s)
    ads = {a: ds.ads[a] for a in sorted(ad_ids) if a in ds.ads}
    # peer ads in the same campaign can inform creative ideas
    for a in ds.ads.values():
        if a["campaign_id"] == req["campaign_id"]:
            ads.setdefault(a["ad_id"], a)
    evidence |= set(ads)
    return CaseContext(req, ds.briefs.get(req["campaign_id"], ""), ds.brief_files.get(req["campaign_id"], ""),
                       scopes, cells, comparisons, segments, ads, limits, evidence, sorted(set(hidden)))


def fact_sheet(ctx: CaseContext) -> dict:
    """Compact JSON-able view for the LLM agent and the trace."""
    r = ctx.req
    return {
        "request": {k: r[k] for k in r},
        "brief_file": ctx.brief_file,
        "scopes": [{k: s[k] for k in ("scope_id", "country", "region", "audience", "platform", "channel",
                                     "device", "os", "language", "age_band", "eligible", "max_spend_usd")}
                   for s in ctx.scopes],
        "cells": [{
            "ad_id": c.ad_id, "scope_id": c.scope_id, "eligible": c.eligible, "spend_usd": c.spend_usd,
            "outcomes": c.outcomes, "outcome_status": c.outcome_status,
            "primary": {"value": c.primary.value, "status": c.primary.status, "sources": c.primary.source_ids},
            "secondary": {"value": c.secondary.value, "status": c.secondary.status, "num": c.secondary.numerator,
                          "den": c.secondary.denominator, "sources": c.secondary.source_ids},
            "meets_limit": c.meets_limit, "cap": c.cap, "scope_cap": c.scope_cap, "ad_cap": c.ad_cap,
            "ad_limit_id": c.ad_cap_source, "delivery_ids": c.delivery_ids,
        } for c in ctx.cells],
        "ad_limits": [{k: l[k] for k in ("limit_id", "scope_id", "ad_id", "max_spend_usd", "remaining_capacity",
                                         "effective_on", "reported_on", "reason")} for l in ctx.limits],
        "comparisons": [{
            "comparison_id": c.comparison_id, "reported_on": c.reported_on, "validity_flags": c.validity_flags,
            "arms": [a.__dict__ for a in c.arms]} for c in ctx.comparisons],
        "video_segments": ctx.segments,
        "ads": {a: {k: v[k] for k in ("ad_copy", "cta", "media_path", "ad_source", "brand", "campaign_id")}
                for a, v in ctx.ads.items()},
        "not_visible_at_cutoff": ctx.hidden_after_cutoff,
    }
