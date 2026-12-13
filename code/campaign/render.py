"""Turn engine results + agent text into one output.csv row (validated with Pydantic)."""
from __future__ import annotations

import json
import re
from typing import Any, Optional

from pydantic import BaseModel, field_validator

from .context import CaseContext
from .solver import Decision

HEADER = ["case_id", "allocations_json", "unallocated_budget_usd", "decision_metrics_json",
          "creative_recommendations_json", "comparisons_json", "evidence_refs_json", "rationale"]


def _num(x):
    if x is None:
        return None
    x = float(x)
    return int(x) if x == int(x) else round(x, 2)


class OutputRow(BaseModel):
    case_id: str
    allocations: list[dict]
    unallocated_budget_usd: float
    decision_metrics: list[dict]
    creative_recommendations: list[dict]
    comparisons: list[dict]
    evidence_refs: list[dict]
    rationale: str

    @field_validator("allocations", "decision_metrics", "creative_recommendations", "comparisons", "evidence_refs")
    @classmethod
    def _objects(cls, v):
        if not all(isinstance(x, dict) for x in v):
            raise ValueError("every JSON cell must be an array of objects")
        return v

    def csv_row(self) -> dict:
        dump = lambda v: json.dumps(v, ensure_ascii=False, separators=(",", ":"))
        return {
            "case_id": self.case_id,
            "allocations_json": dump(self.allocations),
            "unallocated_budget_usd": _num(self.unallocated_budget_usd),
            "decision_metrics_json": dump(self.decision_metrics),
            "creative_recommendations_json": dump(self.creative_recommendations),
            "comparisons_json": dump(self.comparisons),
            "evidence_refs_json": dump(self.evidence_refs),
            "rationale": re.sub(r"\s+", " ", self.rationale).strip(),
        }


def metric_entry(c, req) -> dict:
    limit = float(req["secondary_limit_pct"]) if req["secondary_limit_pct"] else None
    e = {"ad_variant_id": c.ad_id, "scope": {"scope_id": c.scope_id},
         "spend_usd": _num(c.spend_usd), "qualifying_outcomes": _num(c.outcomes),
         "primary": {"name": c.primary.name, "value": _num(c.primary.value), "unit": c.primary.unit,
                     "status": c.primary.status},
         "secondary": {"name": c.secondary.name, "value": _num(c.secondary.value), "unit": "percent",
                       "status": c.secondary.status, "operator": req["secondary_operator"],
                       "limit": _num(limit), "meets_limit": c.meets_limit}}
    return e


def analyzed_comparison(comp, req, notes: Optional[dict]) -> dict:
    notes = notes or {}
    prim = req["objective"]
    parts = []
    for a in comp.arms:
        pv = a.primary_value
        ptxt = (f"${pv} per outcome" if prim == "cost_per_outcome" else f"{pv}") if pv is not None else f"primary {a.outcome_status}"
        stxt = f"{a.secondary_value}% {req['secondary_metric']}" if a.secondary_value is not None else f"{req['secondary_metric']} {a.secondary_status}"
        lim = {True: "meets", False: "misses", None: "cannot yet be checked against"}[a.meets_limit]
        parts.append(f"{a.arm_id} ({', '.join(a.ad_ids)}; {', '.join(a.delivery_ids)}): ${a.spend_usd} spend, "
                     f"{_num(a.outcomes) if a.outcomes is not None else 'pending'} qualifying outcomes, {ptxt}; {stxt}, which {lim} the "
                     f"{req['secondary_operator']} {req['secondary_limit_pct']}% limit.")
    finding = " ".join(parts)
    if comp.validity_flags:
        finding += " Design caveats: " + ", ".join(comp.validity_flags) + "; credit the full ads, not a single element."
    if notes.get("finding"):
        finding = notes["finding"] + " " + finding
    if notes.get("isolates_single_element") is False and "credit the full ads" not in finding:
        finding += " The arms differ in more than one way, so the result credits the full ads, not a single element."
    return {"status": "analyzed", "comparison_id": comp.comparison_id, "arms": [a.arm_id for a in comp.arms],
            "varied": notes.get("varied") or [_first_sentence_with(comp, ("changed", "adds", "added"))],
            "held_fixed": notes.get("held_fixed") or [comp.arms[0].held_fixed.split(". ")[0]],
            "finding": finding}


def _first_sentence_with(comp, words) -> str:
    for a in comp.arms:
        for s in re.split(r"(?<=\.)\s+", a.changed_element):
            if any(w in s.lower() for w in words):
                return s.strip()
    return comp.arms[-1].changed_element[:160]


def build_row(ctx: CaseContext, allocs: list, unallocated: float, decisions: list[Decision],
              agent_out: dict) -> OutputRow:
    req = ctx.req
    funded = [d for d in decisions if d.status == "funded"]
    eligible_scopes = {s["scope_id"] for s in ctx.scopes if s["eligible"] == 1}
    shown = [c for c in ctx.cells if c.scope_id in eligible_scopes]
    metrics = [metric_entry(c, req) for c in shown]

    refs: list[dict] = []
    seen = set()

    def ref(sid, detail):
        if sid and sid not in seen and sid in ctx.evidence_ids:
            seen.add(sid)
            refs.append({"source_id": sid, "detail": detail})

    ref(req["case_id"], f"Budget ${_num(float(req['budget_usd']))}, objective {req['objective']}, "
                        f"{req['secondary_metric']} {req['secondary_operator']} {req['secondary_limit_pct']}%, evidence cutoff {req['as_of']}.")
    for d in funded:
        c = d.cell
        s = next(s for s in ctx.scopes if s["scope_id"] == c.scope_id)
        ref(c.scope_id, f"Eligible {s['region']} {s['channel']} placement; scope cap ${_num(c.scope_cap)}." if c.scope_cap is not None
            else f"Eligible {s['region']} {s['channel']} placement.")
        if c.ad_cap_source:
            ref(c.ad_cap_source, f"{c.ad_id} limited to ${_num(c.ad_cap)} in {c.scope_id}.")
        for rid in c.primary.source_ids:
            ref(rid, f"Qualifying outcomes for {c.ad_id} in {c.scope_id} ({_num(c.outcomes)} on ${_num(c.spend_usd)} spend).")
        for rid in c.secondary.source_ids:
            ref(rid, f"{c.secondary.name} for {c.ad_id} in {c.scope_id}: {_num(c.secondary.numerator)} of {_num(c.secondary.denominator)}.")
    # strongest rejected alternatives explain why money was withheld
    for d in sorted([d for d in decisions if d.status != "funded" and d.cell.scope_id in eligible_scopes and d.score],
                    key=lambda d: -d.score)[:3]:
        c = d.cell
        for rid in c.secondary.source_ids:
            ref(rid, f"{c.ad_id} in {c.scope_id} not funded: {'; '.join(d.reasons)}.")
    comps_out = []
    notes = agent_out.get("comparison_notes") or {}
    for comp in ctx.comparisons:
        comps_out.append(analyzed_comparison(comp, req, notes.get(comp.comparison_id)))
        ref(comp.comparison_id, f"Completed comparison {comp.comparison_id} reported {comp.reported_on}.")
    from .proposals import assignment_answer, draft_note, ground, peer_idea, repeat_note
    creatives_in = [dict(c) for c in agent_out.get("creative_recommendations") or []]
    extra_notes = [n for n in [draft_note(ctx, agent_out.get("proposed_comparisons") or []),
                               repeat_note(ctx, agent_out.get("comparison_notes") or {})] if n]
    pi = peer_idea(ctx, creatives_in, [d.cell.ad_id for d in sorted(funded, key=lambda d: -d.amount)],
                   agent_out.get("notes") or [])
    if pi:
        creatives_in.append(pi)
    excluded_ads = {e.get("ad_id") for e in agent_out.get("edits") or [] if e.get("op") == "exclude_cell"}
    funded_ads = [d.cell.ad_id for d in sorted(funded, key=lambda d: -d.amount) if d.cell.ad_id not in excluded_ads]
    # a creative edit on an ad a placement requirement rules out is not a usable next step: drop it, and re-pick the
    # best measured segment among the allowed cuts
    seg_recs = [c for c in creatives_in if str(c.get("source_id") or "").startswith("video-segment")]
    if funded_ads and seg_recs and not any(c.get("ad_variant_id") in funded_ads for c in seg_recs):
        # the next test builds on the booked cut: use its best measured segment when it has one
        from .rules import segment_creative
        others = {c.ad_id for c in ctx.cells} - set(funded_ads)
        seg = segment_creative(ctx, req["question"], others | excluded_ads)
        if seg and seg.get("ad_variant_id") in funded_ads:
            creatives_in = [c for c in creatives_in if c not in seg_recs] + [seg]
    dropped = [c for c in creatives_in if c.get("ad_variant_id") in excluded_ads]
    if dropped:
        creatives_in = [c for c in creatives_in if c.get("ad_variant_id") not in excluded_ads]
        if any(str(c.get("source_id") or "").startswith("video-segment") for c in dropped):
            from .rules import segment_creative
            seg = segment_creative(ctx, req["question"], excluded_ads)
            if seg and seg.get("ad_variant_id") and not any(c.get("ad_variant_id") == seg["ad_variant_id"]
                                                            for c in creatives_in):
                creatives_in.append(seg)
    for p in agent_out.get("proposed_comparisons") or []:
        p = dict(p)
        m = re.match(r"Current (ad_\d+)", (p.get("arms") or [""])[0])
        if m and m.group(1) in excluded_ads and funded_ads:
            # an ad a signed requirement rules out cannot be the next test's base: test the funded, permitted ad
            old_ad, new_ad = m.group(1), funded_ads[0]
            for k in ("arms", "decision_rule", "hypothesis"):
                if isinstance(p.get(k), list):
                    p[k] = [re.sub(rf"\b{old_ad}\b", new_ad, x) for x in p[k]]
                elif isinstance(p.get(k), str):
                    p[k] = re.sub(rf"\b{old_ad}\b", new_ad, p[k])
        p, add = ground(p, ctx, creatives_in, agent_out.get("proposal_treatment"))
        if add:
            creatives_in.append(add)
        ci = p.pop("_cost_inputs", None)
        out = {"status": "proposed", "comparison_id": None, **p}
        if ci:
            from .agent_llm import TestCostInputs, test_cost
            out.update(test_cost(TestCostInputs(**ci), unallocated))
        comps_out.append(out)
    an, ap = assignment_answer(ctx, agent_out.get("comparison_notes") or {})
    if an:
        extra_notes.append(an)
    if ap and not any(c.get("status") == "proposed" for c in comps_out):
        comps_out.append({"status": "proposed", "comparison_id": None, **ap})
    creatives = []
    for cr in creatives_in:
        cr = dict(cr)
        src = cr.get("source_id")
        if src:
            ref(src, cr.get("evidence_note") or f"Creative evidence for {cr.get('ad_variant_id')}.")
        cr.pop("evidence_note", None)
        creatives.append(cr)
    for r in agent_out.get("extra_refs") or []:
        ref(r.get("source_id"), r.get("detail", ""))

    rationale = agent_out.get("rationale") or default_rationale(ctx, funded, unallocated, decisions)
    notes = [n for n in (agent_out.get("notes") or []) + extra_notes if n not in rationale]
    if notes:
        rationale = rationale.rstrip() + " " + " ".join(notes)
    return OutputRow(case_id=req["case_id"], allocations=allocs, unallocated_budget_usd=unallocated,
                     decision_metrics=metrics, creative_recommendations=creatives, comparisons=comps_out,
                     evidence_refs=refs, rationale=rationale)


def default_rationale(ctx, funded, unallocated, decisions) -> str:
    req = ctx.req
    if not funded:
        top = sorted([d for d in decisions if d.cell.eligible], key=lambda d: -(d.score or 0))[:2]
        why = "; ".join(f"{d.cell.ad_id}/{d.cell.scope_id}: {', '.join(d.reasons)}" for d in top)
        return (f"No placement is funded because no eligible cell has confirmed evidence that meets the "
                f"{req['secondary_metric']} limit within its cap ({why}). The ${_num(unallocated)} stays unallocated.")
    parts = [f"{d.cell.ad_id} in {d.cell.scope_id} gets ${_num(d.amount)} "
             f"({d.cell.primary.name} {_num(d.cell.primary.value)}, {d.cell.secondary.name} {_num(d.cell.secondary.value)}%)"
             for d in funded]
    s = "Fund " + "; ".join(parts) + f". Each funded cell meets the {req['secondary_operator']} {req['secondary_limit_pct']}% limit with evidence visible by {req['as_of']}."
    if unallocated > 0:
        s += f" ${_num(unallocated)} stays unallocated because no other eligible cell passes the limit with room under its cap."
    return s
