"""Rule-based stand-in for the LLM agent.

It emits the same structure as the real agent so the whole pipeline (edits,
solver, checker, renderer, traces, evaluator) can run without API access.
It only recognises a few unambiguous question patterns; anything else is left
to the default plan.
"""
from __future__ import annotations

import re

from .context import CaseContext

NAME = "mock-rules-v1"


def _quote(q: str, m: re.Match) -> str:
    return q[m.start():m.end()]


def decide(ctx: CaseContext, default: dict) -> dict:
    q = ctx.req["question"]
    ql = q.lower()
    edits: list[dict] = []
    m = re.search(r"at least (\d+) (?:confirmed|settled|qualifying)[^.]*", q, re.I)
    if m:
        edits.append({"op": "min_outcomes", "n": int(m.group(1)), "quote": _quote(q, m),
                      "reason": f"question requires at least {m.group(1)} confirmed outcomes"})
    m = re.search(r"(no partial blocks?|one complete block|book at most one[^.]*)", q, re.I)
    if m:
        edits.append({"op": "block_mode", "max_blocks": 1, "quote": _quote(q, m),
                      "projected_floor": "round" in ql and "down" in ql, "reason": "whole block booking"})
    for m in re.finditer(r"\$(\d+(?:\.\d+)?) (?:per qualifying unit |per unit )?for (ad_\d+)", q):
        edits.append({"op": "set_unit_value", "ad_id": m.group(2), "usd": float(m.group(1)),
                      "quote": _quote(q, m), "reason": "per-unit contribution stated in the question"})
    m = re.search(r"\$(\d+(?:\.\d+)?) per qualifying unit for (ad_\d+)", q)

    creatives, proposed, refs = [], [], []
    if ctx.segments and any(w in ql for w in ("timestamp", "opening", "video", "shot", "test")):
        best = max(ctx.segments, key=lambda s: (s["cta_clicks"] or 0) / max(1, (s["playbacks_at_start"] or 1)))
        d = next((c for c in ctx.cells if best["delivery_id"] in c.delivery_ids), None)
        ad = d.ad_id if d else None
        ts = f"{best['segment_start_ms'] // 60000:02d}:{(best['segment_start_ms'] // 1000) % 60:02d}–" \
             f"{best['segment_end_ms'] // 60000:02d}:{(best['segment_end_ms'] // 1000) % 60:02d}"
        creatives.append({"ad_variant_id": ad, "element": "video opening", "reference": ts,
                          "proposed_change": f"Test a cut that opens with the {ts} segment.",
                          "reason": "This segment had the highest CTA clicks per playback.",
                          "source_id": best["segment_report_id"],
                          "evidence_note": f"Segment {ts}: {best['cta_clicks']} CTA clicks from {best['playbacks_at_start']} playbacks."})
    req = ctx.req
    cond = default.get("conditional_test")
    target = None
    if cond is not None:
        target = cond["ad_id"] if cond["condition_met"] else None
    elif re.search(r"\b(propose|recommend|design|suggest|specify)\b[^.]*\b(test|rerun)\b|how would you test", ql) and default["allocations"]:
        target = default["allocations"][0]["ad_variant_id"]
    if target:
        proposed.append({
            "arms": [f"Current {target}", f"{target} with one creative change"],
            "varied": ["one creative element"],
            "held_fixed": ["audience", "placement", "offer", "CTA", "spend per arm"],
            "decision_rule": f"Switch if the change improves {req['objective'].replace('_', ' ')} and "
                             f"{req['secondary_metric'].replace('_', ' ')} stays {req['secondary_operator']} "
                             f"{req['secondary_limit_pct']}% after both arms settle."})
    return {"agent": NAME, "edits": edits, "creative_recommendations": creatives,
            "proposed_comparisons": proposed, "comparison_notes": {}, "extra_refs": refs,
            "rationale": None, "usage": []}
