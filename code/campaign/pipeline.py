"""One case end to end: context -> default plan -> agent edits -> re-solve -> render -> check -> trace."""
from __future__ import annotations

import json
import time
from typing import Callable

from pydantic import TypeAdapter, ValidationError

from .checker import check_row, failures
from .context import build_context, fact_sheet
from .data import Dataset
from .render import build_row
from .engine import apply_unit_values, conditional_zero_test
from .solver import Edit, SetUnitValue, solve, validate_edit

_edit_adapter = TypeAdapter(Edit)


def parse_edits(raw: list, ctx) -> tuple[list, list]:
    ok, rejected = [], []
    for r in raw or []:
        try:
            e = _edit_adapter.validate_python(r)
        except ValidationError as ex:
            rejected.append({"edit": r, "error": f"schema: {ex.errors()[0]['msg']}"})
            continue
        err = validate_edit(e, ctx.req["question"], ctx.evidence_ids, ctx.cells)
        if err:
            rejected.append({"edit": r, "error": err})
        else:
            ok.append(e)
    return ok, rejected


def plan_summary(allocs, unallocated, decisions) -> dict:
    return {"allocations": allocs, "unallocated_budget_usd": unallocated,
            "cells": [{"ad_id": d.cell.ad_id, "scope_id": d.cell.scope_id, "status": d.status,
                       "amount": d.amount, "score": None if d.score is None else round(d.score, 5),
                       "reasons": d.reasons} for d in decisions]}


def run_case(ds: Dataset, req: dict, agent: Callable, max_retries: int = 2) -> tuple[dict, dict]:
    t0 = time.time()
    ctx = build_context(ds, req)
    trace = {"case_id": req["case_id"], "request": req, "steps": []}
    step = lambda kind, **kw: trace["steps"].append({"step": len(trace["steps"]) + 1, "kind": kind, **kw})
    step("tool", name="build_context", result={
        "scopes": len(ctx.scopes), "cells": len(ctx.cells), "comparisons": [c.comparison_id for c in ctx.comparisons],
        "segments": len(ctx.segments), "evidence_ids": len(ctx.evidence_ids),
        "not_visible_at_cutoff": ctx.hidden_after_cutoff})
    step("tool", name="fact_sheet", result=fact_sheet(ctx))
    budget = float(req["budget_usd"])
    allocs, un, decisions, log = solve(ctx.cells, budget, req["objective"], [])
    default = plan_summary(allocs, un, decisions)
    cond = conditional_zero_test(ctx.cells, req["question"])
    if cond:
        default["conditional_test"] = cond
        step("tool", name="conditional_zero_test", result=cond)
    step("engine", name="default_plan", result=default, log=log)

    feedback = None
    out = None
    for attempt in range(max_retries + 1):
        out = agent(ctx, default) if feedback is None else agent(ctx, default, feedback=feedback)
        step("agent", name=out.get("agent"), attempt=attempt + 1,
             output={k: v for k, v in out.items() if k != "usage"}, usage=out.get("usage"))
        edits, rejected = parse_edits(out.get("edits"), ctx)
        if rejected:
            step("checker", name="edit_validation", rejected=rejected)
        apply_unit_values(ctx.cells, {e.ad_id: e.usd for e in edits if isinstance(e, SetUnitValue)}, req["objective"])
        allocs, un, decisions, log = solve(ctx.cells, budget, req["objective"], edits)
        step("engine", name="final_plan", edits=[e.model_dump() for e in edits],
             result=plan_summary(allocs, un, decisions), log=log)
        row = build_row(ctx, allocs, un, decisions, out).csv_row()
        checks = check_row(ctx, row)
        fails = failures(checks)
        step("checker", name="proof_check", passed=len(checks) - len(fails), failed=[list(f) for f in fails])
        if not fails and not rejected:
            break
        feedback = {"rejected_edits": rejected, "failed_checks": [list(f) for f in fails]}
        if not hasattr(agent, "accepts_feedback"):
            break
    trace["final_row"] = row
    trace["seconds"] = round(time.time() - t0, 3)
    return row, trace
