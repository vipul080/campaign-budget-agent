"""Constraint-aware allocation.

The agent may only change the optimizer's *inputs* through typed edits.
Hard rules are enforced here and cannot be lifted by any edit:
  * a scope with eligible != 1 is never funded
  * a cell is never funded above its scope cap or its ad limit (a cap of 0 means closed)
  * a cell whose secondary metric does not confirm meets_limit == True is never funded
Edits can only *tighten* the plan (exclude, lower caps, require more evidence,
switch to whole-block booking) or supply values the question states
(per-unit contribution). include_cell can only undo a soft exclusion such as the
minimum-evidence rule; it can never bypass the hard rules above.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Literal, Optional, Union

from pydantic import BaseModel, Field

from .engine import Cell


# ---------------------------------------------------------------- edit schema

class _EditBase(BaseModel):
    reason: str = ""
    quote: Optional[str] = None          # exact text from the question
    evidence_id: Optional[str] = None    # a source ID from the case evidence


class ExcludeCell(_EditBase):
    op: Literal["exclude_cell"] = "exclude_cell"
    ad_id: str
    scope_id: Optional[str] = None       # None = every scope for this ad


class IncludeCell(_EditBase):
    op: Literal["include_cell"] = "include_cell"
    ad_id: str
    scope_id: str


class SetUnitValue(_EditBase):
    op: Literal["set_unit_value"] = "set_unit_value"
    ad_id: str
    usd: float


class MinOutcomes(_EditBase):
    op: Literal["min_outcomes"] = "min_outcomes"
    n: int


class TightenCap(_EditBase):
    op: Literal["tighten_cap"] = "tighten_cap"
    scope_id: str
    ad_id: Optional[str] = None
    usd: float = Field(ge=0)


class BlockMode(_EditBase):
    op: Literal["block_mode"] = "block_mode"
    max_blocks: int = 1
    projected_floor: bool = True         # rank blocks by floor(cap / spend * outcomes)


class SharedCap(_EditBase):
    """One spend ceiling shared by several ads (summed across their funded cells)."""
    op: Literal["shared_cap"] = "shared_cap"
    ad_ids: list[str]
    usd: float = Field(ge=0)


class OptionLine(BaseModel):
    ad_id: str
    scope_id: str
    usd: float
    outcomes: float
    sec_num: float
    sec_den: float


class BookingOption(BaseModel):
    name: str
    lines: list[OptionLine]
    conflicts: list[str] = Field(default_factory=list)


class BookingOptions(_EditBase):
    """Fixed, non-proratable booking options: choose the best compatible subset."""
    op: Literal["booking_options"] = "booking_options"
    options: list[BookingOption]
    combined_limit_pct: Optional[float] = None     # applied to summed projected num/den of the rollout
    per_market_limit_pct: Optional[float] = None   # applied per funded scope


class MaxCells(_EditBase):
    op: Literal["max_cells"] = "max_cells"
    n: int


Edit = Union[ExcludeCell, IncludeCell, SetUnitValue, MinOutcomes, TightenCap, BlockMode, MaxCells, SharedCap,
             BookingOptions]


class EditList(BaseModel):
    edits: list[Edit] = Field(default_factory=list, discriminator=None)


def _norm(s: str) -> str:
    s = s.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    return re.sub(r"\s+", " ", s).strip().lower()


def validate_edit(edit, question: str, evidence_ids: set[str], cells: list[Cell]) -> Optional[str]:
    """Return an error string if the edit is not grounded or targets nothing."""
    grounded = False
    if edit.quote and _norm(edit.quote) and _norm(edit.quote) in _norm(question):
        grounded = True
    if edit.evidence_id and edit.evidence_id in evidence_ids:
        grounded = True
    if not grounded:
        return "edit must quote the question verbatim or cite an evidence ID from this case"
    keys = {(c.ad_id, c.scope_id) for c in cells}
    ads = {c.ad_id for c in cells}
    if isinstance(edit, SharedCap) and not set(edit.ad_ids) & ads:
        return f"shared cap names no ad in this case: {edit.ad_ids}"
    if isinstance(edit, (ExcludeCell, SetUnitValue)) and edit.ad_id not in ads:
        return f"unknown ad {edit.ad_id} for this case"
    if isinstance(edit, ExcludeCell) and edit.scope_id and (edit.ad_id, edit.scope_id) not in keys:
        return f"unknown cell {edit.ad_id}/{edit.scope_id}"
    if isinstance(edit, IncludeCell) and (edit.ad_id, edit.scope_id) not in keys:
        return f"unknown cell {edit.ad_id}/{edit.scope_id}"
    return None


# ---------------------------------------------------------------- solve

@dataclass
class Decision:
    cell: Cell
    status: str          # funded | not_funded
    reasons: list = field(default_factory=list)
    amount: float = 0.0
    score: Optional[float] = None


def hard_block_reasons(c: Cell) -> list[str]:
    r = []
    if not c.eligible:
        r.append("scope not eligible")
    if c.cap is not None and c.cap <= 0:
        r.append("cap is $0")
    if c.meets_limit is not True:
        r.append("secondary limit not met" if c.meets_limit is False else
                 f"secondary limit not established ({c.secondary.status})")
    return r


def _money(x: float) -> float:
    return float(int(round(x))) if abs(x - round(x)) < 1e-9 else round(x, 2)


def solve_options(cells: list[Cell], budget: float, bo: BookingOptions):
    """Exhaustive search over option subsets (n is tiny). Hard rules still apply to every line."""
    from itertools import combinations
    by_key = {(c.ad_id, c.scope_id): c for c in cells}
    log, best = [], None
    names = [o.name for o in bo.options]
    for r in range(1, len(bo.options) + 1):
        for combo in combinations(bo.options, r):
            chosen = {o.name for o in combo}
            if any(set(o.conflicts) & chosen for o in combo):
                continue
            lines = [l for o in combo for l in o.lines]
            spend = sum(l.usd for l in lines)
            why = []
            if spend > budget + 1e-9:
                why.append(f"${spend} exceeds budget")
            per_cell: dict = {}
            for l in lines:
                per_cell[(l.ad_id, l.scope_id)] = per_cell.get((l.ad_id, l.scope_id), 0) + l.usd
            for (ad, sid), amt in per_cell.items():
                c = by_key.get((ad, sid))
                if c is None or not c.eligible:
                    why.append(f"{ad}/{sid} not an eligible cell")
                elif c.cap is not None and amt > c.cap + 1e-9:
                    why.append(f"{ad}/{sid} ${amt} over cap {c.cap}")
            num, den = sum(l.sec_num for l in lines), sum(l.sec_den for l in lines)
            if bo.combined_limit_pct is not None and den and 100 * num / den > bo.combined_limit_pct + 1e-9:
                why.append(f"combined secondary {100 * num / den:.2f}% over {bo.combined_limit_pct}%")
            if bo.per_market_limit_pct is not None:
                by_scope: dict = {}
                for l in lines:
                    n_, d_ = by_scope.get(l.scope_id, (0, 0))
                    by_scope[l.scope_id] = (n_ + l.sec_num, d_ + l.sec_den)
                for sid, (n_, d_) in by_scope.items():
                    if d_ and 100 * n_ / d_ > bo.per_market_limit_pct + 1e-9:
                        why.append(f"{sid} secondary {100 * n_ / d_:.2f}% over {bo.per_market_limit_pct}%")
            outs = sum(l.outcomes for l in lines)
            log.append(f"options {sorted(chosen)}: ${spend}, {outs} outcomes, secondary {num}/{den}"
                       + (f" -> rejected ({'; '.join(why)})" if why else " -> feasible"))
            if not why and (best is None or (outs, -spend) > (best[0], -best[1])):
                best = (outs, spend, combo, per_cell)
    if best is None:
        return [], _money(budget), log
    allocs = [{"ad_variant_id": ad, "scope": {"scope_id": sid}, "allocation_usd": _money(a)}
              for (ad, sid), a in sorted(best[3].items())]
    log.append(f"chosen {[o.name for o in best[2]]}")
    return allocs, _money(budget - best[1]), log


def solve(cells: list[Cell], budget: float, objective: str, edits: list) -> tuple[list[dict], float, list[Decision], list[str]]:
    log: list[str] = []
    bo = next((e for e in edits if isinstance(e, BookingOptions)), None)
    if bo is not None:
        allocs, un, olog = solve_options(cells, budget, bo)
        funded = {(a["ad_variant_id"], a["scope"]["scope_id"]): a["allocation_usd"] for a in allocs}
        decisions = []
        for c in cells:
            d = Decision(c, "funded" if (c.ad_id, c.scope_id) in funded else "not_funded",
                         amount=funded.get((c.ad_id, c.scope_id), 0.0), score=c.score)
            if d.status != "funded":
                d.reasons.append("not part of the best feasible booking option set")
            decisions.append(d)
        return allocs, un, decisions, olog
    excluded: dict[tuple, str] = {}
    included: set[tuple] = set()
    unit_values: dict[str, float] = {}
    min_n = 0
    cap_over: dict[tuple, float] = {}
    block: Optional[BlockMode] = None
    max_cells: Optional[int] = None
    shared: list[tuple[set, float]] = []
    for e in edits:
        if isinstance(e, ExcludeCell):
            for c in cells:
                if c.ad_id == e.ad_id and (e.scope_id is None or c.scope_id == e.scope_id):
                    excluded[(c.ad_id, c.scope_id)] = e.reason or "excluded by question"
        elif isinstance(e, IncludeCell):
            included.add((e.ad_id, e.scope_id))
        elif isinstance(e, SetUnitValue):
            unit_values[e.ad_id] = e.usd
        elif isinstance(e, MinOutcomes):
            min_n = max(min_n, e.n)
        elif isinstance(e, TightenCap):
            k = (e.scope_id, e.ad_id)
            cap_over[k] = min(cap_over.get(k, math.inf), e.usd)
        elif isinstance(e, BlockMode):
            block = e
        elif isinstance(e, MaxCells):
            max_cells = e.n if max_cells is None else min(max_cells, e.n)
        elif isinstance(e, SharedCap):
            shared.append((set(e.ad_ids), e.usd))

    decisions: list[Decision] = []
    for c in cells:
        d = Decision(c, "not_funded")
        d.reasons += hard_block_reasons(c)
        if (c.ad_id, c.scope_id) in excluded:
            d.reasons.append(excluded[(c.ad_id, c.scope_id)])
        if min_n and (c.outcomes or 0) < min_n and (c.ad_id, c.scope_id) not in included:
            d.reasons.append(f"fewer than {min_n} confirmed outcomes")
        # score (higher is better)
        if c.outcomes and c.spend_usd:
            if objective == "net_value":
                v = unit_values.get(c.ad_id)
                if v is not None:
                    d.score = (c.outcomes * v - c.spend_usd) / c.spend_usd
                else:
                    d.score = c.score
            else:
                d.score = c.outcomes / c.spend_usd
        if d.score is None or d.score <= 0:
            d.reasons.append("no positive confirmed return")
        decisions.append(d)

    def cap_of(c: Cell) -> Optional[float]:
        caps = [x for x in (c.cap, cap_over.get((c.scope_id, c.ad_id)), cap_over.get((c.scope_id, None)))
                if x is not None]
        return min(caps) if caps else None

    open_ = [d for d in decisions if not d.reasons]
    remaining = float(budget)
    allocs: list[dict] = []
    scope_used: dict[str, float] = {}
    shared_used = [0.0 for _ in shared]

    def shared_room(ad_id: str) -> float:
        room = math.inf
        for i, (ads, cap) in enumerate(shared):
            if ad_id in ads:
                room = min(room, cap - shared_used[i])
        return room

    def use_shared(ad_id: str, amt: float):
        for i, (ads, _) in enumerate(shared):
            if ad_id in ads:
                shared_used[i] += amt

    if block is not None:
        # whole blocks at their signed amount; rank by projected outcomes or value
        def proj(d: Decision) -> float:
            cap = cap_of(d.cell) or 0
            if objective == "net_value":
                return d.score * cap
            n = cap / d.cell.spend_usd * d.cell.outcomes
            return math.floor(n + 1e-9) if block.projected_floor else n
        cand = sorted([d for d in open_ if cap_of(d.cell)], key=lambda d: (-proj(d), d.cell.scope_id, d.cell.ad_id))
        for d in cand:
            if len(allocs) >= block.max_blocks:
                break
            amt = cap_of(d.cell)
            if amt > remaining + 1e-9 or d.cell.scope_id in scope_used or amt > shared_room(d.cell.ad_id) + 1e-9:
                d.reasons.append("block does not fit")
                continue
            d.status, d.amount = "funded", _money(amt)
            allocs.append({"ad_variant_id": d.cell.ad_id, "scope": {"scope_id": d.cell.scope_id}, "allocation_usd": d.amount})
            scope_used[d.cell.scope_id] = amt
            use_shared(d.cell.ad_id, amt)
            remaining -= amt
            log.append(f"block {d.cell.ad_id}/{d.cell.scope_id} ${d.amount} projected={proj(d)}")
    else:
        open_.sort(key=lambda d: (-d.score, d.cell.scope_id, d.cell.ad_id))
        for d in open_:
            if remaining <= 1e-9 or (max_cells is not None and len(allocs) >= max_cells):
                d.reasons.append("budget or cell limit reached")
                continue
            room = remaining
            cap = cap_of(d.cell)
            if cap is not None:
                room = min(room, cap)
            if d.cell.scope_cap is not None:
                room = min(room, d.cell.scope_cap - scope_used.get(d.cell.scope_id, 0))
            room = min(room, shared_room(d.cell.ad_id))
            room = _money(room)
            if room <= 0:
                d.reasons.append("no room left under scope or shared cap")
                continue
            d.status, d.amount = "funded", room
            allocs.append({"ad_variant_id": d.cell.ad_id, "scope": {"scope_id": d.cell.scope_id}, "allocation_usd": room})
            scope_used[d.cell.scope_id] = scope_used.get(d.cell.scope_id, 0) + room
            use_shared(d.cell.ad_id, room)
            remaining -= room
            log.append(f"fund {d.cell.ad_id}/{d.cell.scope_id} ${room} score={d.score:.4f}")
    for d in decisions:
        if d.status != "funded" and not d.reasons:
            d.reasons.append("lower ranked")
    return allocs, _money(remaining), decisions, log
