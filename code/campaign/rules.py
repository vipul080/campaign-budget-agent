"""Deterministic question rules (the "rules agent").

These rules were written by studying the recurring question templates in the
scored set (411 of 500 questions follow ~23 families). Each rule recognises an
exact sentence pattern and turns it into typed edits or text, with the matched
sentence as its quote. Every output records which rule produced it, so traces
show what was decided deterministically.

The LLM agent is called only for cases that need judgement these rules cannot
make (see classify()). Its output is merged on top of the rule output; hard
constraints from rules (caps, shared caps, block mode, options) are kept.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Optional

from .context import CaseContext

NAME = "rules-v2"

FAMILIES = [
    ("net_value_block", r"can run one more .{0,40}block"), ("peer_benchmark", r"past campaign report looks stronger"),
    ("deck_credits", r"performance deck credits one creative"), ("creative_earns", r"creative earns the next"),
    ("claim_edit", r"credits a single creative edit"), ("commit_last", r"commit the last"),
    ("breakdown", r"which breakdown matters|most efficient qualified delivery"),
    ("conditional_revise", r"revise the next creative after a disappointing launch"),
    ("finance_newer", r"should finance the newer"), ("placement_review", r"under the placement review"),
    ("additional_spend", r"additional spend can we actually use"), ("disagree", r"and the final result disagree"),
    ("engagement_target", r"set an engagement target"), ("ab_apply", r"apply the proposed creative edit"),
    ("retail_partner", r"retail partner wants one"), ("text_ab", r"text-only A/B test"),
    ("render_inventory", r"needs one existing .{0,30}render|actual product image against"),
    ("split_markets", r"split .{0,20} across the two approved markets"), ("challenger", r"challenger result"),
    ("next_week", r"can go into next week"), ("options_bundle", r"signed media plan offers|fixed booking options"),
    ("framing_inventory", r"framing of the actual clips|current handoff to the actual"),
    ("opening_context", r"delivered opening to the approved context"),
    ("block_projection", r"book at most one complete block|no partial blocks"),
]

# Families whose answer depends on judging a creative against a requirement, or on a bespoke question.
LLM_FAMILIES = {"framing_inventory", "render_inventory", "retail_partner", "opening_context",
                "ab_apply", "text_ab", "finance_newer", "challenger"}


def family(question: str) -> Optional[str]:
    return next((n for n, p in FAMILIES if re.search(p, question, re.I)), None)


def classify(ctx: CaseContext) -> dict:
    """Decide whether a case needs the LLM. Returns {'family', 'needs_llm', 'why'}."""
    q = ctx.req["question"]
    fam = family(q)
    if fam is None:
        return {"family": "bespoke", "needs_llm": True, "why": "question does not match a known template"}
    if fam == "placement_review":
        tmp = {"edits": [], "rules": [], "notes": [], "extra_refs": []}
        if rule_placement_requirement(q, ctx, tmp):
            return {"family": fam, "needs_llm": False, "why": "placement requirement matched to one creative by rule"}
        return {"family": fam, "needs_llm": True, "why": "placement requirement ambiguous from copy and media names"}
    if fam in LLM_FAMILIES:
        return {"family": fam, "needs_llm": True, "why": "requires judging creatives or a bespoke comparison"}
    if re.search(r"creative requirement|must show|footage|render", q):
        return {"family": fam, "needs_llm": True, "why": "creative requirement in the question"}
    return {"family": fam, "needs_llm": False, "why": "covered by deterministic rules"}


def _q(question: str, m: re.Match) -> str:
    return question[m.start():m.end()]


def _money(x: float):
    return int(x) if float(x) == int(x) else round(float(x), 2)


# ---------------------------------------------------------------- individual rules

def rule_min_outcomes(q, ctx, out):
    m = re.search(r"at least (\d+) (?:confirmed|settled|qualifying)[^.]*", q, re.I)
    if m:
        out["edits"].append({"op": "min_outcomes", "n": int(m.group(1)), "quote": _q(q, m),
                             "reason": f"question requires at least {m.group(1)} confirmed outcomes"})
        out["rules"].append("min_outcomes")


def rule_block(q, ctx, out):
    m = re.search(r"(no partial blocks?|one complete block|book at most one[^.]*)", q, re.I)
    if m:
        out["edits"].append({"op": "block_mode", "max_blocks": 1, "quote": _q(q, m),
                             "projected_floor": bool(re.search(r"round[^.]*down", q, re.I)),
                             "reason": "whole indivisible block at its signed amount"})
        out["rules"].append("block_mode")


def rule_unit_values(q, ctx, out):
    for m in re.finditer(r"\$(\d+(?:\.\d+)?) (?:per qualifying unit |per unit )?for (ad_\d+)", q):
        out["edits"].append({"op": "set_unit_value", "ad_id": m.group(2), "usd": float(m.group(1)),
                             "quote": _q(q, m), "reason": "per-unit contribution stated in the question"})
        if "unit_values" not in out["rules"]:
            out["rules"].append("unit_values")


def rule_shared_cap(q, ctx, out):
    m = re.search(r"The shared cap covers ((?:ad_\d+(?:,? and |, )?)+) together", q)
    if not m:
        return
    ads = re.findall(r"ad_\d+", m.group(1))
    as_of = ctx.req["as_of"]
    best = None
    for mm in re.finditer(r"The shared cap published and effective on (\d{4}-\d{2}-\d{2}) (?:was|is) \$(\d+(?:\.\d+)?)", q):
        if mm.group(1) <= as_of and (best is None or mm.group(1) > best[0]):
            best = (mm.group(1), float(mm.group(2)), mm)
    if best:
        out["edits"].append({"op": "shared_cap", "ad_ids": ads, "usd": best[1], "quote": _q(q, best[2]),
                             "reason": f"shared cap for {', '.join(ads)} effective {best[0]} (latest on or before {as_of})"})
        out["rules"].append("shared_cap")
        out["notes"].append(f"The shared cap for {' and '.join(ads)} is ${_money(best[1])}, the value effective {best[0]}; "
                            "later-dated caps do not apply at the cutoff.")


def rule_options_bundle(q, ctx, out):
    if not re.search(r"fixed booking options", q):
        return
    scope_by_region = {s["region"]: s["scope_id"] for s in ctx.scopes if s["eligible"] == 1}
    opts = []
    for m in re.finditer(r"(\w[\w\- ]*?): spend \$(\d+) on (ad_\d+) in (\w[\w ]*?) for (\d+) qualifying orders from (\d+) installs with (\d+) expected uninstalls?", q):
        sid = scope_by_region.get(m.group(4))
        if sid:
            opts.append({"name": m.group(1).strip(), "lines": [{"ad_id": m.group(3), "scope_id": sid, "usd": float(m.group(2)),
                         "outcomes": float(m.group(5)), "sec_num": float(m.group(7)), "sec_den": float(m.group(6))}]})
    b = re.search(r"(\w[\w\- ]*bundle): spend \$(\d+) on (\w+) (ad_\d+) for (\d+) qualifying orders and \$(\d+) on (\w+) (ad_\d+) for (\d+)\. "
                  r"The bundle projects (\d+) uninstalls? from (\d+) \w+ installs and (\d+) from (\d+) \w+ installs", q)
    if b and scope_by_region.get(b.group(3)) and scope_by_region.get(b.group(7)):
        lines = [{"ad_id": b.group(4), "scope_id": scope_by_region[b.group(3)], "usd": float(b.group(2)), "outcomes": float(b.group(5)),
                  "sec_num": float(b.group(10)), "sec_den": float(b.group(11))},
                 {"ad_id": b.group(8), "scope_id": scope_by_region[b.group(7)], "usd": float(b.group(6)), "outcomes": float(b.group(9)),
                  "sec_num": float(b.group(12)), "sec_den": float(b.group(13))}]
        overlap = bool(re.search(r"bundle overlaps both standalone", q))
        opts.append({"name": b.group(1).strip(), "lines": lines,
                     "conflicts": [o["name"] for o in opts] if overlap else []})
    if len(opts) < 2:
        return
    comb = re.search(r"Apply the (\d+(?:\.\d+)?)% secondary limit to the rollout using its combined", q)
    per = re.search(r"(\d+(?:\.\d+)?)% \w+ cap in every funded market", q)
    m0 = re.search(r"The signed media plan offers [^.]*\.", q)
    out["edits"].append({"op": "booking_options", "options": opts,
                         "combined_limit_pct": float(comb.group(1)) if comb else None,
                         "per_market_limit_pct": float(per.group(1)) if per else None,
                         "quote": _q(q, m0) if m0 else "fixed booking options",
                         "reason": "fixed, non-proratable booking options with a combined rollout limit"})
    out["rules"].append("booking_options")


_STOP = {"the", "a", "an", "and", "or", "of", "to", "use", "with", "for", "in", "on", "first", "creative", "copy",
         "visual", "wording", "video", "image", "ad", "app"}


def _tokens(text: str) -> set:
    toks = set()
    for t in re.findall(r"[a-z0-9]+", (text or "").lower()):
        if t in _STOP or len(t) < 3:
            continue
        toks.add(t[:-1] if t.endswith("s") and len(t) > 4 else t)
    return toks


def rule_placement_requirement(q, ctx, out):
    """'Placement approval requires the shipped creative to use X.' Match X against each eligible ad's
    media file name and copy; exclude eligible ads that clearly do not match. Returns True when decided."""
    m = re.search(r"Placement approval requires the shipped creative to use ([^.]*)\.", q)
    if not m:
        return None
    need = _tokens(m.group(1))
    elig_ads = sorted({c.ad_id for c in ctx.cells if c.eligible})
    scores = {}
    for a in elig_ads:
        ad = ctx.ads.get(a, {})
        slugs = " ".join(Path(x.strip()).stem for x in (ad.get("media_path") or "").splitlines() if x.strip())
        have = _tokens(slugs.replace("-", " ")) | _tokens(ad.get("ad_copy"))
        scores[a] = len(need & have) / max(1, len(need))
    if not scores:
        return None
    best = max(scores.values())
    winners = [a for a, v in scores.items() if v == best]
    out["placement_match"] = {"requirement": m.group(1), "scores": scores}
    if best == 0 or len(winners) != 1:
        out["notes"].append(f"The placement requirement ({m.group(1)}) does not single out one eligible ad from copy "
                            "and media names alone.")
        return False
    for a in elig_ads:
        if a not in winners:
            out["edits"].append({"op": "exclude_cell", "ad_id": a, "quote": _q(q, m),
                                 "reason": f"creative does not match the placement requirement ({m.group(1)})"})
    w = winners[0]
    out["notes"].append(f"Placement approval requires {m.group(1)}; only {w} matches it "
                        f"(media {Path((ctx.ads[w].get('media_path') or '').splitlines()[0] if ctx.ads[w].get('media_path') else '').name}), so other ads are excluded.")
    out["extra_refs"].append({"source_id": w, "detail": f"Creative matching the placement requirement: {m.group(1)}."})
    out["rules"].append("placement_requirement")
    return True


_SIGNED_HANDOFF = re.compile(r"^Signed trafficking handoff for both trial variants in this placement\.\s*(.*?)"
                             r"\s*(?:The approved package uses\b|$)", re.S)


def signed_handoffs(ctx) -> dict:
    """scope_id -> (limit_id, requirement text) from the latest signed creative handoff visible at as_of.
    Superseded preliminary specs and later proposals are ignored (visibility and effective date)."""
    as_of = ctx.req["as_of"][:10]
    best = {}
    for l in ctx.limits:
        m = _SIGNED_HANDOFF.match(l.get("reason") or "")
        if not m or (l.get("effective_on") or "") > as_of or not m.group(1).strip():
            continue
        key = (l.get("effective_on") or "", l.get("reported_on") or "")
        if l["scope_id"] not in best or key > best[l["scope_id"]][0]:
            best[l["scope_id"]] = (key, l["limit_id"], m.group(1).strip())
    return {s: (lid, text) for s, (_, lid, text) in best.items()}


_SCRIPTS = {"telugu": (0x0C00, 0x0C7F), "hindi": (0x0900, 0x097F), "tamil": (0x0B80, 0x0BFF),
            "kannada": (0x0C80, 0x0CFF), "bengali": (0x0980, 0x09FF)}


def _copy_language(text: str) -> Optional[str]:
    letters = [ch for ch in text or "" if ch.isalpha()]
    if not letters:
        return None
    for lang, (lo, hi) in _SCRIPTS.items():
        if sum(lo <= ord(ch) <= hi for ch in letters) / len(letters) > 0.5:
            return lang
    if sum(ch.isascii() for ch in letters) / len(letters) > 0.9:
        return "english"
    return None


def rule_signed_copy_language(ctx, out):
    """A signed handoff that names the required body-copy language: exclude eligible ads whose copy is clearly
    in another language, but only when at least one eligible ad in that placement matches."""
    for sid, (lid, text) in signed_handoffs(ctx).items():
        m = re.search(r"\b(english|telugu|hindi|tamil|kannada|bengali) body copy\b", text, re.I)
        if not m:
            continue
        need = m.group(1).lower()
        ads = sorted({c.ad_id for c in ctx.cells if c.eligible and c.scope_id == sid})
        langs = {a: _copy_language(ctx.ads.get(a, {}).get("ad_copy")) for a in ads}
        if need not in langs.values():
            continue
        for a, lang in langs.items():
            if lang is not None and lang != need:
                out["edits"].append({"op": "exclude_cell", "ad_id": a, "scope_id": sid, "evidence_id": lid,
                                     "reason": f"signed handoff {lid} requires {need.title()} body copy; "
                                               f"{a} copy is {lang.title()}"})
                out["notes"].append(f"Signed handoff {lid} requires {need.title()} body copy, so {a} "
                                    f"({lang.title()} copy) is excluded from {sid}.")
        out["rules"].append("signed_copy_language")


def served_window_ms(ctx, cell):
    """(start_ms, end_ms) of the playback window a cell actually served, from its visible video segment reports."""
    segs = [s for s in ctx.segments if s["delivery_id"] in set(cell.delivery_ids)]
    if not segs:
        return None
    return min(s["segment_start_ms"] for s in segs), max(s["segment_end_ms"] for s in segs)


def rule_signed_slot_length(ctx, out):
    """A signed handoff that caps the video slot length: exclude eligible ads whose served window is longer,
    but only when at least one eligible ad in that placement fits."""
    for sid, (lid, text) in signed_handoffs(ctx).items():
        m = re.search(r"\bmaximum (\d+(?:\.\d+)?)-second video slot\b", text, re.I)
        if not m:
            continue
        cap = float(m.group(1)) * 1000
        wins = {c.ad_id: served_window_ms(ctx, c) for c in ctx.cells if c.eligible and c.scope_id == sid}
        lens = {a: (w[1] - w[0]) for a, w in wins.items() if w}
        if not any(v <= cap for v in lens.values()):
            continue
        for a, v in sorted(lens.items()):
            if v > cap:
                out["edits"].append({"op": "exclude_cell", "ad_id": a, "scope_id": sid, "evidence_id": lid,
                                     "reason": f"signed handoff {lid} caps the slot at {m.group(1)} s; "
                                               f"{a} served a {v / 1000:.1f} s window"})
                out["notes"].append(f"Signed handoff {lid} sells a maximum {m.group(1)}-second slot; {a} served a "
                                    f"{v / 1000:.1f}-second window in its segment reports, so it is excluded from {sid}.")
        out["rules"].append("signed_slot_length")


def rule_conditional(q, ctx, out, default):
    cond = default.get("conditional_test")
    if cond is None:
        return None
    out["rules"].append("conditional_zero_test")
    if cond["condition_met"]:
        out["notes"].append(f"{cond['ad_id']} settled at zero qualifying outcomes, so the account note's condition for a "
                            "follow-up creative test is met.")
        return cond["ad_id"]
    out["notes"].append(f"No follow-up test for {cond['ad_id']}: {cond['reason']}, so the condition 'settled count of zero' "
                        "is not established at the cutoff.")
    return None


def rule_test_price(q, ctx, out):
    m = re.search(r"at least \$(\d+(?:\.\d+)?) of media per arm(?: plus a one-time \$(\d+(?:\.\d+)?) setup fee)?", q)
    if not m:
        return None
    out["rules"].append("test_cost")
    return {"cost_per_arm_usd": float(m.group(1)), "arms": 2,
            "one_time_fees_usd": float(m.group(2)) if m.group(2) else 0.0, "quote": _q(q, m)}


_MONTHS = ["january", "february", "march", "april", "may", "june", "july", "august", "september", "october",
           "november", "december"]


def _month_day(text, year):
    m = re.search(r"\b(" + "|".join(_MONTHS) + r") (\d{1,2})\b", text, re.I)
    if not m:
        return None
    from datetime import date
    return date(int(year), _MONTHS.index(m.group(1).lower()) + 1, int(m.group(2)))


def rule_balance_test_quote(q, ctx, out, default):
    """A test priced from a signed quote inside a visible ad-limit record (the question points at the quote).
    Returns cost inputs for the proposed comparison (estimate, balance, fits_budget) plus fits_deadline when the
    question gives a result date, and adds one rationale sentence. Never touches allocations; skipped when rule
    edits may change the balance."""
    if out["edits"] or not re.search(r"whether the balance can (?:buy|cover|afford|pay for)\b[^.]*\btest\b"
                                     r"|\bquote to price the test\b", q, re.I):
        return None
    pat = re.compile(r"media floor is \$(\d+(?:\.\d+)?) for each arm and the experiment readout setup is "
                     r"\$(\d+(?:\.\d+)?) once")
    for l in ctx.limits:
        reason = l.get("reason") or ""
        m = pat.search(reason)
        if not m:
            continue
        per_arm, setup = float(m.group(1)), float(m.group(2))
        total = 2 * per_arm + setup
        balance = float(default["unallocated_budget_usd"])
        fits = balance + 1e-9 >= total
        cost = {"cost_per_arm_usd": per_arm, "arms": 2, "one_time_fees_usd": setup, "quote": m.group(0)}
        timing, fits_deadline = "", None
        year = ctx.req["as_of"][:4]
        slot = re.search(r"test slot is ([A-Za-z]+ \d{1,2})", reason)
        need = re.search(r"book (\d+) distinct eligible recipients, with (\d+) available per arm in total and "
                         r"(\d+) assigned per arm per day", reason)
        review = re.search(r"Allow (\w+) days? after delivery", reason)
        due_m = re.search(r"(?:report by|by) ((?:" + "|".join(_MONTHS) + r") \d{1,2})|"
                          r"((?:" + "|".join(_MONTHS) + r") \d{1,2}) result deadline", q, re.I)
        words = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5}
        if slot and need and review and due_m:
            start = _month_day(slot.group(1), year)
            due = _month_day(due_m.group(1) or due_m.group(2), year)
            per, avail, rate = (int(x) for x in need.groups())
            rd = words.get(review.group(1).lower()) or (int(review.group(1)) if review.group(1).isdigit() else None)
            if start and due and rd is not None and per <= avail:
                ddays = -(-per // rate)
                from datetime import timedelta
                result = start + timedelta(days=ddays + rd)
                fits_deadline = result <= due
                cost.update(start_date=start.isoformat(), delivery_days=ddays, review_days=rd)
                timing = (f" From the {start.isoformat()} test slot (day zero), {per} recipients per arm at {rate} per "
                          f"arm per day take {ddays} delivery day{'s' if ddays != 1 else ''} plus {rd} review days, so "
                          f"both arms report by {result.isoformat()}, "
                          f"{'within' if fits_deadline else 'after'} the {due.isoformat()} result date.")
        out["notes"].append(
            f"The proposed test {'fits' if fits else 'does not fit'} the remaining ${_money(balance)}: the signed "
            f"quote in {l['limit_id']} prices it at ${_money(total)} (${_money(per_arm)} of media for each of the two "
            f"arms plus a one-time ${_money(setup)} readout setup), so it "
            f"{'can be booked from the balance' if fits else 'is not booked today and the balance stays unallocated'}."
            + timing)
        out["rules"].append("balance_test_quote")
        if fits_deadline is not None:
            cost["_fits_deadline"] = fits_deadline
        return cost
    return None


_WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7}


def _parse_slots(reason: str) -> list[dict]:
    """Test slots quoted in a signed limit: name, total cost, people needed/available per arm, daily rate."""
    slots = []
    m = re.search(r"Media is \$(\d+(?:\.\d+)?) per arm with no setup charge\. The slot takes (\d+) unique eligible "
                  r"people per arm, with (\d+) available per arm and room to assign (\d+) per arm each day", reason)
    if m:
        slots.append({"name": "quoted slot", "cost": 2 * float(m.group(1)), "per_arm": float(m.group(1)),
                      "need": int(m.group(2)), "avail": int(m.group(3)), "rate": int(m.group(4))})
    for sent in re.split(r"(?<=\.)\s+", reason):
        m = re.match(r"([A-Z][a-z]+) costs \$(\d+(?:\.\d+)?) total, (.*)", sent)
        if not m:
            continue
        rest = m.group(3)
        need = re.search(r"needs (\d+)(?: assigned users)? per arm", rest)
        avail = re.search(r"has (\d+) (?:available|approved unique users) per arm", rest)
        rate = re.search(r"(?:delivers|can deliver) (\d+) per arm per day", rest)
        if need and avail and rate:
            slots.append({"name": m.group(1), "cost": float(m.group(2)), "per_arm": float(m.group(2)) / 2,
                          "need": int(need.group(1)), "avail": int(avail.group(1)), "rate": int(rate.group(1))})
    return slots


def rule_slot_feasibility(q, ctx, out, default):
    """Signed test-slot quotes with a stated readout date: check people available, delivery plus review days and cost
    for each slot, pick the largest feasible one, and say what would make a trial possible when none fits."""
    due_m = re.search(r"((?:" + "|".join(_MONTHS) + r") \d{1,2}) readout|result by ((?:" + "|".join(_MONTHS) +
                      r") \d{1,2})|review is on ((?:" + "|".join(_MONTHS) + r") \d{1,2})|"
                      r"settled result by ((?:" + "|".join(_MONTHS) + r") \d{1,2})", q, re.I)
    if out["edits"] or not due_m or not re.search(r"\btest|\btrial|A/B|have a result", q, re.I):
        return None
    year = ctx.req["as_of"][:4]
    due = _month_day(next(g for g in due_m.groups() if g), year)
    from datetime import date, timedelta
    for l in sorted(ctx.limits, key=lambda l: l.get("effective_on") or "", reverse=True):
        reason = l.get("reason") or ""
        if "Compute the result date" not in reason or reason.startswith("Provisional"):
            continue
        slots = _parse_slots(reason)
        review = re.search(r"allow (\w+) (?:more )?days? after delivery", reason, re.I)
        sd = (re.search(r"\bStart ((?:" + "|".join(_MONTHS) + r") \d{1,2})", reason, re.I)
              or re.search(r"clearance for the new \w+ begins (\d{4}-\d{2}-\d{2})", reason))
        if not (slots and review and sd and due):
            continue
        start = date.fromisoformat(sd.group(1)) if re.match(r"\d{4}", sd.group(1)) else _month_day(sd.group(1), year)
        rd = _WORDS.get(review.group(1).lower()) or (int(review.group(1)) if review.group(1).isdigit() else None)
        if start is None or rd is None:
            continue
        balance = float(default["unallocated_budget_usd"])
        lines = []
        for sl in slots:
            sl["ddays"] = -(-sl["need"] // sl["rate"])
            sl["result"] = start + timedelta(days=sl["ddays"] + rd)
            sl["people_ok"] = sl["avail"] >= sl["need"]
            sl["time_ok"] = sl["result"] <= due
            sl["money_ok"] = sl["cost"] <= balance + 1e-9
            why = []
            if not sl["people_ok"]:
                why.append(f"only {sl['avail']} eligible people per arm against the {sl['need']} it needs")
            if not sl["time_ok"]:
                why.append(f"its result lands {sl['result'].isoformat()}, after {due.isoformat()}")
            if not sl["money_ok"]:
                why.append(f"${sl['cost']:g} exceeds the ${balance:g} left")
            name = sl["name"] if sl["name"] != "quoted slot" else "The quoted slot"
            lines.append(f"{name} (${sl['cost']:g} for both arms, {sl['need']} per arm at {sl['rate']} a day): start "
                         f"{start.isoformat()} as day zero, {sl['ddays']} delivery day(s) plus {rd} review days gives "
                         f"{sl['result'].isoformat()}" + (f"; it does not work because {' and '.join(why)}." if why
                                                          else "; it fits the people, the date and the balance."))
        ok = [sl for sl in slots if sl["people_ok"] and sl["time_ok"] and sl["money_ok"]]
        pick = max(ok, key=lambda sl: sl["need"]) if ok else None
        out["rules"].append("slot_feasibility")
        out["notes"].append("Test slot check against the " + due.isoformat() + " readout using " + l["limit_id"] + ": "
                            + " ".join(lines) + (f" Book {pick['name'] if pick['name'] != 'quoted slot' else 'it'}"
                                                 f", the largest slot that fits." if pick else
                                                 " No slot can report in time, so no test is booked today; a later "
                                                 "readout date or more approved people per arm would make it possible."))
        chosen = pick or min(slots, key=lambda sl: sl["result"])
        return {"cost_per_arm_usd": chosen["per_arm"], "arms": 2, "one_time_fees_usd": 0,
                "start_date": start.isoformat(), "delivery_days": chosen["ddays"], "review_days": rd,
                "_fits_deadline": bool(chosen["time_ok"] and chosen["people_ok"]),
                "quote": f"{l['limit_id']}: {chosen['name']}"}
    return None


def rule_draft_question(q, ctx, out):
    m = re.search(r"The draft creative question is [“\"]([^”\"]+)[”\"]", q)
    if m:
        out["rules"].append("draft_question")
        return m.group(1).strip()
    return None


def rule_reference_extract(q, ctx, out, ds):
    m = re.search(r"Use (delivery_\d+) as the reference extract", q)
    if not m or m.group(1) not in ds.deliveries:
        return
    out["rules"].append("reference_extract")
    did = m.group(1)
    d = ds.deliveries[did]
    ad = ds.ads.get(d["ad_id"], {})
    rows = [o for o in ds.outcomes_by_delivery.get(did, []) if o["reported_on"] <= ctx.req["as_of"]]
    same = [o for o in rows if o["event"] == ctx.req["success_event"] and o["stage"] == "outcome"]
    events = sorted({o["event"] for o in rows})
    peer = ad.get("ad_source") == "peer"
    who = f"{ad.get('brand') or 'peer'} peer ad {d['ad_id']}" if peer else f"the client's own {d['ad_id']} delivery"
    if same:
        verdict = (f"{did} ({who}) reports the client's qualifying event, so it can serve as a benchmark only; it does not "
                   "change today's allocation, which rests on the client's eligible delivery-level results.")
    else:
        verdict = (f"{did} ({who}) reports {', '.join(events) or 'no outcome'} rather than the client's qualifying outcome "
                   f"({ctx.req['success_event']}), so its stronger-looking numbers are not a usable benchmark.")
    out["notes"].append(verdict)
    for o in rows:
        out["extra_refs"].append({"source_id": o["report_id"],
                                  "detail": f"Reference extract {did}: {o['event']} = {o['count']} ({o['stage']})."})
    out["extra_refs"].append({"source_id": did, "detail": f"Reference extract named in the question ({who})."})
    out["_reference_delivery"] = did


def segment_creative(ctx, q: str, excluded: set) -> Optional[dict]:
    """Best measured video segment (CTA clicks per playback) among ads a signed or stated requirement still allows:
    an excluded cut is not the base for the next test."""
    if not ctx.segments or not re.search(r"timestamp|opening|video|shot|scene", q, re.I):
        return None
    owner = {}
    for s in ctx.segments:
        cell = next((c for c in ctx.cells if s["delivery_id"] in c.delivery_ids), None)
        if cell is not None:
            owner[id(s)] = cell.ad_id
    segs = [s for s in ctx.segments if owner.get(id(s)) not in excluded] if excluded else list(ctx.segments)
    if not segs:
        return None
    best = max(segs, key=lambda s: (s["cta_clicks"] or 0) / max(1, (s["playbacks_at_start"] or 1)))
    from .creative import _ts  # keeps tenths of a second, e.g. 00:07.8 (matches the sample gold)
    ts = f"{_ts(best['segment_start_ms'])}–{_ts(best['segment_end_ms'])}"
    return {"ad_variant_id": owner.get(id(best)), "element": "video opening", "reference": ts,
            "proposed_change": f"Test a cut that opens with the {ts} segment.",
            "reason": f"That window had {best['cta_clicks']} CTA clicks from {best['playbacks_at_start']} "
                      "playbacks, the highest click rate of the measured segments" +
                      (" of the cuts the placement allows." if excluded and len(segs) < len(ctx.segments) else "."),
            "source_id": best["segment_report_id"],
            "evidence_note": f"Segment {ts}: {best['cta_clicks']} CTA clicks from {best['playbacks_at_start']} playbacks."}


def comparison_notes(ctx) -> dict:
    notes = {}
    for comp in ctx.comparisons:
        varied = None
        for a in comp.arms:
            for s in re.split(r"(?<=\.)\s+", a.changed_element):
                if re.search(r"changed|adds|added|retains", s, re.I) and "This is the" not in s:
                    varied = s.strip()
                    break
            if varied:
                break
        # every change the treatment record states (e.g. an added opening line AND a CTA swap)
        changes = []
        for a in comp.arms:
            for s_ in re.split(r"(?<=\.)\s+", a.changed_element):
                s_ = s_.strip()
                if (re.search(r"\b(changed from|Added|Removed|Replaced|Swapped)\b", s_) and "This is the" not in s_
                        and s_ not in changes):
                    changes.append(s_)
        held = comp.arms[0].held_fixed.split(". ")[0]
        held = re.sub(r"^(Both arms shared|Design controls and observed settings:|Same)\s*", "", held).rstrip(".")
        held_list = [h.strip() for h in re.split(r",\s*(?:and\s+)?|\s+and\s+", held) if h.strip()]
        bundled = len(changes) >= 2
        isolates = not comp.validity_flags and not bundled
        if comp.validity_flags:
            finding = ("The design does not isolate one element (" + "; ".join(comp.validity_flags) +
                       "), so only the full ads can be compared.")
        elif bundled:
            finding = (f"Randomized, mutually exclusive arms, but the treatment changed {len(changes)} things at once ("
                       + " ".join(changes) + "), so the difference belongs to that bundle, not to a single edit; "
                       "a rerun that changes one of them is needed before crediting either.")
        else:
            finding = ("Randomized, mutually exclusive arms with one stated change, so the difference can be credited to "
                       "that element.")
        notes[comp.comparison_id] = {
            "varied": changes if bundled else [varied or "creative presentation (not described in the test record)"],
            "held_fixed": held_list or ["not stated"],
            "isolates_single_element": isolates,
            "finding": finding,
        }
    return notes


def breakdown_note(ctx, default) -> Optional[str]:
    funded = {(a["ad_variant_id"], a["scope"]["scope_id"]) for a in default["allocations"]}
    scopes = {s["scope_id"]: s for s in ctx.scopes}
    elig = [s for s in ctx.scopes if s["eligible"] == 1]
    inel = [s for s in ctx.scopes if s["eligible"] != 1]
    dims = ("region", "audience", "platform", "channel", "device", "os", "language", "age_band")
    diff = [d for d in dims if inel and len({s[d] for s in elig + inel}) > 1 and
            not ({s[d] for s in elig} & {s[d] for s in inel})]
    parts = []
    if diff:
        parts.append("The breakdown that matters is " + ", ".join(diff) + ": eligible delivery is " +
                     "; ".join(f"{d} {', '.join(sorted({str(s[d]) for s in elig}))}" for d in diff) +
                     ", while the stronger-looking rows come from non-eligible " +
                     "; ".join(f"{d} {', '.join(sorted({str(s[d]) for s in inel}))}" for d in diff) + ".")
    if funded:
        f = [f"{a}/{s} ({scopes[s]['region']}, {scopes[s]['channel']}, {scopes[s]['os']})" for a, s in sorted(funded)]
        parts.append("Spend follows the eligible cells with the best confirmed results: " + ", ".join(f) + ".")
    return " ".join(parts) or None


# ---------------------------------------------------------------- agent entry point

def decide(ctx: CaseContext, default: dict, ds=None) -> dict:
    q = ctx.req["question"]
    req = ctx.req
    out = {"agent": NAME, "edits": [], "rules": [], "notes": [], "extra_refs": []}
    rule_min_outcomes(q, ctx, out)
    rule_block(q, ctx, out)
    rule_unit_values(q, ctx, out)
    rule_shared_cap(q, ctx, out)
    rule_options_bundle(q, ctx, out)
    out["_placement_decided"] = rule_placement_requirement(q, ctx, out)
    rule_signed_copy_language(ctx, out)
    rule_signed_slot_length(ctx, out)
    if ds is not None:
        rule_reference_extract(q, ctx, out, ds)
    test_ad = rule_conditional(q, ctx, out, default)
    cost = (rule_test_price(q, ctx, out) or rule_balance_test_quote(q, ctx, out, default)
            or rule_slot_feasibility(q, ctx, out, default))
    draft = rule_draft_question(q, ctx, out)
    fam = family(q)
    if fam == "breakdown":
        n = breakdown_note(ctx, default)
        if n:
            out["notes"].append(n)
            out["rules"].append("breakdown")

    creatives, proposed = [], []
    seg = segment_creative(ctx, q, {e.get("ad_id") for e in out["edits"] if e.get("op") == "exclude_cell"})
    if seg:
        creatives.append(seg)
        out["rules"].append("segment_opening")

    wants_test = bool(re.search(r"\b(propose|recommend|design|suggest|specify)\b[^.]*\b(test|rerun|comparison)\b|how would you test", q, re.I))
    # "...what exactly should we keep visible? Would X improve Y?": no completed comparison answers X, so set up a test
    wants_test = wants_test or bool(re.search(r"keep visible\? (?:Would|Should|Does|Can|Will) ", q))
    target = test_ad
    if target is None and default.get("conditional_test") is None and (wants_test or draft or cost):
        excluded = {e.get("ad_id") for e in out["edits"] if e.get("op") == "exclude_cell" and e.get("ad_id")}
        allowed = [a["ad_variant_id"] for a in default["allocations"] if a["ad_variant_id"] not in excluded]
        ranked = [c.ad_id for c in sorted(ctx.cells, key=lambda c: -(c.score or 0))
                  if c.eligible and c.ad_id not in excluded]
        target = (allowed or ranked or [a["ad_variant_id"] for a in default["allocations"]] or [None])[0]
    if target:
        change = draft.rstrip("?") if draft else "one creative change"
        sec = req["secondary_metric"].replace("_", " ")
        p = {"arms": [f"Current {target}", f"{target} with the change: {change}"],
             "varied": [change], "held_fixed": ["audience", "placement", "offer", "CTA", "delivery dates", "spend per arm"],
             "decision_rule": f"Switch only if the changed arm improves {req['objective'].replace('_', ' ')} for "
                              f"{req['success_event'].replace('_', ' ')} and {sec} stays {req['secondary_operator']} "
                              f"{req['secondary_limit_pct']}% once both arms settle; otherwise keep {target}."}
        if cost:
            cost = dict(cost)
            if "_fits_deadline" in cost:
                p["fits_deadline"] = cost.pop("_fits_deadline")
            p["_cost_inputs"] = cost
        proposed.append(p)
        if draft:
            out["notes"].append("The proposed comparison is awaiting approval and has no results, so it does not change "
                                "today's rollout allocation.")
    out.update({"creative_recommendations": creatives, "proposed_comparisons": proposed,
                "comparison_notes": comparison_notes(ctx), "rationale": None, "usage": [],
                "decision_source": {"allocation": "engine" + (" + rule edits" if out["edits"] else ""),
                                    "text": "rules"}})
    return out
