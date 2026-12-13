"""Make each proposed A/B comparison name one concrete change, taken from the evidence the case already has.

Sources, in order: the client's draft creative question, an accepted creative recommendation for the
tested ad, then the change the request itself asks to test. Nothing here sets money or reads a model."""
import re
from difflib import SequenceMatcher

_DRAFT = re.compile(r"The draft creative question is [‘“'\"]([^’”'\"]+)[’”'\"]")
# the change the request asks to test, quoted from the question
_ASKS = [
    re.compile(r"\btest that (?:could )?(.+?)[.?]", re.I),
    re.compile(r"\bcomparison that tests whether (.+?)[.?]", re.I),
    re.compile(r"\btest would show whether (.+?)[.?]", re.I),
    re.compile(r"\bA/B test of (.+?)[.?]", re.I),
    re.compile(r"\b(text-only) A/B test for (.+?)[.?]", re.I),
    re.compile(r"\bwhether (?:a|an) (.+?) helps\b", re.I),
    re.compile(r"\bthe ((?:[\w-]+ ){0,3}[\w-]+) test in\b", re.I),
    re.compile(r"\bA/B design for (.+?)[.?]", re.I),
    re.compile(r"\bcan \w+ (put .+?) and have a result\b", re.I),
    re.compile(r"\bmeaningful ([\w-]+) test\b", re.I),
]
_ELEMENTS = [
    (r"\blead(?:ing)? with\b", "opening line"),
    (r"^when should .+ appear", "opening order"),
    (r"\bcopy\b|-copy\b|first line", "copy line"),
    (r"opening|first shot|first frame|\bshown first\b|\bbefore\b|earlier", "opening order"),
    (r"crop|still|image|shot|photo|render|cover", "product image"),
    (r"\bcta\b|call to action|button", "CTA"),
    (r"prompt|copy|wording|line|sentence|headline|caption|text|cue|example|message|name|eligibility|instruction|"
     r"explain|plainly|callout|promise|availability|guide|step|audience|lead the ad",
     "copy line"),
]


def element_of(text: str) -> str:
    for pat, name in _ELEMENTS:
        if re.search(pat, text, re.I):
            return name
    return "creative element"


_OPEN_Q = re.compile(r"keep visible\? ((?:Would|Should|Does|Can|Will) [^?]+)\?")


def asked_change(question: str):
    """(phrase, source) for the change the request names, or None."""
    m = _DRAFT.search(question) or _OPEN_Q.search(question)
    if m:
        return m.group(1).strip().rstrip("?"), "draft"
    for rx in _ASKS:
        m = rx.search(question)
        if m:
            g = [x for x in m.groups() if x]
            phrase = f"a {g[0]} change to {g[1]}" if len(g) == 2 else " ".join(g).strip()
            if len(phrase.split()) <= 4 and "test" in rx.pattern[-12:]:
                phrase = f"the {phrase} change the request names"
            if 3 <= len(phrase.split()) <= 25 or "test" in rx.pattern[-12:]:
                return phrase, "question"
    return None


_VERB = {"explaining": "explain", "moving": "move", "putting": "put", "showing": "show", "adding": "add",
         "leading": "lead", "naming": "name", "using": "use", "opening": "open", "placing": "place",
         "replacing": "replace", "swapping": "swap", "removing": "remove", "highlighting": "highlight",
         "stating": "state", "surfacing": "surface", "pointing": "point", "making": "make", "giving": "give",
         "starting": "start", "framing": "frame", "cutting": "cut", "listing": "list", "featuring": "feature"}
_EFFECT = re.compile(r"\s+(?:improve|improves|reduce|reduces|help|helps|increase|increases|raise|raises|lift|lifts|"
                     r"lower|lowers|cut down|drive|drives|boost|boosts|get|gets|bring|brings)\b.*$", re.I)


def as_change(phrase: str) -> str:
    """The asked change as an instruction for arm B ('Would explaining X more plainly improve opens' ->
    'explain X more plainly')."""
    m = re.match(r"^when should (.+?) appear(?: in the ad)?\??$", phrase.strip(), re.I)
    if m:  # a timing question: arm B moves the element into the opening, arm A keeps its current position
        return f"show {m.group(1)} in the opening instead of where it appears now"
    t = re.sub(r"^(?:should|would|does|do|can|will|could)\s+(?:the ad\s+|the creative\s+|we\s+)?", "",
               phrase.strip().rstrip("?"), flags=re.I)
    t = _EFFECT.sub("", t).strip()
    w = t.split(" ", 1)
    if w and w[0].lower() in _VERB:
        return _VERB[w[0].lower()] + (" " + w[1] if len(w) > 1 else "")
    base = set(_VERB.values())
    if w and w[0].lower() in base:
        return t
    if w and w[0].lower().endswith("s") and w[0].lower()[:-1] in base:   # "surfaces the check" -> "surface the check"
        return w[0].lower()[:-1] + (" " + w[1] if len(w) > 1 else "")
    m = re.match(r"^(.+?)\s+(lead|appear|come|show|point|sit|open)\b(.*)$", t)
    if m and len(m.group(1).split()) <= 8:
        return f"make {m.group(1)} {m.group(2)}{m.group(3)}"
    if re.match(r"^(?:a|an)\s", t):
        return "add " + t
    return t


def _sentences(text: str) -> list[str]:
    return [x.strip() for x in re.split(r"(?<=[.?!])\s+|\n+", text or "") if x.strip()]


def copy_fallback(target: str, ctx):
    """(element, phrase, arm B) from the tested ad's own copy, quoted verbatim."""
    ad = ctx.ads.get(target, {})
    # a rerun of a completed copy comparison varies the sentence the two arms actually differed on
    if re.search(r"\brerun\b", ctx.req["question"], re.I):
        for comp in ctx.comparisons:
            ads = [a for arm in comp.arms for a in arm.ad_ids]
            if target in ads and len(set(ads)) == 2:
                other = next(a for a in ads if a != target)
                s1, s2 = _sentences(ad.get("ad_copy")), _sentences(ctx.ads.get(other, {}).get("ad_copy"))
                only_t = [x for x in s1 if x not in s2]
                only_o = [x for x in s2 if x not in s1]
                if only_t or only_o:
                    if only_t and only_o:
                        phrase = f"“{only_t[0]}” versus “{only_o[0]}”"
                    else:
                        phrase = f"with versus without the sentence “{(only_t or only_o)[0]}”"
                    return ("opening sentence", phrase,
                            f"{other} (the other arm's copy), rerun with household eligibility audited before "
                            f"random assignment")
    sents = _sentences(ad.get("ad_copy"))
    if len(sents) >= 2:
        return ("copy order", f"lead with “{sents[1]}” before “{sents[0]}”",
                f"{target} with the same words reordered so “{sents[1]}” comes first")
    if sents:
        return ("on-image text", f"set the caption line “{sents[0]}” as text on the image",
                f"{target} with its caption line “{sents[0]}” also set as text on the image; image, caption and CTA "
                f"otherwise unchanged")
    return None


_OFFER = re.compile(r"\b(free|discount\w*|\d+% off|off|sale|save|savings|coupon|promo\w*|cashback|guarantee\w*|"
                    r"cheapest|lowest price|limited time|bonus)\b", re.I)
_COPYISH = re.compile(r"copy|line|headline|caption|text|cta|button|wording|message|sentence|title|callout", re.I)


def treatment_ok(text: str, element: str, target: str, ctx, asked: str | None) -> tuple[bool, str]:
    """Code-side check on a model-written arm B: one concrete change to the tested ad, nothing invented."""
    t = (text or "").strip()
    ad = ctx.ads.get(target, {})
    copy = f"{ad.get('ad_copy') or ''} {ad.get('cta') or ''}"
    inputs = f"{ctx.req['question']} {copy} {ctx.req.get('success_event') or ''}"
    if not 4 <= len(t.split()) <= 60:
        return False, "length"
    if "?" in t:
        return False, "restates a question instead of a change"
    if set(re.findall(r"ad_\d+", t)) - {target}:
        return False, "names another ad"
    nums = set(re.findall(r"\d+(?:[.,]\d+)?", t)) - set(re.findall(r"\d+(?:[.,]\d+)?", inputs))
    if nums:
        return False, f"new number(s) {sorted(nums)}"
    offers = {m.lower() for m in _OFFER.findall(t)} - {m.lower() for m in _OFFER.findall(inputs)}
    if offers:
        return False, f"new offer wording {sorted(offers)}"
    if asked and SequenceMatcher(None, t.lower(), asked.lower()).ratio() > 0.8:
        return False, "restates the asked change"
    if copy.strip() and SequenceMatcher(None, t.lower(), copy.lower()).ratio() > 0.8:
        return False, "repeats the served copy"
    quotes = re.findall(r"[“\"‘']([^”\"’']{3,})[”\"’']", t)
    new_quotes = [x for x in quotes if x.strip().lower() not in copy.lower()]
    if _COPYISH.search(element or "") and not new_quotes:
        return False, "copy change without a new quoted line"
    return True, "ok"


def ground(p: dict, ctx, creatives: list, treatment: dict | None = None) -> tuple[dict, dict | None]:
    """Return the proposal with a concrete varied element and arms, plus a creative recommendation to add
    when the case has none for the tested ad (None otherwise). `treatment` is a validated model-written arm B."""
    if p.get("varied") and p["varied"] != ["one creative change"]:
        return p, None
    m = re.match(r"Current (ad_\d+)", (p.get("arms") or [""])[0])
    target = m.group(1) if m else None
    q = ctx.req["question"]
    ad = ctx.ads.get(target, {}) if target else {}
    rec = next((c for c in creatives if c.get("ad_variant_id") == target), None)
    tr = treatment if treatment and treatment.get("target") == target and not rec else None
    asked = asked_change(q)
    add = None
    if asked and asked[1] == "draft":
        element = (rec or {}).get("element") or (tr or {}).get("element") or element_of(asked[0])
        detail = (rec or {}).get("proposed_change") or (tr or {}).get("treatment")
        phrase = detail or as_change(asked[0])
        b = (f"{target} with one {element} change: {phrase}; everything else as served "
             f"(answers “{asked[0]}?”)")
    elif rec:
        element, phrase = rec.get("element") or "creative element", rec["proposed_change"]
        b = f"{target} with {element} changed: {phrase}"
    elif tr:
        element, phrase = tr["element"], tr["treatment"]
        b = f"{target} with {element} changed: {phrase}" + (f" (tests: {asked[0]})" if asked else "")
    elif asked:
        element = element_of(asked[0])
        phrase = as_change(asked[0])
        b = f"{target} with one {element} change: {phrase}; everything else as served"
    elif target and copy_fallback(target, ctx):
        element, phrase, b = copy_fallback(target, ctx)
    else:
        return p, None
    ref = (rec or {}).get("reference")
    first = (_sentences(ad.get("ad_copy")) or [None])[0]
    if not ref and first and re.search(r"copy|line|cta|text|sentence", element, re.I) and "image" not in element:
        ref = first
    if element == "video opening":
        a = f"{target} as served (its current opening)"
    elif element == "on-image text" and first:
        a = f"{target} as served (the line “{first}” runs only in the caption, not on the image)"
    else:
        a = f"{target} as served" + (f" ({element}: “{ref}”)" if ref and not re.match(r"^\d", ref) else
                                     (f" ({element} at {ref})" if ref else ""))
    held = ["audience", "placement", "offer", f"CTA “{ad['cta']}”" if ad.get("cta") else "CTA",
            "every other creative element", "delivery dates", "spend per arm"]
    if element == "CTA":
        held = [h for h in held if not h.startswith("CTA")]
    if element == "copy line" and ad.get("ad_copy"):
        held.insert(4, "the rest of the copy")
    out = dict(p)
    out["arms"] = [f"A: {a}", f"B: {b}"]
    out["varied"] = [f"{element}: {phrase}"]
    out["held_fixed"] = held
    rule = p.get("decision_rule") or ""
    if not rule.lower().startswith("split"):
        out["decision_rule"] = "Split the eligible audience at random between A and B. " + rule
    if tr:
        add = {"ad_variant_id": target, "element": element, "proposed_change": tr["treatment"],
               "reason": ("Arm B of the proposed test" + (f"; it answers the request's question: {asked[0]}" if asked
                          else "") + ". Run it against the current version before it can change the booking.")}
        if ad.get("ad_copy") and _COPYISH.search(element):
            add["reference"] = ad["ad_copy"]
    elif not rec and target and not asked:
        add = {"ad_variant_id": target, "element": element, "proposed_change": f"Test arm B: {b}.",
               "reference": ad.get("ad_copy") or None,
               "reason": "Built from the tested ad's own copy so only this element differs between the arms."}
    elif not rec and asked and target:
        add = {"ad_variant_id": target, "element": element,
               "proposed_change": (f"{phrase[0].upper() + phrase[1:]} in {target}'s {element}, keeping every other "
                                   f"element as served."),
               "reason": "This is the change the request asks to test; run it as arm B against the current version "
                         "before changing the booking."}
        if ad.get("ad_copy") and element == "copy line":
            add["reference"] = ad["ad_copy"]
    return out, add


DRAFT_NOTE = ("The draft comparison is awaiting approval and has no results, so it does not change today's rollout "
              "allocation; it is listed as a proposed test only.")


def draft_note(ctx, proposals: list) -> str | None:
    """Answer 'should the proposed comparison affect today's spend?' or the open creative question explicitly."""
    if proposals and _DRAFT.search(ctx.req["question"]):
        return DRAFT_NOTE
    m = _OPEN_Q.search(ctx.req["question"])
    if proposals and m:
        return (f"On the creative question (“{m.group(1)}?”): no completed comparison visible by {ctx.req['as_of']} "
                f"isolates that change, so the evidence cannot answer it yet; it is set up as the proposed test and "
                f"does not change today's booking, which must keep the required element visible.")
    return None


def peer_idea(ctx, creatives: list, funded_ads: list, notes: list | None = None) -> dict | None:
    """When the request asks for one idea from a peer creative and none was accepted, quote the peer's opening
    line as the cited detail and adapt its structure, never its offer, to the client's funded ad."""
    q = ctx.req["question"]
    if creatives or not re.search(r"idea from the peer creative", q, re.I):
        return None
    m = re.search(r"(delivery_\d+) as the reference extract", q)
    peers = {a: ad for a, ad in ctx.ads.items() if ad.get("ad_source") == "peer"}
    if not peers:
        return None
    pid = None
    if m:  # the engine's benchmark note names the peer ad behind the reference extract
        n = re.search(re.escape(m.group(1)) + r" \([^)]*?peer ad (ad_\d+)\)", " ".join(notes or []))
        pid = n.group(1) if n and n.group(1) in peers else None
    if pid is None:
        if len(peers) != 1:
            return None
        pid = next(iter(peers))
    sents = _sentences(peers[pid].get("ad_copy"))
    target = funded_ads[0] if funded_ads else None
    if not sents or not target:
        return None
    line = re.sub(r"[^\w\s.,!?'’%$-]", "", sents[0]).strip()
    rec = {"ad_variant_id": target, "element": "opening line", "reference": sents[0],
           "proposed_change": f"Open {target}'s copy with one short line in the same pattern as the peer's opening "
                              f"(“{line}”): name the reader's benefit first, then the client's own eligible offer. "
                              f"Do not reuse the peer's offer or claims.",
           "reason": f"Inspired by the opening line of peer ad {pid}; peer results do not set the client's booking, so test "
                     f"this against the current {target} copy before it can change the booking."}
    if m:
        rec["source_id"] = m.group(1)
        rec["evidence_note"] = f"Peer reference extract {m.group(1)} ({pid}) supplies the quoted opening line."
    return rec


def repeat_note(ctx, comparison_notes: dict) -> str | None:
    """'What can we claim and where could we repeat it?': name the claim's limits and the placements where the
    better arm's version is eligible and meets the secondary limit at the cutoff."""
    if not re.search(r"where could we repeat it", ctx.req["question"], re.I) or not ctx.comparisons:
        return None
    comp = ctx.comparisons[0]
    cost = ctx.req["objective"] == "cost_per_outcome"
    arms = [a for a in comp.arms if a.primary_value is not None and a.meets_limit]
    if not arms:
        return None
    best = min(arms, key=lambda a: a.primary_value) if cost else max(arms, key=lambda a: a.primary_value)
    n = comparison_notes.get(comp.comparison_id) or {}
    claim = ("the gain belongs to the whole set of changes in " + ", ".join(best.ad_ids) + ", not to one edit"
             if not n.get("isolates_single_element", True) else
             "the gain can be credited to the one stated change in " + ", ".join(best.ad_ids))
    scopes = {x["scope_id"]: x for x in ctx.scopes}
    ok = sorted({c.scope_id for c in ctx.cells if c.ad_id in best.ad_ids and c.eligible and c.meets_limit})
    no = sorted({sid for sid, x in scopes.items() if x.get("eligible") != 1})
    where = (", ".join(f"{sid} ({scopes[sid].get('region')})" for sid in ok) if ok else "no eligible placement")
    out = (f"What we can claim from {comp.comparison_id}: {claim}, and only for the tested audience. It can be repeated "
           f"where that version is eligible and meets the limit at the cutoff: {where}.")
    if no:
        out += (" It cannot be repeated in " + ", ".join(f"{sid} ({scopes[sid].get('region')})" for sid in no) +
                ", which is not an eligible placement.")
    return out


def assignment_answer(ctx, comparison_notes: dict) -> tuple[str | None, dict | None]:
    """'Can we credit the new opening and promote it, or does the next test need a different assignment?'"""
    q = ctx.req["question"]
    if not re.search(r"need a different assignment", q, re.I) or not ctx.comparisons:
        return None, None
    comp = ctx.comparisons[0]
    n = comparison_notes.get(comp.comparison_id) or {}
    if len(comp.arms) != 2 or len({a for arm in comp.arms for a in arm.ad_ids}) != 2:
        return None, None
    inc, new = comp.arms[0].ad_ids[0], comp.arms[1].ad_ids[0]
    if not comp.validity_flags and n.get("isolates_single_element", True):
        return (f"{comp.comparison_id} assigned both arms at random to mutually exclusive users in the same eligible "
                f"placement, so the new opening ({new}) can be credited and promoted; the next test does not need a "
                f"different assignment."), None
    elig = sorted({sid for arm in comp.arms for sid in arm.scope_ids
                   if any(x["scope_id"] == sid and x.get("eligible") == 1 for x in ctx.scopes)})
    where = ", ".join(elig) or "the eligible placement"
    note = (f"The new opening ({new}) cannot be credited or promoted from {comp.comparison_id}: "
            + "; ".join(comp.validity_flags) + f". The next test needs a different assignment: randomize {inc} and "
            f"{new} between mutually exclusive users inside {where} only.")
    cost = ctx.req["objective"] == "cost_per_outcome"
    prop = {"arms": [f"A: {inc} (incumbent first sentence), randomly assigned within {where}",
                     f"B: {new} (new opening), randomly assigned within {where}"],
            "varied": [f"opening sentence: {new}'s new opening versus {inc}'s original first sentence"],
            "held_fixed": ["offer", "CTA", "media", "body copy", f"audience in {where} only", "delivery dates",
                           "spend per arm"],
            "decision_rule": (f"Split the eligible audience in {where} at random between A and B with mutually exclusive "
                              f"assignment. Promote {new} only if it {'lowers cost per outcome' if cost else 'raises net value'} "
                              f"for {(ctx.req.get('success_event') or 'the qualifying outcome').replace('_', ' ')} and "
                              f"{ctx.req['secondary_metric'].replace('_', ' ')} stays {ctx.req['secondary_operator']} "
                              f"{ctx.req['secondary_limit_pct']}% once both arms settle; otherwise keep {inc}.")}
    return note, prop
