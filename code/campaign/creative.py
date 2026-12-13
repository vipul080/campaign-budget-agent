"""Grounded creative recommendations written by a model, checked deterministically.

Used only when the question asks for a creative change (propose/recommend/draft... an edit, line,
opening, version...) and the rules produced none. The model sees the case's ads (copy, CTA, media
description with timeline), the video segment reports visible at the cutoff and the question. Every
recommendation is validated; anything not grounded is dropped:

* ad_variant_id is one of the case's ads (or null for a new idea).
* reference, when given, is a verbatim line of that ad's copy/CTA, a segment window from the video
  segment reports of that ad ("mm:ss–mm:ss" exactly as listed), or a phrase copied from that ad's
  media description.
* source_id, when given, is an evidence ID visible at the cutoff (segment report, ad, comparison ...).
* every number in proposed_change and reason appears in the material shown to the model, and no
  dollar amounts are proposed (budgets are the engine's job).
"""
from __future__ import annotations

import difflib
import re
from typing import Optional

from pydantic import BaseModel, Field

from .context import CaseContext

ASK = re.compile(r"\b(propose|recommend|suggest|draft|write|specify|make|create|give)\b[^.?]{0,90}?\b(edit|sentence|line|"
                 r"version|opening|headline|copy|creative|still|cta|caption|shot|frame|brief|image|video)\b", re.I)


def asks_for_creative(question: str) -> bool:
    return bool(ASK.search(question or ""))


class CreativeRec(BaseModel):
    ad_variant_id: Optional[str] = Field(description="ad ID from ADS, or null for a brand-new idea")
    element: str = Field(description="the part to keep/change/make, e.g. 'video opening', 'second sentence of the copy'")
    reference: Optional[str] = Field(default=None, description="exact copy line, segment window 'mm:ss–mm:ss' as listed, or media detail")
    proposed_change: str
    reason: str
    source_id: Optional[str] = Field(default=None, description="evidence ID backing the recommendation, e.g. video-segment_473 or ad_13")


class CreativeRecs(BaseModel):
    recommendations: list[CreativeRec] = Field(description="at most 2; empty if the evidence does not support one")


def _ts(ms: int) -> str:
    s = round(ms / 100) / 10            # tenths of a second
    m, sec = int(s // 60), round(s - 60 * int(s // 60), 1)
    return f"{m:02d}:{int(sec):02d}" if sec == int(sec) else f"{m:02d}:{sec:04.1f}"


def segment_windows(ctx: CaseContext, ds) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    for s in ctx.segments:
        ad = ds.deliveries.get(s["delivery_id"], {}).get("ad_id")
        if ad:
            out.setdefault(ad, []).append({**s, "window": f"{_ts(s['segment_start_ms'])}–{_ts(s['segment_end_ms'])}"})
    return out


def build_prompt(ctx: CaseContext, ds, media: dict, rule_notes: list[str]) -> str:
    segs = segment_windows(ctx, ds)
    lines = [f"QUESTION: {ctx.req['question']}",
             f"objective={ctx.req['objective']} success_event={ctx.req['success_event']}", "ADS:"]
    for a, ad in ctx.ads.items():
        lines.append(f"- {a} ({ad.get('ad_source')}): copy=\"{ad.get('ad_copy') or ''}\" cta=\"{ad.get('cta') or ''}\"")
        d = media.get(a)
        if d and not d.get("error"):
            lines.append(f"  media summary: {d.get('summary', '')[:400]}")
            if d.get("timeline"):
                lines.append("  media timeline: " + " | ".join(d["timeline"])[:700])
            if d.get("on_screen_text"):
                lines.append("  on-screen text: " + "; ".join(d["on_screen_text"])[:300])
            if d.get("framing_notes"):
                lines.append(f"  framing: {d['framing_notes'][:250]}")
        for s in segs.get(a, []):
            lines.append(f"  segment {s['segment_report_id']} window {s['window']}: {s['playbacks_at_start']} playbacks at start, "
                         f"{s['playbacks_at_end']} at end, {s['cta_clicks']} CTA clicks")
    if rule_notes:
        lines.append("ENGINE NOTES: " + " ".join(rule_notes)[:800])
    return "\n".join(lines)


def engine_reason(d: dict, ctx: CaseContext, ds) -> str:
    sid, ad = d.get("source_id"), d.get("ad_variant_id")
    for s in ctx.segments:
        if s["segment_report_id"] == sid:
            return (f"{sid} ({_ts(s['segment_start_ms'])}–{_ts(s['segment_end_ms'])}): {s['cta_clicks']} CTA clicks from "
                    f"{s['playbacks_at_start']} playbacks at the start of the window. Test it against the current version "
                    f"on {ctx.req['success_event'].replace('_', ' ')}.")
    if d.get("reference"):
        return (f"Based on {ad or 'the creative'}: “{d['reference']}”. Test it against the current version on "
                f"{ctx.req['success_event'].replace('_', ' ')} before changing the booking.")
    return f"Test it against the current version on {ctx.req['success_event'].replace('_', ' ')} before changing the booking."


def _norm(t: str) -> str:
    t = (t or "").lower().replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"').replace("—", "-").replace("–", "-")
    return re.sub(r"\s+", " ", t).strip(" .\"'")


def validate(recs: list[CreativeRec], ctx: CaseContext, ds, media: dict, prompt: str) -> tuple[list[dict], list[dict]]:
    segs = segment_windows(ctx, ds)
    ok, bad = [], []
    nums_ok = set(re.findall(r"\d+(?:\.\d+)?", prompt))
    for r in recs[:2]:
        d = r.model_dump()
        err = None
        ad = d["ad_variant_id"]
        if ad is not None and ad not in ctx.ads:
            err = f"unknown ad {ad}"
        elif d["reference"]:
            ref = _norm(d["reference"])
            ad_obj = ctx.ads.get(ad, {}) if ad else {}
            texts = [_norm(ad_obj.get("ad_copy") or ""), _norm(ad_obj.get("cta") or "")]
            md = media.get(ad) or {}
            texts.append(_norm(" ".join([md.get("summary", ""), md.get("framing_notes", "")] + md.get("timeline", [])
                                        + md.get("on_screen_text", []) + md.get("people_objects_setting", []))))
            windows = {_norm(s["window"]): s for s in segs.get(ad, [])}
            if ref in windows:
                d["source_id"] = d["source_id"] or windows[ref]["segment_report_id"]
            elif not (len(ref) >= 4 and any(ref in t for t in texts if t)):
                err = "reference is not a verbatim copy line, listed segment window or media detail"
        if not err and d["source_id"] and d["source_id"] not in ctx.evidence_ids:
            err = f"source_id {d['source_id']} not visible at the cutoff"
        if not err and re.search(r"\$\s?\d", d["proposed_change"]):
            err = "dollar amounts are not allowed in creative recommendations"
        if not err:
            stray = [n for n in re.findall(r"\d+(?:\.\d+)?", d["proposed_change"]) if n not in nums_ok]
            if stray:
                err = f"numbers not in the evidence: {stray[:4]}"
        if not err and (not d["proposed_change"].strip() or len(d["proposed_change"]) > 400):
            err = "empty or overlong proposed_change"
        if not err and ad is not None:
            cur = _norm((ctx.ads[ad].get("ad_copy") or "") + " " + (ctx.ads[ad].get("cta") or ""))
            quoted = [_norm(q) for q in re.findall(r"[\"“]([^\"”]{12,})[\"”]", d["proposed_change"])] or [_norm(d["proposed_change"])]
            if all(len(q) >= 12 and q in cur for q in quoted):
                err = "proposed_change repeats the ad's existing copy"
            elif any(difflib.SequenceMatcher(None, q, cur).ratio() > 0.85 or
                     (d["reference"] and difflib.SequenceMatcher(None, q, _norm(d["reference"])).ratio() > 0.85) for q in quoted):
                err = "proposed_change is a near-copy of the existing creative (no real change)"
        if err:
            bad.append({"rec": d, "error": err})
            continue
        # the reason is written by the engine from the cited evidence, never by the model
        d["model_reason"] = d["reason"]
        d["reason"] = engine_reason(d, ctx, ds)
        if d["source_id"]:
            d["evidence_note"] = d["reason"]
        ok.append({k: v for k, v in d.items() if v is not None})
    return ok, bad
