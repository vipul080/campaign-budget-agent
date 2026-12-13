"""LLM agent. It reads the question, the brief and the deterministic fact sheet and
returns typed edits plus the text fields. It never outputs dollar amounts; the
engine re-solves after the edits and the proof checker validates the result.

Tools the agent relies on (all deterministic, run before the call and shown to it):
  build_context / fact_sheet  -> cells, caps, limits, comparisons, segments, ads
  default_plan                -> the engine's allocation with per-cell reasons
  conditional_zero_test       -> settled-zero conditions written into the question
  describe_media              -> one cached multimodal description per asset (LLM)
  test_cost                   -> cost/date arithmetic for proposed tests (engine)
"""
from __future__ import annotations

import json
import mimetypes
import re
from datetime import date, timedelta
from pathlib import Path
from typing import Literal, Optional

from pydantic import BaseModel, Field

from .context import CaseContext, fact_sheet
from .llm import LLMClient, Part

PROMPTS = Path(__file__).resolve().parents[1] / "prompts"


# ---------------------------------------------------------------- schemas (flat for provider JSON modes)

class FlatEdit(BaseModel):
    op: Literal["exclude_cell", "include_cell", "set_unit_value", "min_outcomes", "tighten_cap",
                "block_mode", "max_cells"]
    ad_id: Optional[str] = None
    scope_id: Optional[str] = None
    usd: Optional[float] = None
    n: Optional[int] = None
    max_blocks: Optional[int] = None
    projected_floor: Optional[bool] = None
    quote: Optional[str] = None
    evidence_id: Optional[str] = None
    reason: str


class ComparisonNote(BaseModel):
    comparison_id: str
    varied: list[str]
    held_fixed: list[str]
    isolates_single_element: bool
    finding: str


class TestCostInputs(BaseModel):
    cost_per_arm_usd: Optional[float] = None
    arms: Optional[int] = None
    one_time_fees_usd: Optional[float] = None
    start_date: Optional[str] = None
    delivery_days: Optional[int] = None
    review_days: Optional[int] = None
    quote: Optional[str] = None


class ProposedTest(BaseModel):
    arms: list[str]
    varied: list[str]
    held_fixed: list[str]
    decision_rule: str
    cost_inputs: Optional[TestCostInputs] = None


class CreativeRec(BaseModel):
    ad_variant_id: Optional[str] = None
    element: str
    reference: Optional[str] = None
    proposed_change: str
    reason: str
    source_id: Optional[str] = None


class Ref(BaseModel):
    source_id: str
    detail: str


class AgentDecision(BaseModel):
    question_reading: str = Field(description="One or two sentences: what the client asks and every special rule in the question.")
    edits: list[FlatEdit]
    comparison_notes: list[ComparisonNote]
    proposed_tests: list[ProposedTest]
    creative_recommendations: list[CreativeRec]
    extra_refs: list[Ref]
    rationale: str


class MediaDescription(BaseModel):
    summary: str
    timeline: list[str] = Field(description="'mm:ss-mm:ss: what is seen/heard, on-screen text' entries; empty for images")
    on_screen_text: list[str]
    people_objects_setting: list[str]
    product_or_demo_first_visible: Optional[str] = None
    framing_notes: str


# ---------------------------------------------------------------- deterministic test-cost tool

def test_cost(ci: TestCostInputs, available_usd: float) -> dict:
    out: dict = {}
    if ci.cost_per_arm_usd is not None:
        arms = ci.arms or 2
        est = ci.cost_per_arm_usd * arms + (ci.one_time_fees_usd or 0)
        est = int(est) if est == int(est) else round(est, 2)
        out.update(estimated_cost_usd=est, available_for_test_usd=available_usd, fits_budget=est <= available_usd + 1e-9)
    if ci.start_date and ci.delivery_days is not None:
        try:
            d = date.fromisoformat(ci.start_date) + timedelta(days=ci.delivery_days + (ci.review_days or 0))
            out["result_date"] = d.isoformat()
        except ValueError:
            pass
    return out


# ---------------------------------------------------------------- agent

class LLMAgent:
    accepts_feedback = True

    def __init__(self, client: Optional[LLMClient] = None):
        self.client = client or LLMClient()
        self.system = (PROMPTS / "agent_system.md").read_text(encoding="utf-8")
        self.media_system = (PROMPTS / "media_system.md").read_text(encoding="utf-8")
        self.name = f"llm:{self.client.provider}/{self.client.model}"
        import threading
        self._locks: dict[str, threading.Lock] = {}
        self._locks_guard = threading.Lock()

    def write_usage(self, n):
        self.client.write_usage(n)

    # media descriptions are shared across cases and cached
    def describe_media(self, rel_path: str, case_id: str, usage_log: list) -> dict:
        root = Path(__file__).resolve().parents[2] / "dataset"
        rel_path = next((x.strip() for x in rel_path.splitlines() if x.strip()), rel_path)  # first card of a carousel
        p = root / rel_path
        if not p.exists():
            return {"error": f"missing media {rel_path}"}
        mime = mimetypes.guess_type(p.name)[0] or "application/octet-stream"
        with self._locks_guard:
            lock = self._locks.setdefault(rel_path, __import__("threading").Lock())
        with lock:
            desc, usage = self.client.generate(system=self.media_system, parts=[Part(path=str(p), mime=mime),
                                           Part(text=f"Describe this ad creative ({p.name}).")],
                                               schema=MediaDescription, tag="describe_media", case_id=case_id)
        usage_log.append({"tag": "describe_media", "media": rel_path, **usage})
        return desc.model_dump()

    def __call__(self, ctx: CaseContext, default: dict, feedback: Optional[dict] = None) -> dict:
        usage_log: list[dict] = []
        req = ctx.req
        q = req["question"].lower()
        media = {}
        for ad_id, ad in ctx.ads.items():
            if ad.get("media_path"):
                media[ad_id] = {"path": ad["media_path"], "description": self.describe_media(ad["media_path"], req["case_id"], usage_log)}
        fs = fact_sheet(ctx)
        fs.pop("request", None)
        payload = {
            "request": req,
            "brief": ctx.brief,
            "fact_sheet": fs,
            "default_plan": default,
            "media": media,
        }
        parts = [Part(text="CASE DATA (JSON):\n" + json.dumps(payload, ensure_ascii=False, default=str))]
        needs_media = re.search(r"video|image|photo|timestamp|frame|opening|shot|scene|footage|caption|visual|render|crop", q)
        if needs_media:
            for ad_id, m in list(media.items())[:6]:
                p = Path(__file__).resolve().parents[2] / "dataset" / m["path"]
                if p.exists():
                    parts.append(Part(text=f"Attached creative for {ad_id} ({m['path']}):"))
                    parts.append(Part(path=str(p), mime=mimetypes.guess_type(p.name)[0]))
        if feedback:
            parts.append(Part(text="Your previous answer was checked. Fix these problems and answer again:\n" +
                              json.dumps(feedback, ensure_ascii=False)))
        dec, usage = self.client.generate(system=self.system, parts=parts, schema=AgentDecision,
                                          tag="decide" if not feedback else "decide_retry", case_id=req["case_id"])
        usage_log.append({"tag": "decide", **usage})
        return self._to_output(dec, usage_log)

    def _to_output(self, dec: AgentDecision, usage_log: list) -> dict:
        edits = []
        for e in dec.edits:
            d = {k: v for k, v in e.model_dump().items() if v is not None}
            edits.append(d)
        proposed = []
        for t in dec.proposed_tests:
            p = {"arms": t.arms, "varied": t.varied, "held_fixed": t.held_fixed, "decision_rule": t.decision_rule}
            if t.cost_inputs:
                p["_cost_inputs"] = t.cost_inputs.model_dump()
            proposed.append(p)
        notes = {n.comparison_id: {"varied": n.varied, "held_fixed": n.held_fixed, "finding": n.finding,
                                   "isolates_single_element": n.isolates_single_element}
                 for n in dec.comparison_notes}
        return {"agent": self.name, "question_reading": dec.question_reading, "edits": edits,
                "creative_recommendations": [c.model_dump() for c in dec.creative_recommendations],
                "proposed_comparisons": proposed, "comparison_notes": notes,
                "extra_refs": [r.model_dump() for r in dec.extra_refs], "rationale": dec.rationale,
                "usage": usage_log}
