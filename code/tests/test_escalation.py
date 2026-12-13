"""Hybrid agent escalation: disagreement queue, Gemini review, and graceful degradation.

Uses fake model clients, so no model server, key or network is needed.
"""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))

from campaign import agent_hybrid, rules  # noqa: E402
from campaign.agent_hybrid import HybridAgent, LocalEdits  # noqa: E402
from campaign.agent_llm import FlatEdit  # noqa: E402
from campaign.data import Dataset, read_requests  # noqa: E402
from campaign.llm import CacheMiss, DailyQuotaExhausted  # noqa: E402
from campaign.pipeline import run_case  # noqa: E402

DS = Dataset.load(ROOT / "dataset")
REQ = {r["case_id"]: r for r in read_requests(ROOT / "dataset" / "marketing_requests.csv")}
CASE = "case_157"          # flagged for the model by rules.classify()


class Fake:
    def __init__(self, provider, result=None, exc=None):
        self.provider, self.model, self.models = provider, f"fake-{provider}", [f"fake-{provider}"]
        self.result, self.exc, self.calls, self.ledger = result, exc, [], []

    def generate(self, *, system, parts, schema=None, tag="", case_id="", max_output_tokens=0):
        self.calls.append(tag)
        if tag.startswith("describe_media"):
            from campaign.agent_llm import MediaDescription
            return MediaDescription(summary="an ad", timeline=[], on_screen_text=[], people_objects_setting=[],
                                    framing_notes=""), {}
        if self.exc:
            raise self.exc
        self.ledger.append({"model": self.model, "from_cache": False})
        return self.result, {"input_tokens": 1, "output_tokens": 1}

    def unload(self, *a):
        pass

    def write_usage(self, n):
        pass


def funded_ad(case):
    _, trace = run_case(DS, REQ[case], lambda ctx, d, **kw: rules.decide(ctx, d, DS))
    final = [s for s in trace["steps"] if s.get("name") == "final_plan"][-1]["result"]["allocations"]
    assert final, "test needs a case where the rules fund something"
    return final[0]["ad_variant_id"]


def make(text, review, monkeypatch, tmp_path, default="rules"):
    monkeypatch.setattr(agent_hybrid, "QUEUE", tmp_path / "queue.jsonl")
    monkeypatch.setenv("DISAGREE_DEFAULT", default)
    a = HybridAgent(DS, text_client=text, vision_client=Fake("ollama"))
    a.vision = Fake("ollama")
    a.reviewer = review
    return a


def conflicting_edit():
    ad = funded_ad(CASE)
    q = REQ[CASE]["question"][:25]
    return LocalEdits(question_reading="x", edits=[FlatEdit(op="exclude_cell", ad_id=ad, quote=q, reason="test")])


def run(agent):
    _, trace = run_case(DS, REQ[CASE], agent)
    return trace["steps"][-1 if trace["steps"][-1]["kind"] == "agent" else -4], trace


def src_of(trace):
    return [s for s in trace["steps"] if s["kind"] == "agent"][-1]["output"]["decision_source"]


def test_agreement_skips_gemini(monkeypatch, tmp_path):
    review = Fake("gemini", LocalEdits(question_reading="r", edits=[]))
    a = make(Fake("ollama", LocalEdits(question_reading="ok", edits=[])), review, monkeypatch, tmp_path)
    _, trace = run(a)
    assert review.calls == [] and a.queue == []
    assert "disagreement" not in src_of(trace)


def test_disagreement_reviewed_by_gemini(monkeypatch, tmp_path):
    review = Fake("gemini", LocalEdits(question_reading="r", edits=[]))   # Gemini sides with the rules
    a = make(Fake("ollama", conflicting_edit()), review, monkeypatch, tmp_path)
    _, trace = run(a)
    assert review.calls[:1] == ["review_edits"]
    assert a.queue[0]["resolution"] == "reviewed: agrees with rules (kept rules)"
    a.write_usage(1)
    assert (tmp_path / "queue.jsonl").read_text().count(CASE) == 1


@pytest.mark.parametrize("exc", [DailyQuotaExhausted("quota"), CacheMiss("offline"), RuntimeError("no key")])
def test_gemini_unavailable_keeps_rules(monkeypatch, tmp_path, exc):
    a = make(Fake("ollama", conflicting_edit()), Fake("gemini", exc=exc), monkeypatch, tmp_path)
    row, trace = run_case(DS, REQ[CASE], a)
    base, _ = run_case(DS, REQ[CASE], lambda ctx, d, **kw: rules.decide(ctx, d, DS))
    assert a.queue[0]["resolution"] == "unresolved: kept rules"
    assert row["allocations_json"] == base["allocations_json"]


def test_unavailable_with_local_default(monkeypatch, tmp_path):
    a = make(Fake("ollama", conflicting_edit()), Fake("gemini", exc=DailyQuotaExhausted("q")), monkeypatch, tmp_path,
             default="local")
    row, _ = run_case(DS, REQ[CASE], a)
    base, _ = run_case(DS, REQ[CASE], lambda ctx, d, **kw: rules.decide(ctx, d, DS))
    assert a.queue[0]["resolution"].startswith("unresolved: kept local")
    assert row["allocations_json"] != base["allocations_json"]


def test_local_failure_and_no_reviewer_falls_back(monkeypatch, tmp_path):
    a = make(Fake("ollama", exc=ConnectionRefusedError("down")), None, monkeypatch, tmp_path)
    row, _ = run_case(DS, REQ[CASE], a)
    base, _ = run_case(DS, REQ[CASE], lambda ctx, d, **kw: rules.decide(ctx, d, DS))
    assert row["allocations_json"] == base["allocations_json"]
    assert a.queue[0]["reason"] == "local model failed"


def test_routine_case_never_calls_models(monkeypatch, tmp_path):
    routine = next(c for c, r in REQ.items() if not rules.classify(__import__("campaign.context", fromlist=["x"])
                                                                   .build_context(DS, r))["needs_llm"])
    text, review = Fake("ollama", exc=AssertionError("called")), Fake("gemini", exc=AssertionError("called"))
    a = make(text, review, monkeypatch, tmp_path)
    run_case(DS, REQ[routine], a)
    assert text.calls == [] and review.calls == []


def test_gemini_confirming_local_applies_it_only_when_enabled(monkeypatch, tmp_path):
    edit = conflicting_edit()
    a = make(Fake("ollama", edit), Fake("gemini", edit), monkeypatch, tmp_path)
    row, _ = run_case(DS, REQ[CASE], a)
    assert a.queue[0]["resolution"] == "reviewed: agrees with local model (kept rules)"
    monkeypatch.setenv("MODEL_ALLOC_EDITS", "1")
    a = make(Fake("ollama", edit), Fake("gemini", edit), monkeypatch, tmp_path)
    row, _ = run_case(DS, REQ[CASE], a)
    base, _ = run_case(DS, REQ[CASE], lambda ctx, d, **kw: rules.decide(ctx, d, DS))
    assert a.queue[0]["resolution"] == "reviewed: agrees with local model (applied)"
    assert row["allocations_json"] != base["allocations_json"]


def test_gemini_own_reading_keeps_rules(monkeypatch, tmp_path):
    other = LocalEdits(question_reading="r", edits=[FlatEdit(op="max_cells", n=1, quote=REQ[CASE]["question"][:20], reason="t")])
    a = make(Fake("ollama", conflicting_edit()), Fake("gemini", other), monkeypatch, tmp_path)
    row, _ = run_case(DS, REQ[CASE], a)
    base, _ = run_case(DS, REQ[CASE], lambda ctx, d, **kw: rules.decide(ctx, d, DS))
    assert a.queue[0]["resolution"].endswith("(kept rules)")
    assert row["allocations_json"] == base["allocations_json"]
