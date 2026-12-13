"""Signed creative handoffs (ad-limit records) must decide which creative is eligible for a placement.

Twin cases share their data but carry opposite signed requirements; funding the same ad in both twins was the bug.
Copy language is decided in code; image requirements use the local vision model's cached verdicts."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))

from campaign import rules  # noqa: E402
from campaign.agent_hybrid import HandoffCheck, HybridAgent  # noqa: E402
from campaign.context import build_context  # noqa: E402
from campaign.data import Dataset, read_requests  # noqa: E402
from campaign.pipeline import run_case  # noqa: E402

DS = Dataset.load(ROOT / "dataset")
REQ = {r["case_id"]: r for r in read_requests(ROOT / "dataset" / "marketing_requests.csv")}
RULES = lambda ctx, default, **kw: rules.decide(ctx, default, DS)  # noqa: E731

# checked by eye against the served creative (see log.txt): case -> the only ad the signed handoff allows
TRUTH = {
    "case_241": "ad_211", "case_579": "ad_210",   # general vs "for Financial Services" guide cover
    "case_588": "ad_218", "case_78": "ad_219",    # all-black vs white Air Monarch IV
    "case_409": "ad_212", "case_305": "ad_213",   # tilted-dresser demo vs written-headline asset
    "case_93": "ad_214", "case_454": "ad_215",    # dark vs silver device hero
    "case_455": "ad_217", "case_388": "ad_216",   # Telugu vs English body copy
}


def funded(row):
    return [a["ad_variant_id"] for a in json.loads(row["allocations_json"])]


def test_signed_handoff_uses_signed_record_not_preliminary_or_next_proposal():
    ctx = build_context(DS, REQ["case_241"])
    (lid, text), = rules.signed_handoffs(ctx).values()
    assert lid in ("ad-limit_879", "ad-limit_880") and "general edition" in text and "Preliminary" not in text


def test_copy_language_detection():
    assert rules._copy_language(DS.ads["ad_216"]["ad_copy"]) == "english"
    assert rules._copy_language(DS.ads["ad_217"]["ad_copy"]) == "telugu"


@pytest.mark.parametrize("cid", ["case_455", "case_388"])
def test_copy_language_twins_without_any_model(cid):
    row, _ = run_case(DS, REQ[cid], RULES)
    assert funded(row) == [TRUTH[cid]]


class FakeVision:
    provider, model, models = "fake", "fake-vl", ["fake-vl"]

    def __init__(self, answers):
        self.answers, self.ledger = answers, []

    def generate(self, *, system, parts, schema=None, tag="", case_id="", max_output_tokens=0):
        name = Path(parts[0].path).name
        v = self.answers[name]
        if isinstance(v, Exception):
            raise v
        return HandoffCheck(visible_details="test", meets_requirement=v), {}

    def unload(self, *a):
        pass


GENERAL, FINSERV = "api-platform-guide-908447204974668.jpg", "api-platform-finserv-guide-4126846444292440.jpg"


@pytest.mark.parametrize("answers,excluded", [
    ({GENERAL: "yes", FINSERV: "no"}, {"ad_210"}),                    # clear pass + clear fail -> exclude the fail
    ({GENERAL: "yes", FINSERV: "unclear"}, set()),                    # uncertain -> no exclusion
    ({GENERAL: "no", FINSERV: "no"}, set()),                          # nothing passes -> leave the engine alone
    ({GENERAL: "yes", FINSERV: RuntimeError("offline")}, set()),      # call failed -> no exclusion
])
def test_image_check_only_excludes_on_clear_evidence(answers, excluded):
    agent = HybridAgent(DS, text_client=FakeVision({}), vision_client=FakeVision(answers))
    ctx = build_context(DS, REQ["case_241"])
    out = {"edits": [], "notes": [], "extra_refs": [], "rules": []}
    agent._handoff_images(ctx, out)
    got = {e["ad_id"] for e in out["edits"] if e["op"] == "exclude_cell"}
    assert got == excluded
    assert all(e["evidence_id"] in ("ad-limit_879", "ad-limit_880") for e in out["edits"])


@pytest.mark.parametrize("cid", sorted(TRUTH))
def test_twin_pairs_fund_the_creative_the_signed_handoff_allows(cid, monkeypatch):
    # the vision verdicts are stubbed with the hand-checked answer (the allowed image "yes", its twin "no"), so this
    # tests the exclusion wiring end to end without a model, a response cache, network or keys
    monkeypatch.setenv("GEMINI_DISABLE", "1")   # no reviewer tier: nothing here may reach a network model
    monkeypatch.setenv("CREATIVE_DISABLE", "1")
    ctx = build_context(DS, REQ[cid])
    imgs = {a: Path(ctx.ads[a]["media_path"]).name for a in {c.ad_id for c in ctx.cells}
            if (ctx.ads[a].get("media_path") or "").lower().endswith((".jpg", ".jpeg", ".png", ".webp"))}
    answers = {name: ("yes" if a == TRUTH[cid] else "no") for a, name in imgs.items()}
    row, _ = run_case(DS, REQ[cid], HybridAgent(DS, text_client=FakeVision({}), vision_client=FakeVision(answers)))
    assert funded(row) == [TRUTH[cid]]


CACHE = Path(__file__).resolve().parents[1] / "cache" / "llm"


@pytest.mark.skipif(not CACHE.is_dir() or not any(CACHE.iterdir()), reason="no local model-response cache "
                    "(it is not shipped in code.zip); the stubbed test above covers the logic")
@pytest.mark.parametrize("cid", sorted(TRUTH))
def test_twin_pairs_replay_recorded_vision_answers(cid, monkeypatch):
    monkeypatch.setenv("LLM_OFFLINE", "1")
    row, _ = run_case(DS, REQ[cid], HybridAgent(DS))
    assert funded(row) == [TRUTH[cid]]


def test_slot_length_rule_excludes_the_cut_that_runs_past_the_sold_slot():
    # ad-limit_771 sells a maximum 4-second slot; ad_193 served 0-10.0 s, ad_192 served 0-3.9 s
    row, _ = run_case(DS, REQ["case_249"], RULES)
    assert funded(row) == ["ad_192"]
    row, _ = run_case(DS, REQ["case_394"], RULES)   # twin: full-length presentation approved
    assert funded(row) == ["ad_193"]
