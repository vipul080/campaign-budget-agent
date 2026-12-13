"""Deterministic grounding checks for model-written creative recommendations."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))

from campaign import creative  # noqa: E402
from campaign.context import build_context  # noqa: E402
from campaign.creative import CreativeRec  # noqa: E402
from campaign.data import Dataset, read_requests  # noqa: E402

DS = Dataset.load(ROOT / "dataset")
REQ = {r["case_id"]: r for r in read_requests(ROOT / "dataset" / "sample_marketing_requests.csv")}
CTX = build_context(DS, REQ["case_34"])          # ad_13 video with segment reports
PROMPT = creative.build_prompt(CTX, DS, {}, [])


def check(**kw):
    base = dict(ad_variant_id="ad_13", element="opening shot", proposed_change="Open on the pickup-time selector.",
                reason="The selector drew 29 CTA clicks.", reference=None, source_id=None)
    base.update(kw)
    return creative.validate([CreativeRec(**base)], CTX, DS, {}, PROMPT)


def test_trigger_matches_gold_style_asks():
    assert creative.asks_for_creative(REQ["case_34"]["question"])
    assert not creative.asks_for_creative("Split the $100 across eligible markets by cost per order.")


def test_segment_window_accepted_and_source_filled():
    ok, bad = check(reference="00:04–00:07.8")
    assert not bad and ok[0]["source_id"] == "video-segment_473"


def test_verbatim_copy_line_accepted():
    line = DS.ads["ad_13"]["ad_copy"].split("?")[0]
    ok, bad = check(reference=line)
    assert ok and not bad


def test_invented_reference_rejected():
    ok, bad = check(reference="a barista hands over a croissant")
    assert not ok and "verbatim" in bad[0]["error"]


def test_unknown_ad_and_hidden_source_rejected():
    assert check(ad_variant_id="ad_999")[1]
    assert check(source_id="video-segment_99999")[1]


def test_numbers_and_dollars_must_come_from_evidence():
    assert "numbers" in check(proposed_change="Say it drew 4321 clicks.")[1][0]["error"]
    ok, _ = check(reason="It drew 4321 clicks.")          # model reason is replaced by the engine's
    assert ok and "4321" not in ok[0]["reason"]
    assert "dollar" in check(proposed_change="Move $29 to this opening.")[1][0]["error"]


def test_new_idea_without_ad_allowed():
    ok, bad = check(ad_variant_id=None, reference=None, reason="Test it against the current opening.")
    assert ok and not bad


def test_repeating_existing_copy_rejected():
    copy = DS.ads["ad_13"]["ad_copy"]
    ok, bad = check(proposed_change=f"Use “{copy}”", reason="Keep it.")
    assert not ok and "repeats" in bad[0]["error"]


def test_near_copy_rejected():
    copy = DS.ads["ad_13"]["ad_copy"]
    ok, bad = check(proposed_change=copy.replace("Order", "Buy", 1), reason="x")
    assert not ok and "near-copy" in bad[0]["error"]
