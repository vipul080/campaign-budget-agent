"""Every proposed A/B comparison names one concrete change taken from the case's own evidence."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))

from campaign import rules  # noqa: E402
from campaign.context import build_context  # noqa: E402
from campaign.data import Dataset, read_requests  # noqa: E402
from campaign.pipeline import run_case  # noqa: E402
from campaign.proposals import asked_change, ground  # noqa: E402
from campaign import proposals as proposals_mod  # noqa: E402

DS = Dataset.load(ROOT / "dataset")
REQ = {r["case_id"]: r for r in read_requests(ROOT / "dataset" / "marketing_requests.csv")}
RULES = lambda ctx, default, **kw: rules.decide(ctx, default, DS)  # noqa: E731


def proposals(row):
    return [c for c in json.loads(row["comparisons_json"]) if c.get("status") == "proposed"]


def test_draft_question_with_curly_single_quotes_is_read():
    assert asked_change(REQ["case_82"]["question"])[0] == "should the ad show a passing test result before the demo preview"


@pytest.mark.parametrize("cid,needle", [
    ("case_121", "size cue earlier"),
    ("case_153", "cost-ownership example"),
    ("case_374", "lead with compatibility"),
    ("case_50", "dresser model check"),
])
def test_requested_change_becomes_arm_b(cid, needle):
    row, _ = run_case(DS, REQ[cid], RULES)
    (p,) = proposals(row)
    assert needle in p["arms"][1] and needle in p["varied"][0]
    assert p["arms"][0] != p["arms"][1] and p["held_fixed"]
    assert json.loads(row["creative_recommendations_json"]), "the requested change is also a creative recommendation"


def test_rerun_varies_the_sentence_the_arms_differed_on():
    row, _ = run_case(DS, REQ["case_107"], RULES)
    (p,) = proposals(row)
    assert "See what happens to your group chats" in p["varied"][0] and "household eligibility" in p["arms"][1]


def test_no_proposal_in_the_rules_run_is_generic():
    for cid, req in REQ.items():
        row, _ = run_case(DS, req, RULES)
        for p in proposals(row):
            assert p["varied"] != ["one creative change"], cid
            assert "%" in p["decision_rule"] and p["decision_rule"].startswith("Split"), cid


def test_ground_leaves_a_specific_proposal_alone():
    p = {"arms": ["A", "B"], "varied": ["opening shot"], "held_fixed": ["copy"], "decision_rule": "x"}
    assert ground(p, build_context(DS, REQ["case_82"]), [])[0] is p


@pytest.mark.parametrize("cid,result,fits", [
    ("case_433", "2026-02-25", True),    # Accelerated: 16/arm at 16/day, 1 + 2 days; Standard lands Feb 26
    ("case_459", "2026-02-25", False),   # Accelerated has only 13 approved people per arm against 16 needed
    ("case_426", "2026-12-14", False),   # overlay clearance starts Dec 11; 1 delivery + 2 review days > Dec 13
])
def test_signed_slot_feasibility(cid, result, fits):
    row, _ = run_case(DS, REQ[cid], RULES)
    (p,) = proposals(row)
    assert p["result_date"] == result and p["fits_deadline"] is fits
    assert "Test slot check" in row["rationale"]


def test_draft_comparison_answers_whether_it_affects_today():
    row, _ = run_case(DS, REQ["case_100"], RULES)
    assert "does not change today's rollout allocation" in row["rationale"]


def test_peer_idea_quotes_the_reference_extract_peer():
    row, _ = run_case(DS, REQ["case_72"], RULES)   # reference extract delivery_1984 is peer ad ad_91, not ad_88
    (cr,) = json.loads(row["creative_recommendations_json"])
    assert "ad_91" in cr["reason"] and cr["reference"] in DS.ads["ad_91"]["ad_copy"]


def test_repeat_claim_names_bundle_and_placements():
    row, _ = run_case(DS, REQ["case_80"], RULES)
    assert "whole set of changes in ad_178" in row["rationale"] and "scope_221 (US Eastern)" in row["rationale"]
    assert "cannot be repeated in scope_222" in row["rationale"]
    (c,) = [x for x in json.loads(row["comparisons_json"]) if x["status"] == "analyzed"]
    assert len(c["varied"]) == 2 and "not to a single edit" in c["finding"]


def test_open_creative_question_gets_a_test_on_the_placement_compliant_ad():
    row, _ = run_case(DS, REQ["case_61"], RULES)
    (p,) = proposals(row)
    assert "ad_64" in p["arms"][0] and "explain the first session more plainly" in p["varied"][0]
    assert "evidence cannot answer it yet" in row["rationale"]


def _ctx(cid):
    from campaign.context import build_context
    return build_context(DS, REQ[cid])


@pytest.mark.parametrize("text,element,ok", [
    ("Open the copy with “Check whether your dresser model is on the eligible list first.”", "copy line", True),
    ("Show the dresser model label close-up in the first frame, before the kit request screen.", "opening shot", True),
    ("Get 20% off your anchoring kit today.", "copy line", False),        # invented number and offer
    ("Should the ad mention the eligible dresser model?", "copy line", False),  # question, not a change
    ("Change the ad to also mention ad_02's offer.", "copy line", False),  # another ad
    ("Rewrite the opening line to be clearer.", "copy line", False),       # copy change with no new line
])
def test_treatment_validator(text, element, ok):
    assert proposals_mod.treatment_ok(text, element, "ad_01", _ctx("case_50"), None)[0] is ok


def test_validated_treatment_becomes_arm_b_and_a_recommendation():
    ctx = _ctx("case_55")
    p = {"arms": ["Current ad_46", "Changed ad_46"], "varied": ["one creative change"], "decision_rule": "x"}
    tr = {"target": "ad_46", "element": "copy line", "treatment": "Open with “See which DGX system fits your racks.”"}
    out, add = proposals_mod.ground(p, ctx, [], tr)
    assert "See which DGX system fits your racks" in out["arms"][1] and out["varied"][0].startswith("copy line")
    assert add["proposed_change"] == tr["treatment"]


def test_assignment_question_is_answered_both_ways():
    row, _ = run_case(DS, REQ["case_219"], RULES)   # arm_02 pooled a non-eligible scope
    assert "cannot be credited or promoted" in row["rationale"]
    (p,) = proposals(row)
    assert "scope_137" in p["arms"][0] and "scope_137" in p["arms"][1] and "Promote ad_146 only if" in p["decision_rule"]
    row, _ = run_case(DS, REQ["case_412"], RULES)   # clean randomized design
    assert "can be credited and promoted" in row["rationale"] and not proposals(row)


def test_segment_recommendation_builds_on_the_booked_cut():
    row, _ = run_case(DS, REQ["case_126"], RULES)
    funded = {a["ad_variant_id"] for a in json.loads(row["allocations_json"])}
    crs = json.loads(row["creative_recommendations_json"])
    assert crs and all(c["ad_variant_id"] in funded for c in crs)
    (p,) = proposals(row)
    assert "its current opening" in p["arms"][0] and "segment" in p["arms"][1]


@pytest.mark.parametrize("phrase,change", [
    ("Would explaining the first session more plainly improve verified opens", "explain the first session more plainly"),
    ("Does moving the first-order cue earlier reduce low-intent installs", "move the first-order cue earlier"),
    ("Would a delivery promise callout help late gift shoppers", "add a delivery promise callout"),
    ("Should holiday pickup availability lead the ad", "make holiday pickup availability lead the ad"),
])
def test_asked_change_becomes_an_instruction(phrase, change):
    assert proposals_mod.as_change(phrase) == change
