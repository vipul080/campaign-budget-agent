"""Regression tests: worked samples plus hand-checked tricky scored cases.

Run from the repository root:  python -m pytest code/tests -q
Each tricky case records why the expected answer is right, so a future change
that breaks it fails loudly instead of silently shifting 500 rows.
"""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))

from campaign import agent_mock  # noqa: E402
from campaign.context import build_context  # noqa: E402
from campaign.data import Dataset, read_requests  # noqa: E402
from campaign.engine import build_cells, conditional_zero_test  # noqa: E402
from campaign.pipeline import parse_edits, run_case  # noqa: E402
from campaign.solver import IncludeCell, TightenCap, solve  # noqa: E402

DS = Dataset.load(ROOT / "dataset")
REQ = {r["case_id"]: r for f in ("marketing_requests.csv", "sample_marketing_requests.csv")
       for r in read_requests(ROOT / "dataset" / f)}
GOLD = {r["case_id"]: r for r in read_requests(ROOT / "dataset" / "sample_output.csv")}


def norm(allocs):
    return sorted((a["ad_variant_id"], a["scope"]["scope_id"], float(a["allocation_usd"])) for a in allocs)


def run(cid):
    row, trace = run_case(DS, REQ[cid], agent_mock.decide)
    return row, trace


# ------------------------------------------------------------- worked samples

@pytest.mark.parametrize("cid", sorted(GOLD))
def test_sample_allocation_matches_gold(cid):
    row, _ = run(cid)
    assert norm(json.loads(row["allocations_json"])) == norm(json.loads(GOLD[cid]["allocations_json"]))
    assert abs(float(row["unallocated_budget_usd"]) - float(GOLD[cid]["unallocated_budget_usd"])) < 0.011


@pytest.mark.parametrize("cid", sorted(GOLD))
def test_sample_metrics_match_gold(cid):
    row, _ = run(cid)
    mine = {(m["ad_variant_id"], m["scope"]["scope_id"]): m for m in json.loads(row["decision_metrics_json"])}
    for g in json.loads(GOLD[cid]["decision_metrics_json"]):
        m = mine[(g["ad_variant_id"], g["scope"]["scope_id"])]
        for side in ("primary", "secondary"):
            assert m[side]["status"] == g[side]["status"], (side, m, g)
            if g[side]["value"] is None:
                assert m[side]["value"] is None
            else:
                assert abs(float(m[side]["value"]) - float(g[side]["value"])) < 0.011
        assert m["secondary"]["meets_limit"] == g["secondary"]["meets_limit"]


# ------------------------------------------------------------- hard rules cannot be bypassed

def test_include_cell_cannot_fund_ineligible_scope():
    # case_02: ad_02/scope_35 has strong numbers but scope_35 is not eligible.
    req = REQ["case_02"]
    cells = build_cells(DS, req)
    edit = IncludeCell(ad_id="ad_02", scope_id="scope_35", reason="test", evidence_id="case_02")
    allocs, _, decisions, _ = solve(cells, float(req["budget_usd"]), req["objective"], [edit])
    assert ("ad_02", "scope_35") not in {(a["ad_variant_id"], a["scope"]["scope_id"]) for a in allocs}


def test_include_cell_cannot_fund_failed_or_pending_guardrail():
    # case_01: ad_13/scope_110 fails the uninstall limit; ad_12/scope_29 is pending.
    req = REQ["case_01"]
    cells = build_cells(DS, req)
    edits = [IncludeCell(ad_id="ad_13", scope_id="scope_110", evidence_id="case_01"),
             IncludeCell(ad_id="ad_12", scope_id="scope_29", evidence_id="case_01")]
    allocs, _, _, _ = solve(cells, float(req["budget_usd"]), req["objective"], edits)
    funded = {(a["ad_variant_id"], a["scope"]["scope_id"]) for a in allocs}
    assert ("ad_13", "scope_110") not in funded and ("ad_12", "scope_29") not in funded


def test_tighten_cap_only_lowers():
    req = REQ["case_01"]
    cells = build_cells(DS, req)
    allocs, _, _, _ = solve(cells, 180, req["objective"], [TightenCap(scope_id="scope_29", usd=500, evidence_id="case_01")])
    assert dict(((a["scope"]["scope_id"]), a["allocation_usd"]) for a in allocs)["scope_29"] == 110


def test_ungrounded_edit_is_rejected():
    ctx = build_context(DS, REQ["case_43"])
    ok, rejected = parse_edits([{"op": "min_outcomes", "n": 50, "quote": "require fifty outcomes"}], ctx)
    assert not ok and rejected


# ------------------------------------------------------------- tricky scored cases

def test_case_43_min_outcomes_rule():
    # "Require at least 9 confirmed outcomes": both ads clear it; ad_41 is cheaper ($4.15) and its cap is $160.
    row, _ = run("case_43")
    assert norm(json.loads(row["allocations_json"])) == [("ad_41", "scope_333", 160.0)]


def test_case_54_single_indivisible_block_projection():
    # ad_41 block: floor(150 / 1453.08 * 108) = 11; ad_42 block: floor(71 / 1453.08 * 156) = 7. One block only.
    row, _ = run("case_54")
    assert norm(json.loads(row["allocations_json"])) == [("ad_41", "scope_336", 150.0)]
    assert float(row["unallocated_budget_usd"]) == 10


def test_case_36_question_stated_unit_values():
    # $22 x 280 = $6,160 vs $25 x 224 = $5,600 on equal spend -> ad_09 leads; net value must be reported.
    row, _ = run("case_36")
    assert norm(json.loads(row["allocations_json"])) == [("ad_09", "scope_1379", 125.0)]
    m = {x["ad_variant_id"]: x for x in json.loads(row["decision_metrics_json"])}
    assert m["ad_09"]["primary"]["value"] == round(280 * 22 - 1340.64, 2)


def test_case_55_conditional_test_condition_met():
    # ad_46 settled at 0 qualifying downloads -> the follow-up creative test is required.
    cond = conditional_zero_test(build_cells(DS, REQ["case_55"]), REQ["case_55"]["question"])
    assert cond["condition_met"] is True
    row, _ = run("case_55")
    assert any(c["status"] == "proposed" and "ad_46" in " ".join(c["arms"]) for c in json.loads(row["comparisons_json"]))


def test_case_83_conditional_test_not_met_when_pending():
    # ad_75's count is still pending at the cutoff, so "settled count of zero" is not established -> no test.
    cond = conditional_zero_test(build_cells(DS, REQ["case_83"]), REQ["case_83"]["question"])
    assert cond["condition_met"] is False
    row, _ = run("case_83")
    assert not any(c["status"] == "proposed" for c in json.loads(row["comparisons_json"]))


def test_case_596_contaminated_ab_arm_is_flagged_and_not_trusted():
    # Treatment arm pools an ineligible open-prospecting delivery; households overlap and joined via opt-in.
    ctx = build_context(DS, REQ["case_596"])
    flags = " ".join(ctx.comparisons[0].validity_flags)
    assert "non-eligible" in flags and "overlap" in flags and "not randomized" in flags
    row, _ = run("case_596")
    assert norm(json.loads(row["allocations_json"])) == [("ad_41", "scope_162", 160.0)]


@pytest.mark.parametrize("cid,expected", [
    ("case_58", [("ad_131", "scope_241", 120.0)]),
    ("case_65", [("ad_58", "scope_347", 135.0)]),
    ("case_82", [("ad_135", "scope_1381", 72.0), ("ad_136", "scope_1382", 53.0)]),
])
def test_post_cutoff_reports_do_not_leak(cid, expected):
    # With reports published after as_of these plans would change; the cutoff must hold.
    row, _ = run(cid)
    assert norm(json.loads(row["allocations_json"])) == sorted(expected)
    refs = {r["source_id"] for r in json.loads(row["evidence_refs_json"])}
    ctx = build_context(DS, REQ[cid])
    assert not refs & set(ctx.hidden_after_cutoff)
