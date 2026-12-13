"""Regression tests for the deterministic question rules (rules agent) on hand-labelled cases."""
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

DS = Dataset.load(ROOT / "dataset")
REQ = {r["case_id"]: r for f in ("marketing_requests.csv", "sample_marketing_requests.csv")
       for r in read_requests(ROOT / "dataset" / f)}
GOLD = {r["case_id"]: r for r in read_requests(ROOT / "dataset" / "sample_output.csv")}
LABELS = json.loads((ROOT / "code" / "tools" / "benchmark_cases.json").read_text(encoding="utf-8"))["cases"]
AGENT = lambda ctx, default, **kw: rules.decide(ctx, default, DS)  # noqa: E731

# case_157 and case_599 are deliberately ambiguous for the rules (left to the model); everything else is rule-decided.
RULE_DECIDED = sorted(set(LABELS) - {"case_157", "case_599"})


def norm(allocs):
    return sorted((a["ad_variant_id"], a["scope"]["scope_id"], float(a["allocation_usd"])) for a in allocs)


@pytest.mark.parametrize("cid", RULE_DECIDED)
def test_rules_match_hand_labels(cid):
    row, _ = run_case(DS, REQ[cid], AGENT)
    assert norm(json.loads(row["allocations_json"])) == sorted((a, s, float(u)) for a, s, u in LABELS[cid]["expect"]), LABELS[cid]["why"]


@pytest.mark.parametrize("cid", sorted(GOLD))
def test_rules_keep_sample_allocations(cid):
    row, _ = run_case(DS, REQ[cid], AGENT)
    assert norm(json.loads(row["allocations_json"])) == norm(json.loads(GOLD[cid]["allocations_json"]))


@pytest.mark.parametrize("cid", ["case_157", "case_599"])
def test_ambiguous_placement_goes_to_model(cid):
    assert rules.classify(build_context(DS, REQ[cid]))["needs_llm"] is True


def test_shared_cap_uses_latest_effective_value_by_cutoff():
    row, trace = run_case(DS, REQ["case_82"], AGENT)
    edits = [s for s in trace["steps"] if s["name"] == "final_plan"][-1]["edits"]
    assert any(e["op"] == "shared_cap" and e["usd"] == 110 for e in edits)
    assert sum(a["allocation_usd"] for a in json.loads(row["allocations_json"])) <= 110


def test_options_solver_respects_per_market_cap():
    _, trace = run_case(DS, REQ["case_442"], AGENT)
    log = " ".join([s for s in trace["steps"] if s["name"] == "final_plan"][-1]["log"])
    assert "over 12.0%" in log and "chosen" in log


def test_signed_quote_priced_test_in_proposed_comparison():
    # Signed quote in a visible ad limit: $22 per arm x 2 + $6 setup = $50; slot Jan 28 (day zero),
    # 15 recipients per arm at 18/day = 1 delivery day + 2 review days -> Jan 31, within the Jan 31 result date.
    for cid, limit, alloc, balance, fits in (
            ("case_88", "ad-limit_13", [("ad_01", "scope_289", 81.0), ("ad_05", "scope_290", 68.0)], 17, False),
            ("case_50", "ad-limit_10", [("ad_01", "scope_287", 47.0), ("ad_05", "scope_288", 68.0)], 51, True)):
        row, _ = run_case(DS, REQ[cid], AGENT)
        assert norm(json.loads(row["allocations_json"])) == alloc
        assert float(row["unallocated_budget_usd"]) == balance
        prop = [c for c in json.loads(row["comparisons_json"]) if c["status"] == "proposed"]
        assert len(prop) == 1 and prop[0]["comparison_id"] is None
        assert prop[0]["estimated_cost_usd"] == 50 and prop[0]["available_for_test_usd"] == balance
        assert prop[0]["fits_budget"] is fits and prop[0]["fits_deadline"] is True and prop[0]["result_date"] == "2026-01-31"
        assert f"signed quote in {limit} prices it at $50" in row["rationale"]
