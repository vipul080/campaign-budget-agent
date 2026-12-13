"""The evaluator must fail deliberately flawed rows, not just well-formed ones."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))

import evaluate  # noqa: E402
from campaign import rules  # noqa: E402
from campaign.context import build_context  # noqa: E402
from campaign.data import Dataset, read_requests  # noqa: E402
from campaign.pipeline import run_case  # noqa: E402

DS = Dataset.load(ROOT / "dataset")
REQ = {r["case_id"]: r for r in read_requests(ROOT / "dataset" / "marketing_requests.csv")}
RULES = lambda ctx, default, **kw: rules.decide(ctx, default, DS)  # noqa: E731


def failed(cid, row):
    return {n for n, ok, _ in evaluate.semantic_checks(REQ[cid], row, build_context(DS, REQ[cid])) if not ok}


def test_good_row_has_no_semantic_failures():
    row, _ = run_case(DS, REQ["case_249"], RULES)
    assert failed("case_249", row) == set()


def test_slot_violation_fails():
    row, _ = run_case(DS, REQ["case_249"], RULES)
    a = json.loads(row["allocations_json"])
    a[0]["ad_variant_id"] = "ad_193"
    assert "signed_handoff_slot_length" in failed("case_249", {**row, "allocations_json": json.dumps(a)})


def test_wrong_copy_language_fails():
    row, _ = run_case(DS, REQ["case_455"], RULES)
    a = json.loads(row["allocations_json"])
    a[0]["ad_variant_id"] = "ad_216"
    assert "signed_handoff_language" in failed("case_455", {**row, "allocations_json": json.dumps(a)})


def test_generic_proposal_and_unknown_creative_fail():
    row, _ = run_case(DS, REQ["case_121"], RULES)
    comps = json.loads(row["comparisons_json"])
    for c in comps:
        if c.get("status") == "proposed":
            c["varied"] = ["one creative change"]
    crs = [{"ad_variant_id": "ad_9999", "element": "copy", "proposed_change": "x"}]
    bad = failed("case_121", {**row, "comparisons_json": json.dumps(comps), "creative_recommendations_json": json.dumps(crs)})
    assert {"proposal_names_concrete_change", "creative_ads_known"} <= bad


def test_twin_conflict_is_flagged():
    rows = {c: run_case(DS, REQ[c], RULES)[0] for c in ("case_249", "case_394")}
    a = json.loads(rows["case_249"]["allocations_json"])
    a[0]["ad_variant_id"] = "ad_193"
    rows["case_249"] = {**rows["case_249"], "allocations_json": json.dumps(a)}
    ctxs = {c: build_context(DS, REQ[c]) for c in rows}
    assert set(evaluate.twin_conflicts(rows, ctxs)) == {"case_249", "case_394"}


def test_bundled_change_credited_to_one_edit_fails():
    row, _ = run_case(DS, REQ["case_80"], RULES)   # treatment added an opening line AND swapped the CTA
    assert "bundled_change_not_credited_to_one_edit" not in failed("case_80", row)
    comps = json.loads(row["comparisons_json"])
    comps[0]["finding"] = "Randomized arms with one stated change, so the difference can be credited to that element."
    assert "bundled_change_not_credited_to_one_edit" in failed("case_80", {**row, "comparisons_json": json.dumps(comps)})


def test_falsified_metric_fails_but_question_unit_values_do_not():
    row, _ = run_case(DS, REQ["case_36"], RULES)          # net value from a question-stated value per unit
    assert "metrics_match_evidence" not in failed("case_36", row)
    m = json.loads(row["decision_metrics_json"])
    m[0]["primary"]["value"] = 1.0
    assert "metrics_match_evidence" in failed("case_36", {**row, "decision_metrics_json": json.dumps(m)})


def test_rationale_naming_an_unfunded_ad_fails():
    row, _ = run_case(DS, REQ["case_49"], RULES)
    assert "rationale_names_funded_ads" not in failed("case_49", row)
    bad = {**row, "rationale": row["rationale"].replace("Fund ad_72", "Fund ad_71")}
    assert "rationale_names_funded_ads" in failed("case_49", bad)


def test_conditional_no_test_is_accepted_and_a_forced_test_fails():
    row, _ = run_case(DS, REQ["case_210"], RULES)         # ad_135 cohort still pending: no test is correct
    assert "conditional_test_respected" not in failed("case_210", row)
    comps = json.loads(row["comparisons_json"]) + [{"status": "proposed", "arms": ["A: ad_135", "B: ad_135 new CTA"]}]
    assert "conditional_test_respected" in failed("case_210", {**row, "comparisons_json": json.dumps(comps)})
