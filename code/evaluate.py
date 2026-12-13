"""Evaluator: reviews every case from evidence retrieval to the final decision.

Layers
  1. Hard checks (all cases): the proof checker re-run on the written CSV, plus
     trace checks (evidence retrieved at the cutoff, edits grounded, contract shape).
  2. Golden diff (sample cases with worked plans): allocations, unallocated budget,
     metric values/statuses, cited comparisons.
  3. Question-coverage checks (all cases): does the row address what the question
     asked (a requested test, a timestamp, a completed comparison, a block rule)?
  4. Semantic checks (all cases): creative recommendations name ads the case can see; a proposed
     comparison names one concrete change with two distinct arms, held-fixed items and a decision rule on
     both metrics; funded creatives satisfy checkable signed placement handoffs (body-copy language,
     maximum slot length); twin cases that fund the same creative under different signed handoffs.
Verdict per case: PASS / WARN / FAIL with reasons and the trace steps involved.

Usage:
    python code/evaluate.py --output output.csv --traces code/traces --requests dataset/marketing_requests.csv
    python code/evaluate.py --output code/runs/sample_output.csv --traces code/runs/sample_traces \
        --requests dataset/sample_marketing_requests.csv --gold dataset/sample_output.csv
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from campaign.checker import check_row, failures  # noqa: E402
from campaign.context import build_context  # noqa: E402
from campaign.data import Dataset, read_requests  # noqa: E402
from campaign.render import HEADER  # noqa: E402


def qtype(q: str) -> str:
    ql = q.lower()
    for name, pat in [("block/projection", r"no partial|one complete block|indivisible|round.*down|multiply"),
                      ("conditional", r"only if|unless"),
                      ("test-cost/timing", r"per arm|each arm|fee|setup|result date|readout"),
                      ("a/b-claim", r"a/b|credit|claim|comparison"),
                      ("creative/media", r"video|image|photo|timestamp|opening|caption|copy"),
                      ("breakdown", r"breakdown|which (dimension|segment)"),
                      ("peer", r"peer|benchmark"),
                      ("min-evidence", r"at least \d+")]:
        if re.search(pat, ql):
            return name
    return "allocation"


def coverage_checks(req: dict, row: dict, ctx) -> list[tuple[str, bool, str]]:
    q = req["question"].lower()
    comps = json.loads(row["comparisons_json"])
    creatives = json.loads(row["creative_recommendations_json"])
    out = []
    if re.search(r"\b(propose|recommend|design|suggest)\b[^.]*\btest\b|\bwhat to test\b|next test", q):
        out.append(("asked_for_test_has_proposal", any(c.get("status") == "proposed" for c in comps), "question asks for a test"))
    if "timestamp" in q:
        out.append(("asked_for_timestamp_has_reference", any(c.get("reference") for c in creatives), "question asks for a timestamp"))
    if ctx.comparisons and re.search(r"comparison|a/b|test result|completed", q):
        out.append(("completed_comparison_analyzed", any(c.get("status") == "analyzed" for c in comps), "a visible completed comparison exists"))
    if re.search(r"per arm|each arm|fee|setup", q):
        out.append(("test_cost_estimated", any("estimated_cost_usd" in c for c in comps), "question gives test prices"))
    if re.search(r"no partial|one complete block|book at most one", q):
        allocs = json.loads(row["allocations_json"])
        out.append(("single_block_respected", len(allocs) <= 1, f"{len(allocs)} allocations"))
    return out


GENERIC_CHANGES = {"one creative change", "a creative change", "creative change", "the change", "one change"}


def semantic_checks(req: dict, row: dict, ctx) -> list[tuple[str, bool, str]]:
    from campaign import rules
    from campaign.engine import conditional_zero_test
    from campaign.render import metric_entry
    out = []
    # every reported metric equals the value recomputed from the visible evidence
    import copy
    from campaign.engine import apply_unit_values
    cl = copy.deepcopy(ctx.cells)
    # a question-stated value per qualifying unit sets net value (same reading as the problem statement's example)
    units = {a: float(v) for v, a in re.findall(r"\$(\d+(?:\.\d+)?) (?:per qualifying unit |per unit )?for (ad_\d+)",
                                                  req["question"])}
    apply_unit_values(cl, units, req["objective"])
    cells = {(c.ad_id, c.scope_id): c for c in cl}
    wrong = []
    for m in json.loads(row["decision_metrics_json"]):
        c = cells.get((m.get("ad_variant_id"), (m.get("scope") or {}).get("scope_id")))
        if c is None:
            wrong.append(f"{m.get('ad_variant_id')}/{(m.get('scope') or {}).get('scope_id')} not a case cell")
            continue
        e = metric_entry(c, req)
        for k in ("spend_usd", "qualifying_outcomes"):
            if m.get(k) != e[k]:
                wrong.append(f"{c.ad_id}/{c.scope_id} {k} {m.get(k)} vs {e[k]}")
        for k in ("primary", "secondary"):
            for f in ("value", "status") + (("meets_limit",) if k == "secondary" else ()):
                if (m.get(k) or {}).get(f) != e[k][f]:
                    wrong.append(f"{c.ad_id}/{c.scope_id} {k}.{f} {(m.get(k) or {}).get(f)} vs {e[k][f]}")
    out.append(("metrics_match_evidence", not wrong, "; ".join(wrong[:3])))
    # the rationale's funding sentence names exactly the funded ads
    funded_ads = {a["ad_variant_id"] for a in json.loads(row["allocations_json"])}
    head = row["rationale"].split(". Each funded cell")[0]
    named = set(re.findall(r"(?:Fund |; )(ad_\d+) in scope_\d+ gets \$", head))
    if named or funded_ads:
        out.append(("rationale_names_funded_ads", named == funded_ads,
                    f"rationale funds {sorted(named)}, allocations fund {sorted(funded_ads)}"))
    # an account note that allows a follow-up test only on a settled zero count is respected
    cond = conditional_zero_test(ctx.cells, req["question"])
    if cond and not cond["condition_met"]:
        bad = [c for c in json.loads(row["comparisons_json"]) if c.get("status") == "proposed"
               and cond["ad_id"] in " ".join(c.get("arms") or [])]
        out.append(("conditional_test_respected", not bad,
                    f"test proposed for {cond['ad_id']} although {cond['reason']}"))
    creatives = json.loads(row["creative_recommendations_json"])
    unknown = [c.get("ad_variant_id") for c in creatives if c.get("ad_variant_id") and c["ad_variant_id"] not in ctx.ads]
    out.append(("creative_ads_known", not unknown, f"unknown ads {unknown}" if unknown else ""))
    for c in json.loads(row["comparisons_json"]):
        if c.get("status") != "proposed":
            continue
        varied = [str(v).strip() for v in c.get("varied") or []]
        arms = [str(a) for a in c.get("arms") or []]
        generic = not varied or any(v.lower().rstrip(".") in GENERIC_CHANGES or len(v.split()) < 3 for v in varied)
        out.append(("proposal_names_concrete_change", not generic, f"varied={varied}"))
        out.append(("proposal_two_distinct_arms", len(arms) == 2 and arms[0] != arms[1], f"arms={arms}"))
        out.append(("proposal_holds_items_fixed", bool(c.get("held_fixed")), ""))
        rule = (c.get("decision_rule") or "").lower()
        lim = f"{float(req['secondary_limit_pct']):g}%"
        out.append(("proposal_rule_uses_both_metrics", lim in rule.replace(".0%", "%"),
                    f"decision rule should state the {lim} secondary limit"))
    analyzed = {c.get("comparison_id"): c for c in json.loads(row["comparisons_json"]) if c.get("status") == "analyzed"}
    for comp in ctx.comparisons:
        stated = {s.strip() for a in comp.arms for s in re.split(r"(?<=\.)\s+", a.changed_element)
                  if re.search(r"\b(changed from|Added|Removed|Replaced|Swapped)\b", s) and "This is the" not in s}
        c = analyzed.get(comp.comparison_id)
        if c and len(stated) >= 2:
            out.append(("bundled_change_not_credited_to_one_edit",
                        "credited to that element" not in (c.get("finding") or ""),
                        f"{comp.comparison_id} changed {len(stated)} things but the finding credits one element"))
    funded = {(a["ad_variant_id"], a["scope"]["scope_id"]) for a in json.loads(row["allocations_json"])}
    for sid, (lid, text) in rules.signed_handoffs(ctx).items():
        m = re.search(r"\b(english|telugu|hindi|tamil|kannada|bengali) body copy\b", text, re.I)
        if m:
            for ad, s in funded:
                lang = rules._copy_language(ctx.ads.get(ad, {}).get("ad_copy"))
                if s == sid and lang and lang != m.group(1).lower():
                    out.append(("signed_handoff_language", False, f"{ad} copy is {lang}; {lid} requires {m.group(1)}"))
        m = re.search(r"\bmaximum (\d+(?:\.\d+)?)-second video slot\b", text, re.I)
        if m:
            for cell in ctx.cells:
                if (cell.ad_id, cell.scope_id) in funded and cell.scope_id == sid:
                    w = rules.served_window_ms(ctx, cell)
                    if w and w[1] - w[0] > float(m.group(1)) * 1000:
                        out.append(("signed_handoff_slot_length", False,
                                    f"{cell.ad_id} served {(w[1] - w[0]) / 1000:.1f} s; {lid} caps the slot at {m.group(1)} s"))
    return out


def twin_conflicts(rows: dict, ctxs: dict) -> dict:
    """Cases that share their eligible creatives but carry different signed handoffs, yet fund the same ad."""
    from campaign import rules
    groups = collections.defaultdict(list)
    for cid, ctx in ctxs.items():
        row = rows.get(cid)
        if row is None:
            continue
        try:
            funded = {a["ad_variant_id"] for a in json.loads(row["allocations_json"])}
        except (ValueError, TypeError, KeyError):
            continue
        for sid, (lid, text) in rules.signed_handoffs(ctx).items():
            ads = frozenset(c.ad_id for c in ctx.cells if c.eligible and c.scope_id == sid)
            if len(ads) >= 2:
                groups[ads].append((cid, text, frozenset(funded & ads)))
    out = collections.defaultdict(list)
    for ads, items in groups.items():
        for i, (c1, t1, f1) in enumerate(items):
            for c2, t2, f2 in items[i + 1:]:
                if t1 != t2 and f1 and f1 == f2:
                    msg = f"{c1} and {c2} fund {sorted(f1)} under different signed handoffs"
                    out[c1].append(("twin_signed_handoffs_differ", False, msg))
                    out[c2].append(("twin_signed_handoffs_differ", False, msg))
    return out


def trace_checks(trace: dict | None, req: dict) -> list[tuple[str, bool, str]]:
    if trace is None:
        return [("trace_present", False, "no trace file")]
    out = [("trace_present", True, "")]
    kinds = [s["name"] for s in trace["steps"]]
    out.append(("retrieved_context", "build_context" in kinds and "fact_sheet" in kinds, ""))
    rej = [s for s in trace["steps"] if s["name"] == "edit_validation"]
    final_rej = rej[-1]["rejected"] if rej else []
    last_agent = max((s["step"] for s in trace["steps"] if s["kind"] == "agent"), default=0)
    if rej and rej[-1]["step"] > last_agent:
        out.append(("agent_edits_grounded", not final_rej, json.dumps(final_rej)[:300]))
    return out


def golden_checks(row: dict, gold: dict) -> list[tuple[str, bool, str]]:
    out = []
    norm = lambda a: sorted((x["ad_variant_id"], x["scope"]["scope_id"], float(x["allocation_usd"])) for x in a)
    mine, theirs = norm(json.loads(row["allocations_json"])), norm(json.loads(gold["allocations_json"]))
    out.append(("gold_allocations", mine == theirs, f"mine {mine} gold {theirs}"))
    out.append(("gold_unallocated", abs(float(row["unallocated_budget_usd"]) - float(gold["unallocated_budget_usd"])) < 0.011,
                f"mine {row['unallocated_budget_usd']} gold {gold['unallocated_budget_usd']}"))
    gm = {(m["ad_variant_id"], m["scope"]["scope_id"]): m for m in json.loads(gold["decision_metrics_json"])}
    mm = {(m["ad_variant_id"], m["scope"]["scope_id"]): m for m in json.loads(row["decision_metrics_json"])}
    miss = [k for k in gm if k not in mm]
    out.append(("gold_metric_cells_reported", not miss, f"missing {miss}"))
    bad = []
    for k, g in gm.items():
        m = mm.get(k)
        if not m:
            continue
        for side in ("primary", "secondary"):
            gv, mv = (g.get(side) or {}).get("value"), (m.get(side) or {}).get("value")
            if (gv is None) != (mv is None) or (gv is not None and abs(float(gv) - float(mv)) > 0.011) \
                    or (g.get(side) or {}).get("status") != (m.get(side) or {}).get("status"):
                bad.append(f"{k} {side}")
    out.append(("gold_metric_values", not bad, ", ".join(bad)))
    gc = {c.get("comparison_id") for c in json.loads(gold["comparisons_json"]) if c.get("status") == "analyzed"}
    mc = {c.get("comparison_id") for c in json.loads(row["comparisons_json"]) if c.get("status") == "analyzed"}
    out.append(("gold_comparisons_cited", gc <= mc, f"missing {gc - mc}"))
    gp = any(c.get("status") == "proposed" for c in json.loads(gold["comparisons_json"]))
    mp = any(c.get("status") == "proposed" for c in json.loads(row["comparisons_json"]))
    out.append(("gold_proposal_presence", gp == mp, f"gold proposes={gp} mine={mp}"))
    return out


SOFT = {"twin_signed_handoffs_differ", "asked_for_test_has_proposal", "asked_for_timestamp_has_reference", "test_cost_estimated",
        "completed_comparison_analyzed", "gold_proposal_presence", "gold_comparisons_cited", "gold_metric_cells_reported"}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", default=str(ROOT / "output.csv"))
    ap.add_argument("--traces", default=str(Path(__file__).resolve().parent / "traces"))
    ap.add_argument("--requests", default=str(ROOT / "dataset" / "marketing_requests.csv"))
    ap.add_argument("--dataset", default=str(ROOT / "dataset"))
    ap.add_argument("--gold", default=None)
    ap.add_argument("--report", default=str(Path(__file__).resolve().parent / "evaluation" / "evaluation.md"))
    args = ap.parse_args(argv)

    ds = Dataset.load(Path(args.dataset))
    reqs = read_requests(Path(args.requests))
    with open(args.output, encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        header = reader.fieldnames
        rows = {r["case_id"]: r for r in reader}
    gold = {r["case_id"]: r for r in read_requests(Path(args.gold))} if args.gold else {}
    raw = Path(args.output).read_bytes()

    file_checks = [("header_exact", header == HEADER, str(header)),
                   ("row_count", len(rows) == len(reqs), f"{len(rows)} rows vs {len(reqs)} requests"),
                   ("case_ids_match", set(rows) == {r["case_id"] for r in reqs}, ""),
                   ("lf_line_endings", b"\r\n" not in raw, ""),
                   ("utf8", True, "")]
    try:
        raw.decode("utf-8")
    except UnicodeDecodeError as e:
        file_checks[-1] = ("utf8", False, str(e))

    results = []
    ctxs = {req["case_id"]: build_context(ds, req) for req in reqs}
    twins = twin_conflicts(rows, ctxs)
    for req in reqs:
        cid = req["case_id"]
        row = rows.get(cid)
        if row is None:
            results.append((cid, "FAIL", qtype(req["question"]), [("row_present", False, "")], []))
            continue
        ctx = ctxs[cid]
        tp = Path(args.traces) / f"{cid}.json"
        trace = json.loads(tp.read_text(encoding="utf-8")) if tp.exists() else None
        try:
            checks = (check_row(ctx, row) + trace_checks(trace, req) + coverage_checks(req, row, ctx)
                      + semantic_checks(req, row, ctx) + twins.get(cid, []))
        except (ValueError, TypeError, KeyError, AttributeError) as e:  # malformed JSON or fields: a FAIL, not a crash
            results.append((cid, "FAIL", qtype(req["question"]), [("row_parses", False, f"{type(e).__name__}: {e}")], []))
            continue
        if cid in gold:
            checks += golden_checks(row, gold[cid])
        fails = failures(checks)
        hard = [f for f in fails if f[0] not in SOFT]
        verdict = "FAIL" if hard else "WARN" if fails else "PASS"
        steps = []
        if trace:
            steps = [f"{s['step']}:{s['name']}" for s in trace["steps"] if s["kind"] in ("engine", "agent", "checker")]
        results.append((cid, verdict, qtype(req["question"]), fails, steps))

    cnt = collections.Counter(r[1] for r in results)
    by_type = collections.defaultdict(collections.Counter)
    fail_names = collections.Counter()
    for cid, v, t, fails, _ in results:
        by_type[t][v] += 1
        for f in fails:
            fail_names[f[0]] += 1
    lines = ["# Evaluation report", "",
             f"Output: `{Path(args.output).name}` · requests: `{Path(args.requests).name}` · cases: {len(results)}", "",
             "## File-level checks", ""]
    lines += [f"- {'PASS' if ok else 'FAIL'} `{n}` {d}" for n, ok, d in file_checks]
    lines += ["", "## Summary", "", f"PASS {cnt['PASS']} · WARN {cnt['WARN']} · FAIL {cnt['FAIL']}", "",
              "| Question type | PASS | WARN | FAIL |", "|---|---|---|---|"]
    lines += [f"| {t} | {c['PASS']} | {c['WARN']} | {c['FAIL']} |" for t, c in sorted(by_type.items())]
    lines += ["", "Most frequent failed checks:", ""]
    lines += [f"- `{n}`: {k}" for n, k in fail_names.most_common(15)]
    lines += ["", "## Verdict per case", "", "| case_id | verdict | type | reasons | relevant steps |", "|---|---|---|---|---|"]
    for cid, v, t, fails, steps in results:
        reason = "; ".join(f"{n}: {d}"[:160] for n, _, d in fails) or "All hard, trace and coverage checks passed."
        lines.append(f"| {cid} | {v} | {t} | {reason.replace('|', '/')} | {', '.join(steps)[:200]} |")
    Path(args.report).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"PASS {cnt['PASS']} WARN {cnt['WARN']} FAIL {cnt['FAIL']}  -> {args.report}")
    for n, k in fail_names.most_common(10):
        print(f"  {n}: {k}")
    print("file checks:", [(n, ok) for n, ok, _ in file_checks])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
