"""Benchmark a local (Ollama) model on hand-labelled hard cases.

For each case it compares three plans against the label:
  rules   - deterministic rules only (current fallback)
  model   - the model's edits alone (rules switched off) -> tests question interpretation
  hybrid  - what the production hybrid agent would output
and records invalid edits (rejected by the grounding check), hallucinated constraints (accepted
edits that move the plan away from the label or cite a rule the question does not contain),
latency per case, and memory reported by `ollama ps` (plus nvidia-smi when present).

Run with GEMINI_DISABLE=1 to benchmark the local model alone (no Gemini fallback).
`--no-media` skips media descriptions (text model only). `--samples` adds the 37 worked samples (gold
allocations from dataset/sample_output.csv; the rules already match all of them), which measures regressions.

Usage (repo root):
  GEMINI_DISABLE=1 LLM_PROVIDER=ollama LLM_MODEL=qwen3:8b LLM_VISION_MODEL=qwen3-vl:4b python code/tools/benchmark_local.py
Writes code/runs/benchmark_<model>.json and prints a summary table.
"""
from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))

from campaign import rules  # noqa: E402
from campaign.agent_hybrid import HybridAgent, LocalEdits, compact_case  # noqa: E402
from campaign.context import build_context  # noqa: E402
from campaign.data import Dataset, read_requests  # noqa: E402
from campaign.engine import apply_unit_values, conditional_zero_test  # noqa: E402
from campaign.llm import Part  # noqa: E402
from campaign.pipeline import parse_edits, plan_summary  # noqa: E402
from campaign.solver import SetUnitValue, solve  # noqa: E402


def norm(allocs):
    return sorted((a["ad_variant_id"], a["scope"]["scope_id"], float(a["allocation_usd"])) for a in allocs)


def mem_snapshot() -> dict:
    snap = {}
    if shutil.which("ollama"):
        snap["ollama_ps"] = subprocess.run(["ollama", "ps"], capture_output=True, text=True).stdout.strip()
    if shutil.which("nvidia-smi"):
        snap["vram_used_mib"] = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                                               capture_output=True, text=True).stdout.strip()
    try:
        import psutil  # optional
        snap["ram_used_gb"] = round(psutil.virtual_memory().used / 2**30, 2)
    except ImportError:
        pass
    return snap


def plan_with(ctx, req, edits_raw):
    edits, rejected = parse_edits(edits_raw, ctx)
    apply_unit_values(ctx.cells, {e.ad_id: e.usd for e in edits if isinstance(e, SetUnitValue)}, req["objective"])
    allocs, un, dec, _ = solve(ctx.cells, float(req["budget_usd"]), req["objective"], edits)
    return norm(allocs), edits, rejected


def main():
    labels = json.loads((ROOT / "code" / "tools" / "benchmark_cases.json").read_text(encoding="utf-8"))["cases"]
    reqs_extra = {}
    if "--samples" in sys.argv:
        for g in read_requests(ROOT / "dataset" / "sample_output.csv"):
            al = json.loads(g["allocations_json"])
            labels[g["case_id"]] = {"expect": [(a["ad_variant_id"], a["scope"]["scope_id"], a["allocation_usd"]) for a in al],
                                    "source": "sample gold"}
        reqs_extra = {r["case_id"]: r for r in read_requests(ROOT / "dataset" / "sample_marketing_requests.csv")}
    only = [a for a in sys.argv[1:] if a.startswith("case_")]
    no_media = "--no-media" in sys.argv
    ds = Dataset.load(ROOT / "dataset")
    reqs = {r["case_id"]: r for r in read_requests(ROOT / "dataset" / "marketing_requests.csv")}
    reqs.update(reqs_extra)
    agent = HybridAgent(ds)
    results = []
    for cid, lab in labels.items():
        if only and cid not in only:
            continue
        req = reqs[cid]
        expect = sorted((a, s, float(u)) for a, s, u in lab["expect"])
        ctx = build_context(ds, req)
        a0, un0, d0, _ = solve(ctx.cells, float(req["budget_usd"]), req["objective"], [])
        default = plan_summary(a0, un0, d0)
        cond = conditional_zero_test(ctx.cells, req["question"])
        if cond:
            default["conditional_test"] = cond
        rule_out = rules.decide(ctx, default, ds)
        rules_plan, _, _ = plan_with(build_context(ds, req), req, rule_out["edits"])
        # model alone: no rule edits shown, so it must read the question itself
        media = {}
        t0 = time.time()
        for a in sorted({c.ad_id for c in ctx.cells}):
            mp = ctx.ads.get(a, {}).get("media_path")
            if mp and not no_media:
                try:
                    media[a] = agent.describe(mp, cid)
                except Exception as e:  # noqa: BLE001
                    media[a] = {"error": f"{type(e).__name__}: {str(e)[:120]}"}
        t_media = time.time() - t0
        agent.vision.unload()
        prompt = compact_case(ctx, {"edits": []}, media)
        t1 = time.time()
        err = None
        try:
            res, usage = agent.text.generate(system=agent.system, parts=[Part(text=prompt)], schema=LocalEdits,
                                             tag="benchmark", case_id=cid, max_output_tokens=1024)
            model_edits = [{k: v for k, v in e.model_dump().items() if v is not None} for e in res.edits]
        except Exception as e:  # noqa: BLE001
            res, usage, model_edits, err = None, {}, [], f"{type(e).__name__}: {str(e)[:200]}"
        t_model = time.time() - t1
        mem = mem_snapshot()
        model_plan, accepted, rejected = plan_with(build_context(ds, req), req, model_edits)
        hybrid_edits = rule_out["edits"] + [e for e in model_edits
                                            if (e["op"], e.get("ad_id")) not in {(r["op"], r.get("ad_id")) for r in rule_out["edits"]}]
        hybrid_plan, _, _ = plan_with(build_context(ds, req), req, hybrid_edits if rules.classify(ctx)["needs_llm"] else rule_out["edits"])
        # "trust Qwen everywhere": rules + model edits on every case, flagged or not -> measures regressions
        merged_plan, _, _ = plan_with(build_context(ds, req), req, hybrid_edits)
        halluc = [e.model_dump() for e in accepted] if model_plan != expect and accepted else []
        results.append({
            "case_id": cid, "expect": expect, "rules_ok": rules_plan == expect, "model_ok": err is None and model_plan == expect,
            "hybrid_ok": hybrid_plan == expect, "disagrees": merged_plan != rules_plan,
            "merged_ok": merged_plan == expect, "flagged_disagrees": hybrid_plan != rules_plan,
            "media_errors": [d["error"] for d in media.values() if d.get("error")], "needs_llm": rules.classify(ctx)["needs_llm"],
            "model_edits": model_edits, "rejected": rejected, "hallucinated": halluc, "error": err,
            "question_reading": res.question_reading if res else None,
            "seconds_model": round(t_model, 2), "seconds_media": round(t_media, 2), "usage": usage, "memory": mem})
        r = results[-1]
        print(f"{cid:9s} rules={'OK ' if r['rules_ok'] else 'BAD'} model={'OK ' if r['model_ok'] else 'BAD'} "
              f"hybrid={'OK ' if r['hybrid_ok'] else 'BAD'} merged={'OK ' if r['merged_ok'] else 'BAD'} edits={len(model_edits)} rejected={len(rejected)} "
              f"halluc={len(halluc)} t={t_model:.1f}s media={t_media:.1f}s {err or ''}", flush=True)
    n = len(results)
    summ = {
        "host": f"{platform.system()} {platform.machine()}", "model": agent.text.model, "vision_model": agent.vision.model,
        "cases": n, "rules_accuracy": sum(r["rules_ok"] for r in results) / n,
        "model_only_accuracy": sum(r["model_ok"] for r in results) / n,
        "hybrid_accuracy": sum(r["hybrid_ok"] for r in results) / n,
        "invalid_edit_rate": sum(len(r["rejected"]) for r in results) / max(1, sum(len(r["model_edits"]) for r in results)),
        "cases_with_hallucinated_constraints": sum(bool(r["hallucinated"]) for r in results),
        "errors": sum(bool(r["error"]) for r in results),
        # disputes the production agent would queue for Gemini, and who was right in them
        "disagreements": sum(r["disagrees"] for r in results),
        "merged_accuracy_trust_qwen_everywhere": sum(r["merged_ok"] for r in results) / n,
        "disagreements_improvements": sum(r["disagrees"] and r["merged_ok"] and not r["rules_ok"] for r in results),
        "disagreements_regressions": sum(r["disagrees"] and r["rules_ok"] and not r["merged_ok"] for r in results),
        "disagreements_both_wrong": sum(r["disagrees"] and not r["rules_ok"] and not r["merged_ok"] for r in results),
        "flagged_disagreements": sum(r["flagged_disagrees"] for r in results),
        "baseline_correct_cases": sum(r["rules_ok"] for r in results),
        "regressions_on_baseline_correct": sum(r["rules_ok"] and not r["merged_ok"] for r in results),
        "model_edits_total": sum(len(r["model_edits"]) for r in results),
        "model_edits_valid": sum(len(r["model_edits"]) - len(r["rejected"]) for r in results),
        "media_errors": sum(len(r["media_errors"]) for r in results),
        "avg_seconds_model_per_case": round(sum(r["seconds_model"] for r in results) / n, 2),
        "avg_seconds_media_per_case": round(sum(r["seconds_media"] for r in results) / n, 2),
    }
    print(json.dumps(summ, indent=1))
    tag = ("_samples" if "--samples" in sys.argv else "") + ("_nomedia" if no_media else "")
    out = ROOT / "code" / "runs" / f"benchmark_{agent.text.model.replace(':', '_').replace('/', '_')}{tag}.json"
    out.write_text(json.dumps({"summary": summ, "results": results}, indent=1, default=str), encoding="utf-8")
    print("wrote", out)


if __name__ == "__main__":
    main()
