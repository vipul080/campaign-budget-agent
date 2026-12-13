# Architecture

## Pipeline for one request

1. **Snapshot at the cutoff (`as_of`).** Only deliveries dated and reports published on or before the cutoff
   are used. A result that settles later is `pending` (null, never 0). Limits use the latest record that is
   both effective and reported by the cutoff; signed limits supersede provisional ones.
2. **Cells.** One cell per ad and placement: spend, qualifying outcomes, primary metric, secondary rate,
   whether it meets the client's limit, and the caps that apply.
3. **Rules.** Recurring question patterns become typed edits that quote the sentence they came from:
   minimum outcomes, indivisible booking blocks, shared caps, fixed booking options, placement creative
   requirements, conditional follow-up tests, test prices.
4. **Models, only where flagged.** `rules.classify()` sends a case to a model only when the rules cannot
   decide. Models return typed edits only, each quoting the question or citing an evidence ID.
   - Local Qwen first. If its accepted edits would change the funded plan, the case goes to a
     **disagreement queue**, and Gemini reviews it when quota allows. The allocation stays with the rules.
   - **Creative recommendations** are written by the local model and kept only if grounded: the ad is in the
     case, the quoted line or video segment exists, the source is visible at the cutoff, every number
     appears in the evidence, and there are no dollar amounts.
   - **Signed creative requirements.** Copy language and slot length are checked in code; images by the
     local vision model; videos by Gemini on frames from the served playback window. An ad is excluded only
     when it clearly fails while another clearly passes. Unclear answers never exclude anything.
5. **Solve.** Greedy fill by the objective under per-cell, per-placement and shared caps (exact for this
   linear problem), or exhaustive search over fixed booking options. Hard rules cannot be overridden.
6. **Proof check.** Budget sums, eligibility, caps, guardrails, null for pending values, and every evidence
   reference visible at the cutoff.

## A/B test proposals

Every proposal names one concrete change: an accepted creative recommendation, the change the client asked
about, the best measured video segment of the booked cut, or a presentation change from the ad's own copy.
Arms A and B, what is held fixed, and a decision rule on both metrics are spelled out. When prices are given,
the cost and timing are worked out and compared with the budget left.

## Evaluator

`code/evaluate.py` gives one verdict per case: file contract, proof check, trace checks (evidence retrieved,
edits grounded), question coverage, and a semantic layer that recomputes every metric from the evidence,
checks that the rationale funds exactly the allocated ads, and fails generic or one-armed tests, creatives on
unknown ads, bundled changes credited to one element, and signed language or slot-length violations. It
caught 15 of 15 deliberately broken outputs. It cannot judge visuals itself.

## Fallbacks

| Situation | What happens |
|---|---|
| Ollama not running / model missing | Local steps fall back to the rules |
| No Gemini key, offline, or quota exhausted | Video checks and reviews are skipped; nothing is excluded |
| Model answer fails validation | Rejected and recorded in the trace |
| Any model step errors | That case keeps the deterministic plan |

The start-up banner says which tiers are available, so a run without models is never mistaken for the full agent.
