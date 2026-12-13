# Campaign Budget Agent

**An AI agent that decides where a client's remaining ad budget should go, and proves every claim it makes.**

Built for the HackerRank Orchestrate challenge *"Are the Campaigns Working?"* (December 2026). For each of
500 client requests the agent reads the campaign evidence available before a cutoff date, applies the
client's rules and limits, splits the budget, suggests creative changes and A/B tests, and explains its
decision with a cited record for every claim.

| Requests answered | Worked examples matched | Evaluator failures | Model cost |
|:-:|:-:|:-:|:-:|
| **500** | **37 / 37** | **0** | **$0** |

## The idea: deterministic core, AI at the edges

```
request ──► evidence filter ──► business rules ──► budget solver ──► proof check ──► answer + trace
            (only data           (eligibility,       (exact code,       (sums, caps,
             before cutoff)       caps, signed         never AI)          dates, IDs)
                                  requirements)
                                        ▲
                       AI only where judgment helps, always behind a validator:
                       • local Qwen 3 8B   – reads tricky questions, writes creative ideas
                       • local Qwen 3 VL   – checks ad images against requirements
                       • Gemini free tier  – checks video frames, reviews disputed cases
```

- **Money is never decided by a model.** Every dollar figure comes from a deterministic solver, so
  budgets always add up and respect caps.
- **The AI can suggest, not decide.** A validator rejects any model output that cites a record that
  doesn't exist, uses data from after the cutoff, invents a rule, or just repeats the current ad.
- **Offline-first and free.** Local models do the routine work; Gemini's free tier is a fallback for hard
  cases. If a model is missing, out of quota or offline, the case still completes on the rules.
- **Everything is auditable.** Each case writes a trace: the evidence used, every rule applied, every model
  call (fresh or cached), what was accepted or rejected, and why.

## What I learned

- **Confident models still invent things.** In testing, Qwen proposed a "whole blocks only" rule that was
  not in the brief, and Gemini agreed with it. Of 216 allocation edits Qwen proposed, 8 passed grounding,
  and the few that changed a plan were all regressions. So models were limited to suggestions.
- **The obvious answer was sometimes a trap.** An audit found ~10 cases where the best-performing ad broke a
  signed creative requirement (e.g. a 10-second video in a 4-second slot, or copy in the wrong language).
  The fix went into the rules engine, not into hand-edited answers.
- **Small local models have limits.** The 4B vision model handled images but not video frames reliably, so
  video checks go to Gemini, and an ad is excluded only on a clear "no" against a clear "yes".
- **Reproducibility is a design choice.** The rules path is byte-for-byte repeatable; model answers can vary
  between runs, so the trace records every model response that affected a result.

More in [docs/architecture.md](docs/architecture.md) and [docs/lessons.md](docs/lessons.md).

## Project layout

```
code/
  main.py              run the agent over a requests file
  evaluate.py          independent evaluator: one PASS/WARN/FAIL verdict per case
  campaign/
    data.py, context.py   load the evidence and build the snapshot at the cutoff
    rules.py              question patterns -> typed, quoted edits
    solver.py, engine.py  budget allocation under caps (deterministic)
    checker.py            proof check of every output row
    agent_hybrid.py       when and how models are consulted
    llm.py                Ollama / Gemini client, cache, quota fallback
    creative.py           grounded creative recommendations
    proposals.py          concrete A/B test proposals
    render.py             output row
  prompts/             system prompts for each model step
  tests/               226 tests (unit, regression, evaluator, handoff checks)
  tools/               benchmarks and debugging helpers
```

## Run it

Python 3.10+.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r code/requirements.txt
```

**Get the data.** The challenge dataset is not redistributed here. Copy the `dataset/` folder from the
official challenge repository (`interviewstreet/hackerrank-orchestrate-december26`) into the repo root.

```bash
python code/main.py --agent rules      # deterministic only, exact and repeatable
python code/main.py                    # full hybrid agent
python code/evaluate.py                # verdict per case in code/evaluation/evaluation.md
python -m pytest code/tests -q
```

**Models for the hybrid agent (optional, free):**
- [Ollama](https://ollama.com), then `ollama pull qwen3:8b` and `ollama pull qwen3-vl:4b`.
- A Gemini API key from Google AI Studio in `.env` as `GEMINI_API_KEY=...` (free tier, no billing).

At start-up the agent prints which models it can use. Anything missing simply falls back to the rules.

## Tech

Python · Ollama (Qwen 3 8B, Qwen 3 VL 4B) · Google Gemini free tier · ffmpeg (via imageio-ffmpeg) for video
frames · pytest

## License

Code: [MIT](LICENSE). The challenge dataset is not included and is not covered by this license.
