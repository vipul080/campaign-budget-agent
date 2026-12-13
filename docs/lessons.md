# Lessons learned

**1. Benchmark the model before trusting it.** I labelled 51 cases (14 hard ones plus 37 worked examples) and
measured Qwen 3 8B against the rules. It proposed 216 allocation edits; 8 survived grounding, and every plan
change it caused was a regression, mostly from an invented "whole blocks only" rule. Gemini, asked to review,
confirmed two of those invented rules. Result: models suggest; code decides money.

**2. Ground every claim.** The validator requires a real, visible evidence ID or a verbatim quote. In the full
run it rejected 427 unsupported allocation edits and 47 creative answers that copied an example ID from the
prompt. None reached the output.

**3. Look for the trap behind the obvious answer.** Twin cases shared the same data but had different signed
creative requirements. Funding the best performer in both broke the requirement in one. Catching these needed
reading the requirement, checking the real image or video frames, and only excluding on clear evidence.

**4. Know what each model is good at.** The 4B vision model answered image questions well but often looped on
video frame sheets. Gemini read the frames reliably. So images go local, video goes to Gemini.

**5. Plan for failure.** Free quotas run out and local servers stop. Every model step has a fallback, and the
output is never blocked.

**6. Be honest about reproducibility.** The rules path is byte-for-byte repeatable on a clean machine. Model
answers vary between runs (a fresh live run matched 6 of 7 allocations; the difference was a missed exclusion,
never a wrong one), so traces record each model response that shaped a result.
