# impact-desk — agent instructions

A grounded causal-measurement engine — answers "did it actually work?" with hand-rolled statistics (randomized experiments, difference-in-differences, synthetic control) and writes a client-ready measurement memo where every number traces to a computed fact; the LLM never invents a figure or a verdict.

**Public portfolio repo — this code is part of Max's pitch; keep it interview-clean.** Python 3.12. Tests: `python -m pytest -q` (same as CI).

## Hard rules

1. **Commits are 100% Max.** Never add AI co-author trailers or AI attribution to commits, code comments, or docs.
2. **Evidence before "done"** — run the tests and show the output.
3. **No secrets in git**; `.env` stays local.
4. **Teach while doing** — Max is learning; explain the why in plain terms as you work.
5. **Cross-model review before merge** on non-trivial changes — whichever model wrote it, the other reviews.

Keep diffs small and readable — every line in this repo should be explainable in an interview.
