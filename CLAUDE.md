# Project instructions

Keep `CLAUDE.md` under 50 lines and under 500 words.

## Read only what the task needs

- See README for setup and `docs/research-status.html` for research context.
- Before planning a run, search `results/registry.sqlite` with
  `uv run python -m src.registry results search "<topic>"`.
  Check the split, label budget and gate rule before comparing runs.
- For prior work, search `literature/registry.sqlite` with
  `uv run python -m src.registry literature search "<topic>"`.
  Check the source before citing a claim.
- Replace `search "<topic>"` with `show "<path>"` for one record.
  Keep scientific decisions separate from scoring.
- For recursive self-improvement experiments, measure a fixed, expert-designed
  agent first. Select failure modes from evaluation results.
- Do not vendor or retrain DIPPI. Report validation and test separately.
  Report the test once.

## Changes

- Never commit or upload private TMP data. Only the configured agent LLM may receive it.
- Sync code between machines through Git only. Verify data changes on real inputs.
- Run checks: `uv run --extra predictor ruff check .` and
  `uv run --extra predictor python -m pytest -q` (needs `npm ci --prefix src/agent/pi`).
  Run modules as `uv run python -m src.<module>` from the repository root.
- Update affected docs in place.
  Use `remote-api-agent` for remote API runs and `results-report` for reporting.
