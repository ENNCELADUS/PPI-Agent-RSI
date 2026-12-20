<div align="center">

  <h1 style="margin-top: 10px;">PPI-Agent-RSI</h1>

  <h3>LLM scientific agents for membrane protein–protein interaction discovery, with recursive self-improvement under sparse experimental feedback</h3>

  <div align="center">
    <a href="https://github.com/ENNCELADUS/PPI-Agent-RSI/graphs/commit-activity"><img alt="GitHub commit activity" src="https://img.shields.io/github/commit-activity/m/ENNCELADUS/PPI-Agent-RSI"/></a>
    <a href="https://www.python.org/downloads/"><img alt="Python" src="https://img.shields.io/badge/python-3.11+-blue.svg"/></a>
    <a href="https://docs.astral.sh/uv/"><img alt="uv" src="https://img.shields.io/badge/env-uv-purple.svg"/></a>
  </div>

  <p>
    <a href="#why-ppi-agent-rsi">Why?</a>
    ◆ <a href="#quick-start">Quick Start</a>
    ◆ <a href="#installation">Installation</a>
    ◆ <a href="#architecture">Architecture</a>
  </p>

  <img src="./docs/rsi-architecture.svg" alt="Recursive self-improvement rounds and frozen inference" width="900">

</div>

## Why PPI-Agent-RSI?

Most membrane PPIs are not in public databases, and wet-lab labels arrive slowly and in small batches. This
project asks if an LLM agent can learn from such sparse feedback and outperform an active learning DL model.

## Quick Start

```bash
# 1. Clone and install (Python ≥ 3.11 via uv; Node for the pi agent runtime)
git clone https://github.com/ENNCELADUS/PPI-Agent-RSI.git
cd PPI-Agent-RSI
uv sync
(cd src/agent/pi && npm ci)

# 2. Configure the LLM endpoint (the shell only; never written to files)
export GATEWAY_API_KEY=...  GATEWAY_API_BASE=...

# 3. Build the PRING classification sandbox and run one batch
uv run python -m src.data.builders.build_pring_sandbox
uv run python -m src.data.builders.build_pring_cls
uv run python -m src.eval.pring_test smoke-run --model gateway/deepseek-pro --limit 1
```

> **Prerequisites**: the PRING data and the private TMP / 22T data in the git-ignored `data/`. The data is not in
> this repository. Run all modules from the repository root as `python -m src.<module>`.

## Installation

```bash
uv sync                          # core dependencies + dev group (pytest, ruff)
uv sync --extra predictor        # src/predictor: torch, numpy
uv sync --extra dgcnn            # src/baselines/dgcnn (SEAL baseline)
(cd src/agent/pi && npm ci)      # the pinned pi agent runtime
```

### LLM endpoint

**Option 1: Model API gateway (default).** Set `GATEWAY_API_KEY` and `GATEWAY_API_BASE`. Both are required;
the adapter has no default endpoint. GPT uses the streaming `/api/v1/response` endpoint;
`gateway/deepseek-pro` and `gateway/kimi` use `/api/v1/start`. pi still manages the tool loop and the Python tools.

**Option 2: DeepSeek V4 Pro endpoint.** Set `LLM_API_KEY` and `LLM_API_BASE`, then use
`--model custom/<model-id> --thinking high`. The provider reuses pi's built-in model settings.

> **Notes**: Credentials are never written to run artifacts. Gateway model limits use local budgets (128k context,
> 16k output). Reported gateway costs are zero placeholders. Use `--workers 8` for eight concurrent batches.

Reject older smoke runs with missing predictions even if they exited successfully.
A one-batch check (`--limit 1`) exits with an error if predictions are missing or the response failed or hit its length limit.
Use a new run name after changing the model, reasoning level, prompts or data.

## Local research indexes

Run these commands from the repository root. Each query refreshes its local SQLite file and returns JSON.
Use a path from a search result with `show`.

```bash
uv run python -m src.registry results search "memory-pro-high"
uv run python -m src.registry results show "results/classification-test/summary.html"
uv run python -m src.registry literature search "Janus"
uv run python -m src.registry literature show "literature/self-improvement/2026_janus.pdf"
```

- `results/registry.sqlite` indexes PRING and MUS22T run metadata, summaries, discovery counts and HTML reports.
  A run record alone does not establish completion.
- `literature/registry.sqlite` indexes the local `literature/README.md` paper table, `docs/literature.md`
  and Markdown research reviews. Search covers review text and paper metadata. It does not extract PDF text.

Edit the source files. Both databases are disposable and Git-ignored. Use `build` in place of `search "<topic>"`
to refresh one index and print its record counts.

## Architecture

| Package | Role |
| --- | --- |
| `src/data` | Paths, protein identity, public-database parsers, negative sampling; `builders/` makes every split and sandbox |
| `src/agent` | The agent: tools served over localhost HTTP, one pi session per round, the two memory layers, prompts |
| `src/predictor` | The B0 / V3 motif-graph PPI predictor (inference only) and its ESM-3 feature store |
| `src/baselines` | The DGCNN (SEAL) baseline |
| `src/eval` | Drives the agent: the oracle (sealed labels), discovery rounds, classification tests, reveal rounds, scoring |

Run the [CI checks](.github/workflows/checks.yml) locally with `uv run --extra predictor ruff check .`
and `uv run --extra predictor python -m pytest -q` after you install pi.

| Path | Contents |
| --- | --- |
| `docs/introduction.md` | Motivation and the three research directions |
| `docs/research-status.html` | Research status: task formulation, splits, current design and results |
| `docs/literature.md` | Groups of related work with the whitespace for each, PPI works that use an LLM or an agent, and the three proposed directions |
| `docs/rsi-architecture.svg` | The figure above |
| `results/` | Readable summaries, one folder per run (raw artifacts in `data/PRING/runs/`) |
| `tests/` | pytest suite, mirrors `src/` |
| `data/`, `docs/research-reports/`, `docs/superpowers/` | Git-ignored: private data, research reports and literature notes, design notes |
