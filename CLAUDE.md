# CLAUDE.md

## Research task

LLM scientific agents for membrane protein–protein interaction (PPI) discovery, then recursive self-improvement
(RSI) of the agent workflow and, later, the PPI predictor under sparse experimental feedback. Docs:
`docs/introduction.md` (motivation), `docs/rsi-architecture.svg` (README figure), `docs/literature.md` (related-work groups, whitespace, directions D1–D3; verdicts in `.aris/`),
`docs/research-reports/<date>-<slug>.md` (git-ignored deep research), `docs/superpowers/specs/` (local designs).
Task, current design and status: `docs/research-status.html`; run summaries: `results/<run>/` (raw: `data/PRING/runs/`).
PDFs live in git-ignored `literature/<topic>/`; the index `literature/README.md` is tracked.

**Core thesis — do not let it drift:** measure a *fixed*, expert-designed agent before building any RSI. Failure
modes must come out of evaluation, never be assumed in advance. Name every split, arm, baseline and run by what
it is ("the development set", "the permuted-label arm"), never by a bare label; give a code label once in parentheses.

## Current state (2026-11-26, new RSI splits; DL arms and LLM-only arms done under the earlier round rules)

Replace this section on every update; history lives in git and the specs.
- **Round rules of 2026-11-26, in the code; first runs started 2026-11-26 ([spec](docs/superpowers/specs/2026-11-26-archive-and-one-gate-design.md); `docs/research-status.html` section 1 states them, section 4 the earlier rules):** revealed data is never dropped (archive); each candidate is built from the state in use plus all revealed labels (DL from scratch); revealed cases are in use at once and never gated; one gate on the system's final output decides the lessons and the predictor, paired bootstrap, drop only if clearly worse than the best kept state (≥ 90% of 2,000 resamples); a no-rounds final-test run per system gives the before score (`reveal_rounds baseline`); hits for every rule; on PRING every rule draws from all 732,655 development pairs (a random 2,000 has 26 positives; old files in `data/PRING/preset_20261126/`). Running: H20 port 30757 (ssh `H20-30757`; port 30838 was down), queue `data/dl_queue_20261126.sh` = 22T random, PRING random, 22T greedy, PRING greedy (logs `data/<benchmark>/predictor/al_<rule>.log`; 22T candidate 0 = checkpoint 0 of the earlier run; earlier-rule outputs renamed `*_20261125`; GitHub timed out there, so code went by `git push H20-30757:/2023533015/PPI-Agent-RSI rsi-dl-baselines:refs/heads/from-laptop` and a fast-forward merge). WSL (`ssh -p 2222 richard@<ip>`, IP changes on restart), launcher `data/reveal_20261126.sh` (baseline, rounds, test), tmux `rsi-mus22t` (LLM-only) and `rsi-pring` (LLM-only, then `--predictor`), runs `<data>-{baseline,reveal}-{llm,llmdl}-pro-high-20261126`. Not started: the 22T `--predictor` arm (needs the H20 candidates and the views by checkpoint). Every result below used the earlier rules.
- **Split change of 2026-11-24 ([plan](docs/superpowers/plans/2026-11-24-node-disjoint-validation-and-development-set.md)):** `data/` rebuilt (old files in `data/PRING/preset_20261123/`, `MUS22T/rsi_preset/`, `predictor/al_preset/`; counts and final-test hashes checked). DL predictor arms (`dl_rounds`; rules random and greedy = top-K by the predictor's score) on H20, 4 GPUs, all four done (val gate kept 22T random round 1, 22T greedy round 6, PRING random round 6, no PRING greedy round; final AUPRC checkpoint 0 → 10: 22T random 0.714 → 0.719, greedy 0.714 → 0.720, PRING random 0.695 → 0.697, all Δ CI cross 0; PRING greedy 0.695 unchanged; summaries `data/<benchmark>/runs/dl_<rule>/summary.json`, run with `uv run` on H20); PRING random ran on port 30757 (ssh alias `H20-30757`); port 30838 is ssh alias `H20`, same `/2023533015` (`train_*_al.sh <rule>`, logs `data/<benchmark>/predictor/al_<rule>.log`); summary `reveal_rounds al --data <d> --rule <r>`. LLM-only arm (`reveal_rounds rounds` then `test`, no predictor, deepseek-pro high, 8 workers) on WSL: runs `{mus22t,pring}-reveal-llm-pro-high-20261124`, launcher `data/llm_only_reveal.sh`; both done 2026-11-26: final AUPRC / AUROC 22T 0.592 / 0.575 (gate kept rounds 1, 4; $38.9), PRING 0.824 / 0.780 (kept round 2; $35.7; B0 0.695); no before score (no empty-memory final test on this split). **Every RSI number below is from the splits before it.**
- **Private split (built):** `data/TMP/agent_split/`: `train.csv` = agent look-up; `test.csv` = 1:1 non-public positives.
- **22T mouse sandbox (`pring_test --data mus22t`):** `agent_split/` (hidden) = transductive 8:1:1 + PRING negatives. [Test AUPRC](results/classification-test/summary.html): LLM-only 0.587, V3 0.716, [agent + V3](docs/superpowers/specs/2026-11-02-mus22t-llm-predictor-design.md) (`--predictor`) 0.708, PRING-trained B0 (no 22T training) 0.597. API cost (list prices): all runs $779 DeepSeek, ≈ $1,658 GPT-6.1 Sol; one 22T round $3.1–3.6.
- **22T rounds (new split):** training 65,912; development set 10,000 (1,000 from test + 9,000 from train); 10 × 100 drawn at random; final 8,366 and validation unchanged. **Baseline rule on both benchmarks = random draw** (as Zeng & Luo 2026; baseline arm = DL predictor + random); PRING random batches `hidden/dev_random.csv` (26 positives in 2,000; 1,012 in the balanced batches of the finished runs) run in `reveal_rounds --data pring` (B0 frozen); score rules and agent picks on 22T not built. Old split (preset 50 + 50 batches), final AUPRC gated (ungated): V3 0.716; DL 0.735 (0.712); LLM-only 0.593 (0.573); LLM + DL 0.715 (0.691).
- **SEAL-protocol splits (DL-comparable only):** random edge 80/10/10; propensity AUPRC 22T 0.944, TMP (≈ SEAL) 0.888.
- **PRING sandbox (built, closed-world; agent sees `sandbox*/` only):** [design](docs/superpowers/specs/2026-10-23-pring-sandbox-design.md), [classification spec](docs/superpowers/specs/2026-11-01-pring-classification-test-design.md).
  [Results](results/classification-test/summary.html) (V4 Pro): LLM-only full test AUPRC 0.799 vs B0 0.736; [two-layer memory agent](docs/superpowers/specs/2026-11-02-two-layer-memory-agent-design.md) final test 0.775 / cases 0.804 / + lessons 0.803 / no predictor: empty 0.801 (run of 2026-11-24, $36), cases 0.811; B0 retrained on the round labels 0.717 (frozen 0.695; `al_predictor`).
- **Closed-loop discovery ([spec](docs/superpowers/specs/2026-10-23-pring-wave-discovery-design.md)):** 10 × 200 picks of 2.04M pairs; ribosome dominates unless ablated. Agent = pi; B0 in `src/predictor/`; LLM `deepseek-flash` (V4.1-Flash-1017, thinking high). Never vendor/retrain DIPPI. [Public tracks](docs/research-reports/2026-10-19-public-ppi-benchmarks.md), [RSI positioning](docs/research-reports/2026-10-27-rsi-active-learning-positioning.md), [five paper features](docs/research-reports/2026-11-23-five-paper-features.md).

## Commands

Python ≥ 3.11 via `uv`; run from the repo root as modules; imports are `src.*`. Module map: `src/README.md`.
```bash
uv sync                                               # core deps + dev group (pytest, ruff)
uv run python -m pytest tests -q > pytest.txt 2>&1    # full suite; redirect (rtk note below)
.venv/bin/ruff check . && .venv/bin/ruff format <files you touched>  # lint; never `ruff format .`
rsync -az wangar2023@10.15.89.191:/public/home/wangar2023/DIPPI-DNN-based-Interaction-Predictor-for-Protein-Protein-Interactions/data/TMP data/
src/data/builders/fetch_public.sh idmap string_alias  # ID maps first; every source depends on them
src/data/builders/fetch_public.sh string biogrid intact hippie bioplex corum negatome intact_negative
uv run python -m src.data.builders.build_agent_split  # ~30 s, ~3 GB RAM, deterministic
python3 -m src.eval.verify_live_string 100 7 1        # n, seed, label: sampled test pairs vs live STRING
uv run python -m src.data.builders.build_pring_sandbox  # ~1 s; inputs and fetch commands in its docstring
uv run python -m src.data.builders.build_pring_tools  # ~80 s, needs mmseqs; scores + homologs for the tools
uv run python -m src.data.builders.build_pring_noribo  # ~5 s; ribosome-ablation sandbox (--sandbox sandbox_noribo)
(cd src/agent/pi && npm ci)                           # pinned pi for the agent harness
uv run python -m src.eval.rounds <name> <R>           # one true-feedback replicate; --until T stops after round T
uv run python -m src.data.builders.build_pring_cls && uv run python -m src.eval.pring_test <name>  # --limit N; --data mus22t
uv run python -m src.data.builders.build_pring_memory && uv run python -m src.eval.memory_agent rounds|test <name>  # rounds: val gate in sandbox_val/; test --arm memory|cases|empty [--no-predictor]
uv run python -m src.eval.score <labels.csv> <ranking.csv>  # private test.csv
uv run python -m src.data.builders.build_mus22t_rsi && uv run python -m src.data.builders.build_mus22t_rsi_sandbox  # training and development sets, random batches
bash src/data/builders/train_mus22t_al.sh|train_pring_al.sh random|greedy  # H20: DL predictor rounds (dl_rounds); 22T greedy after random
uv run python -m src.eval.reveal_rounds rounds|test|baseline <name> [--predictor] [--data pring]  # agent rounds on the random batches; baseline = final test with no rounds
uv run python -m src.eval.reveal_rounds al --data mus22t|pring --rule random|greedy  # DL predictor arm summary
uv run --extra predictor python -m src.data.builders.build_seal_split mus22t|tmp  # SEAL-protocol split; tmp ~20 s
uv run python -m src.data.builders.build_mus22t_agent_split && uv run python -m src.data.builders.build_mus22t_sandbox && uv run python -m src.data.builders.build_mus22t_scores  # ~75 s
```

- `fetch_public.sh` resumes downloads (`curl -C -`), pipes each to `src.data.public_db`, then deletes it.
- Tests use synthetic inputs; builders, fetch and live checks need real data or network, so "it imports" proves nothing: rebuild and compare checksums. **Baseline the suite before changing code.**
- A global `rtk` hook rewrites Bash output (`ruff` may print `[]`, pytest fake errors): use `.venv/bin/ruff`,
  redirect pytest, `rtk proxy <cmd>` for exact output; `rg` may fail under it, use `grep`.

## Project rules

- When a change alters behaviour a doc describes, update that doc in the same change. Update this file and
  README.md every conversation; replace deprecated text; keep both concise (this file under 120 lines).
- Experiment code reports results (`.claude/skills/results-report`); decisions come from reading them, not code.
- No formalism gates (digest pinning, contract verifiers, eligibility ceremony, run-blocking checks). Record
  provenance and proceed. The builders' asserts against silent wrong artifacts fail closed and stay.
- **Private data stays private:** never commit, push, upload or send TMP data anywhere except the LLM the agent
  is configured to call. `/data/` is git-ignored and no data is tracked.
- Sync code through Git only, never rsync/scp/tar working trees. WSL: `git pull` over SSH. H20 (ports 30757, 30838 of
  10.15.171.204 share `/2023533015`): `git pull` over HTTPS; a new container needs `/2023533015/.uv/bin/uv python
  install 3.14.6`. Detach H20 jobs with `setsid nohup` (plain `nohup` dies); cap `OMP_NUM_THREADS` (uncapped jobs stall).
- Merge finished branch or worktree work into `main` once suite and lint pass, review is adjudicated and any
  data-dependent path has run on real data; push `main`, delete the branch. Conventional Commits.
- Codex review after each big implementation wave: fresh `CODEX_HOME` per review (`auth.json`, `config.toml`:
  `gpt-6.1-sol`, effort high, approval never); background `codex review --base <sha>` to a file; adjudicate.
- `graphify-out/` (git-ignored) maps the repo: query it before a change, `/graphify . --update` after edits, full
  rebuild after moves or deletions. Raw extraction lists stdlib imports as dangling: ignore those.

## Architecture

`src/data` (paths, identity, sampling, public-DB parsers) never imports `eval` or `baselines`; dataset builders
live in `src/data/builders/`; `src/agent` (tools, pi session) never imports `eval` or reads `hidden/`, `eval`
drives it; `tests/` mirrors `src`. Each builder's docstring is the versioned protocol.

- **Private split:** `data/TMP/raw/` (DIPPI pairs) → `public_db` keeps each public source's pairs among TMP proteins as
  gene-level nodes (STRING v12.5, BioGRID, IntAct, HIPPIE, BioPlex, CORUM; tested negatives as raw accessions in
  `public_db/negative/`) → `build_agent_split` → `train.csv`, `test.csv`, `pair_annotations.parquet` (per-pair DB
  evidence), `split_stats.json`.
- **Identity (`ids.IdMap`):** an accession expands to *every* Entrez gene from UniProt idmapping and STRING
  aliases, else its STRING ID, else itself; a pair matches a DB if any node combination does. Deliberately
  permissive, so multi-gene proteins (histone H4 → 14 genes), TrEMBL and obsolete accessions cannot leak.
- **Positives:** union of raw positives, unordered; `NA`, self pairs and 6 pairs also labelled negative dropped.
  Public (any DB, STRING at any score) → train; non-public → test.
- **Tested negatives (train only):** Negatome 2.0 + IntAct negative on TMP accessions, minus TMP positives,
  curated-DB pairs and STRING ≥ 700.
- **PRING sampling (`negatives.pring_negatives`):** both ends drawn from the positive-endpoint multiset
  (degree-preserving), redrawn until not self/same-gene, not known, not drawn. Test is sampled first and rejects
  any public evidence; train rejects TMP positives, curated DBs, STRING > 700 and all test pairs.
- **PRING sandbox:** PRING BFS splits minus self pairs; training and validation share no protein (motif-graph region, B0's own split; 11,436 cross-boundary positives dropped); `sandbox_val/` = the gate's view. `annotations.tsv`: UniProt + GO minus sentences naming another gene, GO binding/complex terms.

## Pitfalls

Mistakes here produce a complete-looking **wrong artifact**, not an exception.

Terms: use these names in every doc and reply (code names in parentheses); four disjoint sets of pairs.
- **Training set:** labelled pairs that train the DL predictor and that the agent may look up (`kb.csv`). 22T 65,912 pairs; PRING 63,246.
- **Validation set:** selection only: DL hyperparameters and epoch, and the gate that keeps or drops each round. No round reveals it; the agent never sees its labels or, on PRING, its 869 proteins. 22T 9,364 pairs (agents gate on 400); PRING 9,406.
- **Development set:** pairs with hidden labels; each round reveals one batch, and these revealed labels are the only feedback. 22T `rsi/dev.csv`, 10,000 pairs, 10 × 100 revealed; PRING `hidden/dev.csv`, all 732,655 pairs of the 1,211 discovery proteins (`sandbox_disc/`; 10,334 positive, 1.41%), 10 × 200 revealed; runs before 2026-11-26 used 20,668 balanced pairs.
- **Final test:** fixed before any run, never revealed, scored once after the last round. 22T `rsi/final.csv`, 8,366 pairs; PRING `hidden/final_test.csv`, 10,280 pairs of the other 807 test proteins.
- **Update target (the central axis):** the part of the system state that the revealed labels change. Built: predictor weights, case memory, lessons. Not built: predictor recipe, predictor architecture, prompt, tools, workflow. An arm = update target × system × acquisition rule; the baseline arm = DL predictor, weights only, random rule.

- 22T is transductive on purpose: 99% of development and final-test positives have both proteins among the training positives.
- `data/MUS22T/sandbox/kb.csv` (all of `agent_split/train.csv`) holds the labels of 9,000 development pairs: RSI runs read `sandbox_rsi/kb.csv`.
- Raw negatives (18.4M, computational) are unused: 97% of GT-test negatives recur in training negatives.
- `public_db/*.tsv.gz` keep only pairs among current TMP proteins; adding proteins or changing `IdMap` means re-running every extract. 1,320 TMP proteins have no Entrez gene or STRING ID and match by accession only.
- 65,047 PRING-sampled TMP train negatives have a weak STRING link (≤ 700) by design; filter with `pair_annotations.parquet` for a stricter training set. IntAct pairs with both positive and negative evidence count as public.
- PRING keeps self pairs as positives (dropped here); motif `node_*` ids follow accession order. HuRI (broken TLS) comes via IntAct/BioGRID/HIPPIE.
- `predictor/pring_candidates.tsv.gz` carries labels: the agent sees scores only via `sandbox/scores.tsv.gz`.