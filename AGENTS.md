# AGENTS.md

Academic ML repo (U. Minho DAA 2026/27). No README, no CI, no build — notebooks + CSVs.
Goal: predict `AGE_RANGE` (16 classes, INS 2019 survey) plus a report on profile anomalies.

## Start here
- `docs/contexto.md` (task/data/work rules) → `docs/plano_modelacao.md` (frozen decisions, source of truth) → `docs/runbook.md` (execution order). `docs/INDICE.md` maps everything else; `HANDOFF.md` (gitignored) holds the current branch's session state.
- Checkpoint work: `docs/checkpoint_walkthrough.md` (10-min / 2-speaker script), `docs/plano_melhorias.md` (improvement plan + execution log), `docs/auditoria_eficiencia_checkpoint.md` (verified risks), `notebooks/exp/` (fold-safe experiment scripts).
- Metric is **Macro F1** over 16 `AGE_RANGE` classes, never accuracy. Final score = 30% public + 70% hidden.

## Environment
- Always `conda run -n daa ...` (pandas 3.0.6, sklearn 1.9.1, xgboost 3.4.1, lightgbm 4.6.0, catboost 1.2.10, shap 0.52). No system `pip` — new deps via conda and explicit approval only.
- NB01–07 stay on the old stack so a colleague without the new packages can still run the pipeline; pilot new deps in later notebooks.
- pandas 3.x: `select_dtypes(include='object')` misbehaves on `str` dtype — pass `'str'` explicitly when touching NB01/NB02.
- sklearn 1.9: `LogisticRegression` no longer accepts `multi_class`. XGB needs a numpy matrix and rejects `[`, `]`, `<` in feature names.
- Execute via `conda run -n daa jupyter nbconvert --to notebook --execute <nb> --inplace`, run from `notebooks/` (paths are hardcoded `../data`). There is no fast mode in the active notebooks (`NBxx_MODO=rapido` exists only in archived ones). NB16/NB18 resume from NPZ/JSON caches in `data/`; deleting a cache forces that computation. NB03 does **not** read its own `sub07_oof.npz`, so a rerun repeats the ~46 min search (budget 1.5–2.5 h, not 30–60 min).

## Pipeline (top-to-bottom, kernel `daa`)
- `Notebook_01` (clean) → `02` (encoding, 311 features) → `03` (final model / sub07) → `06` (anomalies). `04` = interpretability, `16` = leak proof, `18` = active screening bench.
- **Base trap:** NB03 reads `train_nb02_339.csv` (339 features) and asserts that count — the current NB02 writes the 311-feature base, which NB03 refuses. Regenerate 339 with NB02 from commit `4ae5b6c`, redirecting its two `to_csv` calls to `train_nb02_339.csv` / `test_nb02_339.csv`; verify SHA-256 against `data/nb02_339_manifest.json`. `PID` is a column in the new base, never a feature.
- `notebooks/arquivo/` (NB05, 07–15, 17, 19) is frozen/retracted — do not re-run or edit.

## Frozen modeling state
- Honest ceiling ≈ 0.504–0.509 (colleague's sub07, honest CV 0.5089); nothing honestly beats ~0.51. Deltas ≤ ±0.004 are noise.
- **Retracted — do not use for decisions:** any CV built on relabelled labels or the Q2 selection channel (E24–E27, mc5, dose ladder, combos A/B1/B3, NB11/13/15 tables). They were inflated +0.036–+0.061 by fold leakage; `Notebook_16` is the authoritative proof.
- Honest-CV rule: any target/weight/selection used inside CV must be regenerable without the held-out fold. Global OOF files are diagnostic only.
- Modeling is frozen by default: add new models/features only on explicit request; the user reviews diffs and outputs before commit.

## Data / git hygiene
- `data/*.csv`, `*.npz`, `*.json` are gitignored and regenerable. Committed by design: `data/resumo_variaveis.csv`, `nb04_oof.npz`, `nb05_enc.npz`, `nb05_f4v2.npz`. `docs/*.md` are tracked; figures/PDFs/CSVs stay local.
- Shared repo (`davidalves2/DAA`, currently branch `rui-1`): keep diffs minimal and intentional. `status`/`diff`/`log` are fine; leave `commit`/`push` to the user. `checkpoint/` is a gitignored local artefact package, not source.

## Submissions
- Header `RowId,AGE_RANGE`, RowId `0..3654`, 3655 rows in original test order — validate against `data/example_submission_10.csv` (the official text omits `RowId`; the example wins).
- 3 valid submissions/day. Never tune on the public leaderboard — CV (`StratifiedKFold(5, shuffle, seed=42)` on `data/train_nb02.csv`) decides. Generate CSVs locally; never auto-submit without an explicit request.

## Conventions
- Chat in English, concise; report docs in PT-PT. Reference code as `path:line`.
- Verify by executing — don't trust notebook prose over outputs. Don't create files unless needed.
