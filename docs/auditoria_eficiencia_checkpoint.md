# Audit: main-branch sync, data treatment and checkpoint readiness

Working note, 29 Nov 2026. Scope: verify whether `rui-1` is missing content from `main`;
audit data treatment (not just models); identify avoidable work and anything that would
be hard to justify at the checkpoint (30 Nov / 3 Dec 2026). Everything below was
verified by executing git/python commands against this checkout — no claim is taken
from notebook prose alone.

This file **complements**, rather than replaces, `docs/contributos_ramo_rui-1.md`.
That document is the catalogue of which numbers may be cited; this one is the evidence
trail behind it plus the operational findings.

---

## 0. Bottom line

1. **No commits from `main` are missing.** `origin/main` (`4ae5b6c`) is an ancestor of
   `rui-1` (`80d52a1`). The only local staleness is the local `main` branch, which is
   two commits behind `origin/main` — irrelevant to the work on `rui-1`.
2. **But `main`'s data treatment was deliberately overridden**, not merely merged:
   `rui-1`'s NB02 inserts a §4.1 step that drops 28 columns *before* the derived
   features are built. The headline result (sub7) still depends on the **old 339-base
   from `main`**, so the branch now carries two incompatible data bases. This is the
   single biggest justification risk at the checkpoint.
3. **NB02's stored outputs are stale**: they still show the 409 → 333 → 337 → 339
   chain and a final "339 features" conclusion, while the code writes 311 and the
   on-disk CSV has 313 columns. A reviewer opening the notebook will see a direct
   contradiction between code, prose and outputs.
4. **The largest inefficiency is the retracted label track**: NB11–NB15 produced
   0.52–0.55 CV numbers that were later shown to be leakage; the honest ceiling is
   0.504–0.509. That code is archived and must not be re-run or presented as gains.
5. **NB03's stored outputs disagree with its own markdown and with `relatorio.md`**
   (GB hyperparameters, 0.475 vs 0.4712, XGB 0.480 vs 0.4753, sub06 0.5051 vs
   0.5032, argmax share 80.5% vs 79.7%). The report is not inventing numbers — it
   mixes the original pre-regeneration run with the 24 Nov rerun without labelling
   which is which. This is the most visible risk if an examiner opens the notebook.
6. Most "efficiency" problems are therefore **provenance/documentation**
   problems, not compute problems: two bases, stale outputs, local-only figures and
   caches, and a final submission that cannot be byte-reproduced from a fresh clone.

---

## 1. Git / main-branch audit (verified)

Commands run (after `git fetch origin`; the fetch produced no changes):

```
git remote -v
git branch -avv
git merge-base --is-ancestor origin/main rui-1   # exit 0
git log --oneline main..origin/main
git diff --name-status origin/main..rui-1
git ls-remote --heads origin
```

| Ref | Commit | Note |
|---|---|---|
| `origin/main` | `4ae5b6c` | "Notebooks 1-4 limpos, modelo ordinal final (Kaggle 0,51) e registo de experiências" |
| local `main` | `90de7fc` | **behind `origin/main` by 2** (`e6bbeac`, `4ae5b6c`) |
| `rui-1` / `origin/rui-1` | `80d52a1` | current branch, equal to remote |

- `git merge-base --is-ancestor origin/main rui-1` returned **0**: every commit on
  `main` is already in `rui-1`, via the merge `0cab462` ("reorg notebooks + sync
  conteudo main"). There are **no unpulled commits**.
- `git ls-remote --heads origin` shows only `main` and `rui-1`; no other branches,
  no tags. Nothing remote is being missed.
- `git diff --name-status origin/main..rui-1`: **no file from `main` was deleted**.
  `registo_experiencias.md` is byte-identical on both sides. All of `main`'s
  `notebooks/Notebook_01..04.ipynb` still exist.

### 1.1 What changed relative to `main` (code cells, not prose)

Compared cell-by-cell by parsing the `.ipynb` JSON from both revisions:

| File | Result |
|---|---|
| `Notebook_01.ipynb` | Code **and** markdown identical to `main`. |
| `Notebook_04.ipynb` | Code **and** markdown identical to `main`. |
| `Notebook_02.ipynb` | Substantive: §4.1 drop of 28 columns inserted **before** `criar_features`, so `N_NAO_APLICAVEL` is computed on the reduced column set. This is a **data-treatment change**, not a cosmetic one. |
| `Notebook_03.ipynb` | Reads `train_nb02_339.csv` by default, asserts 339 features, saves `sub07_oof.npz` / `sub07_test_proba.npz`, and refuses to overwrite the delivered sub07 unless `NB03_OVERWRITE=1`. |
| `submissions/sub01_arvore_referencia.csv` | One prediction changed at RowId 2601 (15 → 13), inherited from earlier commit `726d635`; no impact on conclusions. |

**Conclusion for the checkpoint:** "we pulled all of `main`" is true at the commit
level, but the honest phrasing is "we integrated `main`, then superseded its NB02
data treatment with the §4.1 clean-base change and kept the old 339 base only for
the final model." Do not imply that the current NB02 reproduces sub07.

---

## 2. Data-treatment audit (verified against executed outputs)

### 2.1 Shapes and bases actually on disk

Measured with `conda run -n daa python` (pandas 3.0.6):

| File | Rows | Columns | Meaning |
|---|---:|---:|---|
| `data/dataset_train.csv` | 10 962 | 237 | PID + 236 raw variables |
| `data/dataset_test_X.csv` | 3 655 | 236 | PID + 236 raw variables |
| `data/train_nb01.csv` | 10 962 | 262 | PID + 260 features + target |
| `data/test_nb01.csv` | 3 655 | 261 | PID + 260 features |
| `data/train_nb02.csv` | 10 962 | 313 | PID + **311** features + target (current NB02) |
| `data/test_nb02.csv` | 3 655 | 312 | PID + 311 features |
| `data/train_nb02_339.csv` | 10 962 | 341 | PID + **339** features + target (sub07 base) |
| `data/test_nb02_339.csv` | 3 655 | 340 | PID + 339 features |
| `data/train_nb02_old.csv` | 10 962 | 411 | pre-selection backup; keep until delivery |

The 28 columns present only in the 339 base are exactly the PE/PN/SS/MH blocks:
`MH1A`–`MH1H` (8), `PE1`,`PE2`,`PE2_ESTADO`,`PE3`,`PE4`,`PE4_ESTADO`,`PE5`,
`PE6`,`PE6_ESTADO`,`PE7`,`PE7_ESTADO`,`PE8`,`PE8_ESTADO`,`PE9`,`PE9_ESTADO` (15),
`PN1`,`PN2` (2), `SS1`–`SS3` (3).

### 2.2 The 311 base is not "339 minus 28"

`N_NAO_APLICAVEL` is recomputed after the drop in the current NB02. Comparing the
two bases row by row:

- `N_NAO_APLICAVEL` differs in **10 702 of 10 962 rows**;
- `PID` and `AGE_RANGE` are aligned between the two bases.

So the two bases have different feature *semantics* for that count, not just a
different column count. This is documented in `docs/contributos_ramo_rui-1.md`
§3.1/§9 and verified here. **Never describe the 311 base as the 339 base with 28
columns removed.**

### 2.3 NB02's stored outputs contradict its code — must fix before checkpoint

Stored outputs in `notebooks/Notebook_02.ipynb`:

- cell 11: `Colunas: 409 -> 333`
- cell 25 (ablation): 409 → 333 → 337 → **339**
- cell 28: `Guardado: train_nb02.csv (10962, 340) | test_nb02.csv (3655, 339)`
- final markdown cell: `O conjunto final tem 339 features`

Current code instead drops 28 columns at cell 14, so a real re-run would print
409 → **305 → 309 → 311** and save DataFrames of `(10962, 312)` / `(3655, 311)`
(311 features + target on train; 311 on test) before `to_csv` writes `PID` back
as a column, giving the 313/312 CSVs that are on disk. The notebook outputs are
from the pre-§4.1 execution and were never refreshed. The on-disk CSV was
generated by the current code, so the CSV is right and the notebook is stale.
The §4.1 cell also has `execution_count=None` — it was never executed in the
committed notebook. Worse, only NB03 guards its base (`assert X.shape[1]==339`);
NB16 and NB18 have **no 311 assert**, so a partial NB02 rerun could silently write
339 columns into `train_nb02.csv` and change every 311-based result without any
notebook failing.

`docs/contributos_ramo_rui-1.md` §3.1 and §5 already flag this; this audit confirms
it by reading the cell outputs. **Minimal fix:** re-run NB02 top-to-bottom once
(~5 min) so the stored outputs and prose match the 311 base, and keep the 339 base
as a separate, explicitly-labelled artefact with its manifest.

### 2.4 Evidence that the 339 base is preserved and valid

`data/nb02_339_manifest.json` records the generator (`Notebook_02.ipynb @ 4ae5b6c`),
the 339 feature names, and SHA-256 hashes. Verified with `sha256sum`:

- `train_nb02_339.csv` → `66522e9e…` (matches manifest)
- `test_nb02_339.csv` → `cccf9fc5…` (matches manifest)

Note: `docs/contributos_ramo_rui-1.md` §7.5 still says "the 339 base is not
preserved" — that statement is now **outdated**: the base and its manifest exist
locally. The open problem is that they are gitignored, so a fresh clone loses them.

### 2.5 Leakage decisions that are defensible

From NB01/NB02 code and the stored outputs:

- `WGT` is removed because the survey weight is calibrated by five-year age group,
  i.e. it encodes the target. Defensible and documented.
- Survey sentinels are kept as distinct negative codes rather than collapsed, so
  "Não aplicável" and "Sem resposta" remain distinguishable (205 ordinal/binary
  columns + 171 one-hot from 22 nominals = 409 features, no NaNs).
- Selection removes 70 near-constant and 6 duplicate columns (409 → 333) with a
  measured CV gain (0.4625 → 0.4688).
- `FAIXA_MINIMA`/`IDADE_MINIMA` are built from candidate age variables validated
  against the upper bound of the declared class (IN25 excluded: 2.8% violations);
  48.1% have informative minimum and only 4 rows have minimum above real class.
  This is the largest single ablation gain (0.4663 → 0.4742) and is a legitimate,
  explainable feature — but it is also partly questionnaire routing, so declare it.
- No train/test asymmetry was found in shape/column logic; both bases pass
  `assert` checks for identical columns and zero NaNs.

### 2.6 The WGT issue is a dataset-version mismatch, not a cleaning error

Verified directly: `data/dataset_train.csv` has 237 columns and
`data/dataset_test_X.csv` 236, and **neither contains `WGT`**. NB01 cell 4 still
does `train_df.drop(columns=['WGT'])` unconditionally, so executing NB01 today
raises `KeyError: "['WGT'] not found in axis"`. Its stored output prints
`Dimensão do Treino: (10962, 237)` *after* the drop, which means the notebook once
ran on the original 238-column raw file.

User clarification (29 Nov): `WGT` was a target-leaking feature the teachers had
forgotten to remove; they later re-uploaded the datasets without it. So the
cleaning logic is correct and the data actually used for all results is WGT-free.
The only residual issue is reproducibility: the notebook is pinned to the old
raw file and will fail on the current one. Fix: make the drop conditional
(`if 'WGT' in df.columns`) and note in the report that the raw files were
re-uploaded. This is a documentation fix, **not** a justification problem — the
leakage decision itself is fully defensible.

Other verified data-treatment details worth having ready:

- `N_NAO_APLICAVEL` is **not** a count of every "Não aplicável". It sums `-1`
  over 177 ordinal/`_ESTADO` columns only; it ignores numeric `-1` (≈14.4/row),
  nominal NA one-hots (≈8.3/row) and `-3` (≈0.3/row). It counts 54.9 of ~77.9
  markers per row; correlation with the full count is only 0.404. Rename or
  document the exact definition, and never compare its 339 and 311 values as if
  they meant the same thing.
- Feature selection is **transductive**: `pd.concat([X_base, test_enc])` is used
  for near-constant/duplicate detection and category scales. Impact is tiny
  (train-only would drop 69 instead of 70; the extra column is `IN5_ADM`), but
  it conflicts with the team's own "no test-derived statistics" rule — declare it.
- NB02's ablation uses hardcoded `min_samples_leaf=20, l2=1`, while NB03's
  search selected `10/10`; the quoted 0.4742 is therefore not the tuned model.
- `IDADE_MINIMA` and `FAIXA_MINIMA` are 0.98-correlated and no single-feature
  ablation exists; the pair adds ≈ +0.0079. Be ready to say which one carries it.
- Sentinels were never compared with imputation. Defensible for trees
  (missingness is routing), but `StandardScaler` on `-1` biases the
  LogisticRegression/SVM/KNN comparison in NB03. Say "not tested", not "rejected".
- Prose imprecisions: `NR` appears in `IN19`, `PA5` and `SK5` (not just `IN19`);
  43 rows with `AM1="Sem resposta"` had empty `IN16` filled as "Não aplicável";
  `N_DIFICULDADES` uses 12 autonomy columns (not 13 — `IN15` is excluded);
  `HHID` uniqueness does not prove different households.

---

## 2b. Report vs notebook numbers (verified from stored outputs)

NB03 was re-executed on the regenerated 339 base, but its markdown and
`docs/relatorio.md` still describe the earlier run. Selected disagreements:

| Item | NB03 stored output (24 Nov rerun) | NB03 markdown / `relatorio.md` |
|---|---|---|
| Best GB params | `min_samples_leaf=10`, `l2=10`, 183 trees | `min_samples_leaf=20`, `l2=1`, 156 trees |
| GB optimised CV | **0.4712** | 0.475 / 0.474 |
| XGB multiclass | **0.4753** | 0.480 |
| Ordinal+regressor ("sub06") | **0.5032** (nested t=0.4) | 0.5051 (fixed t=0.35) |
| 3-family median | **0.5087** | 0.5089 (documented as rerun separately) |
| XGB / HGB median | **0.5058 / 0.4987** | 0.5065 / 0.5006 |
| argmax / median share | **79.7% / 20.3%** | 80.5% / 19.5% |
| depth-8 tree | **0.4049 ± 0.0131** | 0.4072 ± 0.0057 |

The 0.5051 figure is additionally ambiguous: in the 24 Nov rerun (cell 33) it is
the label "Média dos 3 + regressor", whereas the report attaches it to the single
ordinal+regressor ("sub06") result; the single ordinal+regressor is 0.5032 in that
cell. NB04's stored output and `data/sub07_por_classe.csv` support an original
0.5051 run. The fix is not to declare one side wrong, but to label every number by
run and by exact variant: "original (pre-regeneration)" vs "24 Nov rerun".

Two further precision problems in the retraction material:

- The retraction table in `relatorio.md` / `contributos_ramo_rui-1.md` labels rows
  "FH mediana a 0.35", "LGB mediana a 0.45", "flat mediana a 0.40" while the
  relabel/ honest *pair* values are actually argmax+corr (0.5364/0.5003 etc.); the
  medians belong to the best relabel-free fallback column. Fix the labels.
- "0.498…0.508 honest" conflates honest relabel pairs (range **0.4766–0.5040**)
  with the best relabel-free fallback (0.5083). State them separately.
- "All honest pairs ≤ 0" is wrong for LGB: **+0.0004** (noise, but not ≤ 0).
- NB16's "same recipe" is only approximate: different relabel-selection rule
  (worst-15% by max confidence vs by probability of observed label; overlap 16.4%
  cited in the report but not stored anywhere), sampled vs exact median, and
  FH clip-without-renorm vs NB03's renormalisation. State the caveat explicitly.

All 17 files in `submissions/` were verified format-valid against
`data/example_submission_10.csv` (header `RowId,AGE_RANGE`, 3655 rows, RowId
0…3654, integer labels 0…15, no NaN, no duplicate RowId). The sub07 rerun matched
3507/3655 (95.95%) of the delivered file; 148 differences are mostly adjacent-band
decisions. `data/example_submission_10.csv` itself is **untracked**, so a fresh
clone cannot even regenerate a submission with NB03.

---

## 3. Efficiency assessment

### 3.1 Where effort was genuinely wasted

- **The relabel/quarantine track (NB11 → NB15, 28 Oct–4 Nov)** produced a ladder of
  apparently strong results (0.5093 quarantine, 0.5364 E26, 0.5460 E27, 0.5376 mc5)
  that were retracted on 4 Nov after sub11 scored 0.48 public against 0.546 CV.
  NB16 measured 32.4% of relabelled labels as fold-sensitive and +0.036…+0.061
  inflation. Honest CV for those recipes is 0.498–0.508. All of that model fitting
  was avoidable with a fold-safe rule applied at the start. The lesson to state at
  the checkpoint: *any target/weight/selection used inside CV must be regenerable
  without the held-out fold*.
- **A second, smaller waste**: the 0.62 claim from a third colleague and the
  repository's own `0b83faa "0.59"` commit (global cleaning before CV, followed by
  `0.40 F1`) show the same failure mode. Do not spend checkpoint time chasing it.
- **The delivered ensemble still uses the "noisy" 339 base.** §4.1 removes
  PE/PN/SS/MH based on a +0.0066 measured on a *single XGB*, but no 5-fold retrain
  of the 3-family ordinal ensemble on 311 exists. NB18's S1 (0.4998) is a 311
  **holdout screen**, not the sub07 recipe. At the checkpoint, answer explicitly:
  "if 28 columns are noise, why does the final model use them?" A defensible
  answer exists — the ablation did not transfer to the ordinal ensemble and
  sub07's 0.5089 is the best observed — but it must be said out loud.
- **The +0.0066 evidence is missing locally.** `arquivo/Notebook_09.ipynb` has no
  stored outputs, there are no `data/nb09_*` caches, and NB09 reads
  `train_nb02.csv` (now 311), so its `DROP28` selector would find **zero** columns
  today. Only `docs/plano_acima05.md:82` records the result. Either reproduce it
  against the 339 base or cite it as a logged historical experiment with that
  caveat.

### 3.2 Where compute is *not* the bottleneck

- 14 of 21 notebooks are archived in `notebooks/arquivo/`; their caches are local
  (185 MB in `data/`, ~100 files, prefixes `nb08_*` 34 files, `nb12_*` 18, `nb14_*`
  20, plus `nb10_*`, `nb11_*`, `nb16_*`, `nb17_*`, `nb18_*`). Keeping them costs disk
  but no runtime; deleting them would break the evidence trail. Leave them alone
  before the checkpoint.
- The active pipeline is cheap except for NB03: NB01 ≈5 min, NB02 ≈5 min,
  NB06 ≈6 min; NB03's stored timings imply ≈105–146 min (the runbook's 30–60 min is
  an underestimate). NB03 now protects the delivered sub07. Re-running the short
  pipeline steps is not a risk; re-running archived experiments is.

### 3.3 Real inefficiencies to fix (small, high value)

1. **Stale NB02 outputs** — one 5-min re-run fixes the code/prose/output conflict
   (§2.3). Highest value.
2. **Two bases, one name** — `train_nb02.csv` (311) vs `train_nb02_339.csv` (339)
   are easy to confuse; every result in the report must say which one it used.
   `docs/contributos_ramo_rui-1.md` §5 already has the "do not cite" list.
3. **Final result not reproducible from a fresh clone** — the 339 base and the
   figures (`docs/fig_*.png`) are gitignored; the delivered sub07 CSV lives in
   `submissions/` but its regenerating input does not. Either commit the manifest +
   generation steps (already in `docs/runbook.md`) or attach the artefacts to the
   checkpoint.
4. **NB06 silently falls back** to `combined_oof.npz` (0.4704) or `nb04_oof.npz`
   (0.4662) when `sub07_oof.npz` is absent, changing the anomaly count; state the
   OOF used for any anomaly number.
5. **NB04 crashes on the 311 base** (`PE7` is one of the 28 dropped columns). Its
   own OOF/anomaly caches (`previsoes_oof_nb04.csv`, `anomalias_nb04.csv`) are
   missing, and the tracked `nb04_oof.npz` is a *different*, older OOF (0.4662,
   466 anomalies). It is frozen evidence, not a pipeline step — present it as such.
   The runbook's advice to restore `*_old.csv` is wrong: those have 411 columns and
   no `FAIXA_MINIMA`; only `train_nb02_339.csv` has both `PE7` and `FAIXA_MINIMA`.
6. **Clean-clone story is broken.** `example_submission_10.csv` is untracked;
   among OOFs only `nb04_oof.npz` is tracked, so NB06 in a clone falls back to
   0.4662 / **466 anomalies**, not 235 (current run) or 260 (combined OOF).
   `contributos_ramo_rui-1.md:35` claims the fallback is 0.4704 — stale.
7. **Runtime and fast-mode claims are wrong.** NB03's stored timings imply
   ~105–146 min (not the 30–60 min in `runbook.md:14`); NB16's fold caches imply
   ~2.5 h. `NBxx_MODO=rapido` is **not implemented in any active notebook** — only
   in archived NB08/09/10/13/14. This has been corrected in `AGENTS.md`.
8. **Cached work is recomputed.** NB03 re-runs a 46-min `RandomizedSearchCV` and a
   12-min 7-model comparison on every execution, writes `sub07_oof.npz` but never
   reads it, and overwrites the OOF/test-proba caches unconditionally (only the
   CSV is guarded). NB04 refits the same 5-seed XGB ordinal OOF that is already in
   `sub07_oof.npz['proba_xgb']`. NB18 refits TabPFN in T17 even though S2 writes
   its probabilities to `nb18_tabpfn_proba.npz`; it also has 10 copies of the
   pairwise loop and 27 copies of a CSV merge block. NB18 has **zero stored cell
   outputs**, and the T18/T18b JSON files are not written by any notebook.
9. **"data/* is regenerable" is false** for ad-hoc artefacts:
   `nb02_339_manifest.json`, `nb18_t18.json`, `nb18_pca_proxy.json`,
   `sub07_metrics.json`, `sub07_por_classe.csv`, `impossiveis.json`. If deleted,
   the claims resting on them cannot be regenerated by the pipeline.

---

## 4. Checkpoint readiness

### Defensible as-is

- Task, metric (Macro F1 over 16 classes), 30/70 split, 3 submissions/day.
- Data cleaning chain and the two bases, provided the base is named per result.
- The honest ceiling 0.504–0.509, sub7 CV 0.5089 / public 0.51, with the explicit
  caveat that 0.5089 is an observed maximum over variants and thresholds selected
  on the same folds — not an unbiased estimate.
- The retraction story: sub11 0.48 public vs 0.546 CV, NB16 channel measurement,
  retracted E24–E27/mc5/quarantine.
- Error analysis (72.3% off-by-one on honest XGB-311), routing caveat (~36% of
  |SHAP|, measured on a tainted model — cite with the caveat), anomaly analysis and
  the qualitative "signal is diffuse" conclusion.

### Must fix or must disclaimer before presenting

| Priority | Item | Why |
|---|---|---|
| P0 | Label every model number by run in `relatorio.md` and NB03 | The report's GB params/CV, XGB 0.480 vs 0.4753, sub06 0.5051 vs 0.5032 and argmax share disagree with NB03's stored output. Both sets are real, from different runs. |
| P0 | Re-run NB02 or correct its stored outputs/markdown | Code says 311, notebook says 339; the §4.1 cell was never executed. |
| P0 | State the base (311/339) next to every number | 339 = sub7/NB03/NB04; 311 = NB16–18 and current `train_nb02.csv`. |
| P0 | Do not cite 0.52–0.546 from E24–E27/mc5 or the 0.5230 decomposition | Leakage; use NB16 honest pairs and sub7. |
| P1 | Add a RETRACTED banner to `plano_acima05.md` §7, M1/M2/M5 and §6 line 84 | They still read as live results; the log is the experiment source of truth. |
| P1 | Fix the retraction table labels and the honest range | Medians are fallback values, not pair values; honest pairs are 0.4766–0.5040, not "0.498–0.508"; LGB pair is +0.0004, not ≤ 0. |
| P1 | Add 311 asserts to NB16/NB18 and a PID-order check | Only NB03 guards its base; a partial NB02 rerun can silently change all 311-based results. |
| P1 | Say "CV observada" for 0.5089 | Selected on the same folds; not unbiased. |
| P1 | Make NB04 runnable, or declare it frozen with its exact OOF | It crashes on 311 (`PE7`), its caches are missing, and tracked `nb04_oof.npz` is a different old OOF (0.4662/466 anomalies). |
| P1 | Bring 339 base + manifest, `example_submission_10.csv` and figures to the checkpoint | Gitignored; a fresh clone cannot regenerate the submission or illustrate results. |
| P1 | Declare the routing caveat and the SHAP caveat | ~36% routing is estimated on the tainted NB14 relabel model; NB04 is the honest source. |
| P2 | Do not cite 76% off-by-one / E12 0.5037 as final | 76% is from relabel; honest is 72.3%; E12 was superseded. |
| P2 | Correct clean-clone fallback claims and runtime claims | Clone gives 466 anomalies (0.4662 OOF), not 235/260; NB03 ~105–146 min; no active `MODO=rapido`. |
| P2 | "sub09/sub10 pending submission" | Status is unknown; do not claim they were never submitted. |

### Resolved during the audit

- **WGT**: confirmed as a target-leaking survey weight that the teachers initially
  left in the dataset, then re-uploaded without. NB01's drop is correct; only the
  notebook's compatibility with the new raw files needs a conditional guard and a
  one-line provenance note.

### Questions only you can answer

1. Were sub09 and sub10 actually submitted, and what were their public scores? This
   is the remaining evidence for separating the quarantine channel from the relabel
   channel on the leaderboard.
2. Do you still have the NB09 T7a per-fold outputs/caches for the +0.0066 claim?
   The notebook has no stored outputs and the caches are absent locally.
3. Is the 0.62 claim from the third colleague still unverifiable? If they will share
   the protocol before the checkpoint, note it; otherwise treat as an external claim.
4. Which artefact set must be attached to the checkpoint (339 base, manifest, raw
   data, figures, caches)? The repository alone is not sufficient for full
   reproducibility.

### Fastest path to a defensible checkpoint (≈4 h total)

1. **1–2 h** — add a "run" column to the model table in `relatorio.md` and NB03's
   markdown; fix the nine numbers in §2b above. Do not delete the original-run
   numbers: they are the ones behind the delivered sub07.
2. **5 min** — re-run NB02 so §4.1 has an execution count and the saved-output
   text says 311; keep `train_nb02_339.csv` untouched (its SHA is verified).
3. **45 min** — add `assert X.shape[1]==311` to NB16/NB18 and a PID-order assert;
   write `data/base_manifest.json` with shapes + SHA for the 311 and 339 bases.
4. **1 h** — put RETRACTED banners on `plano_acima05.md` §7 and the three §6 rows,
   and fix the retraction-table labels/honest range in `relatorio.md`.
5. **30 min** — copy the 339 base, manifest, `example_submission_10.csv` and the
   report figures into the checkpoint package; state that NB04 is frozen evidence.
6. **2 min** — make NB01's `WGT` drop conditional and note the raw-file re-upload,
   so the cleaning notebook runs on the current data (see §2.6).

Optional if time remains: cache NB03's search result, reuse `sub07_oof.npz` in
NB04, and make T17 reuse S2's TabPFN cache (saves ~1 h on a future full rerun, but
does not change any reported number).

---

## 5. Relation to existing documents

- `docs/contributos_ramo_rui-1.md` — the authoritative "what to cite / what not to
  cite" catalogue; this audit verifies its claims and corrections. Two of its §7.5
  statements are now stale (339 base not preserved; sub07 rewrite risk) and its
  header commit hashes predate `80d52a1`.
- `docs/runbook.md` — execution order and 339-base regeneration recipe.
- `docs/plano_modelacao.md` — frozen decisions (source of truth).
- `docs/plano_acima05.md` §6 — full experiment log, including retracted rows.
- `docs/INDICE.md` — map of `docs/`.
- `notebooks/arquivo/README.md` — why each notebook was frozen.
