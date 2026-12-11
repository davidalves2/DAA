# Plan to improve the models and the data — working draft

29 Nov 2026. Checkpoint 30 Nov / 3 Dec. Complements the existing shortlists
(`docs/plano_acima05.md`, `docs/mapa_aplicavel.md`,
`docs/pesquisa_quebra_platamar.md` §9–§10) and the audit
`docs/auditoria_eficiencia_checkpoint.md`.

**Starting point:** honest ceiling 0.504–0.509 Macro-F1; delivered sub07 = 0.5089
observed CV / 0.51 public; ~30 hypothesis tests already run, all rejected or
retracted except sub07. Expected realistic gain from everything below:
**+0.005…+0.015 (→ ~0.51–0.52)**, not 0.62. The plan is deliberately front-loaded
with *data* work: the model side is close to exhausted, while several data
decisions were never tested or are internally inconsistent.

---

## 0. Non-negotiable protocol (applies to every item)

1. `StratifiedKFold(5, shuffle=True, random_state=42)` on the declared base;
   the **same folds** as every previous comparison. Fold sizes 2193/2193/2192/2192/2192.
2. Screen first on the NB18 80/20 holdout (`seed=42`, 8769/2193) with a
   **pre-declared bar of +0.010**; only then spend a 5-fold. A screen is not a gain:
   ~30 variants were tested on that holdout, so the maximum under the null is ≈+0.02.
3. Adopt only on **5/5 folds** with delta above the ±0.004 noise band
   (σ ≈ 0.008–0.012). 4/5 is recorded as a tendency, never adopted.
4. **Fold-safe rule:** any target, weight, encoder, scaler, imputation statistic,
   selected column, threshold, cluster or anomaly score used inside CV must be
   regenerated without the held-out fold. Global OOF files are diagnostic only.
   This is the rule the retracted E24–E27 track violated (+0.036…+0.061 inflation).
5. Never tune on the public leaderboard (3 submissions/day; final = 30% public +
   70% hidden). CV chooses; Kaggle only confirms.
6. Every experiment writes one row to a result table:
   `variant | base (311/339) | reference | CV mean±sd | worst-3 classes | delta | folds won | fold-safe? | verdict`.
   No row = the experiment does not count.
7. Archived notebooks (NB05, 07–15, 17, 19) are **not re-run**. Read their verdicts
   in `notebooks/arquivo/README.md` and `docs/plano_acima05.md` §6.

---

## 1. Phase 0 — make any measured gain attributable (~4 h, before everything else)

These are not score improvements; they are the conditions for believing one.

| # | Action | Why |
|---|---|---|
| 0.1 | Re-run NB02 top-to-bottom so §4.1 has an execution count and the output says 311; leave `train_nb02_339.csv` and its manifest untouched (SHA verified). | Code/prose/outputs currently contradict each other. |
| 0.2 | Add `assert X.shape[1]==311` to NB16/NB18 (and 339 to NB03/NB04/NB06), plus a PID-order assert. | Only NB03 guards its base today; a partial rerun could silently invalidate all 311 results. |
| 0.3 | Write `data/base_manifest.json` with shapes, column order and SHA for both bases and `train_nb01.csv`. | The 339/311 distinction is the main checkpoint risk. |
| 0.4 | Make NB01's `WGT` drop conditional (`if 'WGT' in df.columns`) and add a provenance note: teachers re-uploaded the data without the leaking weight. | NB01 currently crashes on the new raw files; the cleaning logic itself is correct. |
| 0.5 | Label every number in `relatorio.md` and NB03 by run ("original pre-regeneration" vs "24 Nov rerun") and fix the nine mismatches listed in the audit §2b. | Both runs are real; unlabelled they look like errors. |
| 0.6 | Put RETRACTED banners on `plano_acima05.md` §7 and §6 rows 84/89/93; fix the retraction table labels and the "all pairs ≤ 0" claim (LGB is +0.0004). | The log still reads like live results. |
| 0.7 | Attach the 339 base, manifest, `example_submission_10.csv`, figures and OOF caches to the checkpoint package. | They are gitignored; a fresh clone cannot reproduce sub07. |

**Gate:** do not start Phase 1 until 0.1–0.3 are done. Otherwise a measured delta
cannot be attributed to the experiment rather than to a base mix-up.

---

## 2. Phase 1 — data track (priority; run in this order)

All items use the 311 base unless D1 decides otherwise. Screens on NB18; confirm
only what passes the bar.

### D1 — Resolve the base question first (decision, not a micro-gain)
Retrain the **exact sub07 3-family ordinal recipe on 311**, same folds, and compare
with 339 on identical folds and identical `FAIXA_MINIMA`/`IDADE_MINIMA`
(verified identical across bases). Cost ≈2 h (the search result must be cached
first, or ≈1.5–2.5 h per run).

- The +0.0066 that motivated dropping 28 columns was measured on a **single XGB**;
  it was never transferred to the ordinal ensemble.
- NB18's S1 = 0.4998 is a 311 *holdout screen*, not comparable to 0.5089 CV on 339.
- **Decision:** if 311 ≥ 339 − 0.004, adopt 311 and re-freeze all downstream
  artefacts; otherwise keep 339 and state explicitly: "the 28 columns were noise
  for XGB, not for the ordinal ensemble; sub07 remains the best observed recipe."
- This is the question most likely to be asked at the checkpoint. Do it first.

### D2 — Disentangle `IDADE_MINIMA` and `FAIXA_MINIMA` (cheap, high value)
They are 0.98-correlated; the pair adds ≈+0.0079, but no single-feature ablation
exists. Run three 5-fold XGB-311 variants: both / only `IDADE_MINIMA` / only
`FAIXA_MINIMA` / neither. Cost ≈1 h. Outcome: drop a redundant feature or keep
both with a measured justification. Never remove `FAIXA_MINIMA` itself from the
post-hoc floor rule without checking the 4 rows where it exceeds the true class.

### D3 — Correct the N/A count and add per-domain counts (A3/F2)
`N_NAO_APLICAVEL` currently counts `-1` in 177 ordinal columns only — it ignores
numeric `-1` (≈14.4/row), nominal NA one-hots (≈8.3/row) and `-3` (≈0.3/row),
and correlates only 0.404 with the full count. Build:

- `N_NAO_APLICAVEL_FULL` = all NA markers per row (no fitting → fold-safe by construction);
- per-domain N/A counts using `dicionario_variaveis.csv` (work / reproduction / other);
- keep the original feature for continuity, compare the three variants.

Expected 0/+0.004, cost ≈2 h. Also document the exact definition in the report —
this is a correctness fix as much as a gain attempt.

### D4 — Fold-safe stratified imputation + missingness flags (A4)
Median imputation by routing stratum (`MAINSTAT`, age-gate flags), with a flag
per imputed column, fitted **inside each training fold**. Compare against the
current sentinel policy on XGB and on the linear members. Expected +0.000/+0.005,
cost ≈0.5 d. **Highest leak risk in the plan**: any pre-CV statistic recreates
the retracted selection channel. If the fold-safe version shows no gain, record
"sentinels chosen; imputation tested and rejected" — that closes a known gap.

### D5 — `O_ANSWERED` / `IDADE_MAXIMA` upper bound (F4)
Official gate: the O block is asked only up to 55 and is mostly female. Add as a
feature (never a hard veto): `O_ANSWERED` ⇒ class ≤ 11, combine with `SEX`.
Expected +0.003/+0.012, cost ≈1 h. Fold-safe (rule from the questionnaire, no fit).

### D6 — Tobacco constructs (F3)
`SMOKER_STATUS` from `SK2_ESTADO`/`IN45_ESTADO` (never/former/current), intensity
from `SK2` with sentinel → 0 + flag, onset from `IN45`. Audit per-class means
first. Expected +0.002/+0.006, cost ≈2 h.

### D7 — Binary encoding of the 22 nominals (A5)
Replace 171 one-hots with 3–8 bits per variable (`category_encoders` via conda,
never pip). Aligned with the −28-column dilution lesson. Expected 0/+0.004,
cost 0.5–1 d. Only start if D3 shows compression itself helps.

### D8 — Quantile companion features (A6)
`KBinsDiscretizer(strategy='quantile')` on top continuous variables (`IN15`,
count features, `N_DOENCAS`), fit per fold; aimed at the linear members.
Expected 0/+0.003, cost ≈0.5 d.

### D9 — Anomaly scores as features (A8)
LOF / IsolationForest / Tukey score fitted per fold, added as a feature to one
member. **Never remove rows** — that is the retracted quarantine channel.
Expected 0/+0.002, cost ≈1 h.

### D10 — Pre-registered composite (the legitimate alternative to lowering the bar)

Do **not** relax the +0.010 / 5-of-5 bar for individual variants: σ is 0.008–0.012,
so a +0.003 "gain" is noise, and the holdout has already been mined ~30 times
(max under the null ≈+0.02). Lowering the bar would mostly buy false positives.

The sound version of "several small gains add up" is to change the **unit of
testing**, not the threshold:

1. Pre-declare **one** composite of 2–3 theory-driven, stateless features — e.g.
   `N_NAO_APLICAVEL_FULL` + per-domain counts (D3), `O_ANSWERED` upper bound (D5),
   and dropping a redundant feature if D2 proves it — **before** looking at any
   confirmatory 5-fold result.
2. Test the composite as a **single hypothesis** on the same folds. Apply the
   same +0.010 / 5-of-5 gate to the bundle, not to its ingredients.
3. Use each component's holdout screen only to decide whether to spend the 5-fold
   on the composite — never to select ingredients after the fact.
4. If the composite fails, freeze sub07. Iterating ingredients after seeing the
   score is selection on noise and recreates the retracted channel.

Evidence for caution: C6 kitchen sink +0.0087 lost to best single T10 +0.0210
(combinations closed); C3/C4 shrank from +0.024/+0.022 on the holdout to
+0.011/+0.010 in 5-fold; S2 +0.0040 and S1b −0.005 both failed to stack on sub7.
The one precedent for a composite working is E12 (0.5037), later superseded by
sub07 — so this is a low-probability bet, not a reliable route past the ceiling.

### Data items explicitly excluded (already measured or blocked)
KMeans distances (T18 −0.0009), PCA reconstruction proxy (T18b +0.0036, below
bar; autoencoder never trained), refusenik removal (T1 −0.0017), impossible-row
cleanup (rejected), manual low-order interactions (F4v2 −0.004), variance filter
(adopted as hygiene, no score claim), external PORDATA/INE joins (no row key),
SMOTE/BRF/EasyEnsemble (BRF 0.4302), feature selection by gain/MI (T4 −0.0037,
T8 −0.0012), prior distribution matching (a=0), reinstating `WGT`.

---

## 3. Phase 2 — model track (only on the base D1 selects)

### M1 — Honest 5-fold TabPFN blend (A2 / T17b) — best remaining bet
Holdout: T17 = 0.4805 (+0.0105), T17b = 0.4833 (+0.0133); S2 (sub7 + TabPFN) =
0.5037, only +0.0040 over S1 and below the bar. Run a 5-fold with a **pre-declared
blend weight 0.5** on the same folds, report with the multiple-testing caveat.
Cost ≈1.7 h (license already accepted; `TABPFN_TOKEN` must be passed explicitly to
`conda run`). Adopt only if ≥ +0.010 with 5/5 on the same base.

### M2 — Pairwise-15 nested into the ordinal recipe (shortlist #1)
P1 = +0.0077 on flat XGB (4/5), but S1b on the ordinal recipe = **−0.005**. The
pair list was screened on the NB18 holdout, so it must be selected inside each
training fold or pre-declared before the run. Expected +0.003…+0.008, cost 3–5 h.
Run only if D1 adopts 311 (where the effect was measured).

### M3 — Fold-safe target-mean + pairwise (C3, shortlist #2)
Holdout +0.0239, but selection optimism is large; individual target-mean alone
was ≤+0.005. Recompute the encoding strictly inside each fold. Cost 3–5 h.

### M4 — Seed/row-bagging finalizer (M4+)
≥10 seeds × 80% row bootstrap; expected +0.001…+0.004, cost +3–6 h. Low value;
only after M1–M3 are settled.

### M5 — Ranker member for the regressor slot (shortlist #4)
`LGBMRanker(objective='lambdarank')`, fold-fit score→class mapping; diversity bet
only, expected +0…+0.004, cost 1–2 h. Lowest priority.

### Model items excluded
Metastack E12 (0.5037, superseded), threshold tuning M1/M2 nested-negative,
monotone constraints, confusion-matrix correction, per-class cost matrices,
calibration (ECE improves, F1 does not), voting/bagging T15 (−0.005), self-training
(neutral), DES gating (negative), symbolic search (closed), custom losses
(RPS +0.0016, 3/5), CORAL/`mord` (stale, pip-only), EBM/TabICL (pip-only),
OvR + calibrated priors (≈0.02 below F&H), ADABORD.

---

## 4. Stop rules

- A variant is adopted only if: screen ≥ +0.010 **and** 5-fold ≥ +0.010 with 5/5
  folds **and** it beats sub07 on the same base/folds **and** it is fold-safe.
- If nothing passes, freeze sub07 and present the honest ceiling. A negative
  result with a clean protocol is a valid checkpoint outcome.
- The 0.62 external claim is unverifiable (public score, no code). Do not use it
  as a target; do not spend checkpoint time auditing it.
- Public leaderboard submissions are reserved for confirming a CV-chosen
  candidate, at most 3/day, never for selection.

---

## 5. Schedule around the checkpoint

| When | Work | Budget |
|---|---|---|
| 29 Nov (today) | Phase 0 (0.1–0.7) | ~4 h |
| 29–30 Nov | D1 base decision; D2 and D3 screens | ~4 h |
| 1 Dec | D4/D5 screens → 5-fold only for those over the bar; document verdicts | ~4 h |
| 2–3 Dec | M1 5-fold if time; freeze report; attach artefacts | ~2 h + report review |
| After checkpoint | D6–D9, M2–M5, optional efficiency refactors | 2–3 days |

If time is tight, the highest-value subset is **0.1–0.3 → D1 → D2 → D3 → D5**.
D4 is valuable for the report (closes the imputation gap) but riskier to execute
correctly under deadline. M1 is the only model item worth rushing. D10 is a
cheap add-on *after* D2/D3/D5 give their verdicts, and must be pre-declared
before the confirmatory run.

---

## 6. Efficiency refactors (after the checkpoint; no score effect)

- Cache NB03's `RandomizedSearchCV` result to JSON and load it on rerun (saves ≈46 min).
- Load `sub07_oof.npz['proba_xgb']` in NB04 instead of refitting the 5-seed ordinal OOF.
- Let NB18 T17 reuse the `nb18_tabpfn_proba.npz` written by S2 (saves ≈20 min).
- Replace NB18's 10 pairwise loops and 27 CSV-merge blocks with helpers.
- `data/` holds ≈185 MB / 141 files; ~36 MB are archived/retracted caches. Keep
  them as evidence but add a manifest marking frozen vs deletable.

---

## 7. Sources used for this plan

- `docs/auditoria_eficiencia_checkpoint.md` — verified defects and checkpoint risks.
- `docs/mapa_aplicavel.md` §1–§3 — items A2–A9 with specs, expected gains, costs.
- `docs/pesquisa_quebra_platamar.md` §9–§10 — ranked model shortlist and the
  "do not bother" list.
- `docs/plano_acima05.md` §2 (F1–F6), §6 (experiment log), §7 (retracted decomposition).
- `docs/contributos_ramo_rui-1.md` §5 — what must not be cited.
- `notebooks/arquivo/README.md` — frozen/retracted notebook verdicts.

---

## 8. Execution log (29 Nov 2026)

**Phase 0 — completed and verified.**

- 0.1 NB02 re-executed top-to-bottom with `--ExecutePreprocessor.timeout=3600`
  (the first attempt at 1200 s timed out in the ablation cell; no files were
  damaged). §4.1 now has `execution_count=6` and prints `28 cols -> 305 cols`;
  the ablation reads 409/305/309/311 with F1 0.4625/0.4710/0.4691/0.4722;
  the final cell prints `(10962, 312)` / `(3655, 311)`. Both derived CSVs are
  **byte-identical** to the pre-run backup (SHA `73794a1d…` / `8dcbf018…`).
  Benchmark: HGB 5-fold CV takes 417 s with `n_jobs=-1` vs 1510 s with
  `n_jobs=1`, identical F1 — the box is 4-core, so oversubscription matters.
- 0.2 Guards added: NB03 RowId sequence; NB04 now reads the 339 base and
  asserts `PE7`; NB06 row-count/uniqueness; NB16/NB18 assert 313 columns (311
  features + PID + target).
- 0.3 `data/base_manifest.json` generated with rows, ordered columns and
  SHA-256 for the 8 raw/derived CSVs.
- 0.4 NB01's `WGT` drop is conditional, with a note on the raw re-upload.
- 0.5/0.6 `relatorio.md` run labels + corrected retraction table;
  `plano_acima05.md` RETRACTED banners and caveat. `git diff --check` clean.
- 0.7 `checkpoint/` created (gitignored): 59 files / 122 MB including both
  bases, both manifests, OOF caches, delivered sub07 and report figures;
  `SHA256SUMS.txt` verifies clean.
- NB02's markdown and the report's ablation section were updated with the
  refreshed 311 chain; the old 339 chain is kept as labelled historical run.

**Experiments.**

- **D1 (`notebooks/exp/d1_base311.py`, ~1 h):** 311 three-family = **0.5063**,
  339 reference from `sub07_oof.npz` = **0.5087**, delta **−0.0024** — inside
  the ±0.004 noise band. Per-family on 311: XGB 0.5026, LGBM 0.5085, HGB
  0.4984. Verdict: the 28 PE/PN/SS/MH columns do **not** help the ordinal
  ensemble; there is no evidence to keep them for new experiments. Keep the
  delivered sub07 on 339 (it is the validated submission) and use 311 as the
  base for all further work. Cache: `data/exp_d1_probas311.npz`,
  `data/exp_d1_base311.json`.
- **D2/D3 (`notebooks/exp/d2_d3_screen.py`, ~4 min):** T0 baseline 0.4700.
  Removing both age features −0.0030, only `IDADE_MINIMA` −0.0030, only
  `FAIXA_MINIMA` −0.0055. Adding the full N/A count (mean 52.9 → 75.0,
  corr 0.961) = 0.4732 (**+0.0032**), replacing the old count = 0.4620.
  **No variant passes the +0.010 bar.** Verdict: keep both age features and
  keep the current `N_NAO_APLICAVEL`; D3 is below the noise-level gate and
  goes to the archive, not to the model.
- **Evolutionary/swarm attempts (`notebooks/exp/evo_search.py`, ~8 min):**
  GA over 9 feature blocks (fitness on an inner 80/20 split of the training
  portion, single holdout evaluation) selected `age/estado/geo/healthuse/
  clinical` and scored +0.0092 over its own holdout baseline — **0.0008 below
  the bar**. PSO over the 3-family blend weights + threshold gave weights
  (0.056, 0.687, 0.256), threshold 0.3924, **+0.0014** on the holdout.
  A single 5-fold confirmation of the GA candidate (`ga_confirm.py`) gave
  **0.4763 vs 0.4781 (−0.0018, 1/5 folds)**: the holdout gain was noise.
  Neither is adopted. Cache: `data/exp_evo_search.json`,
  `data/exp_ga_confirm.json`. This is a clean negative result and a concrete
  demonstration of why the +0.010 bar exists.
- **SA / DE (`notebooks/exp/sa_de_search.py`, ~5 min):** simulated annealing
  over 14 finer feature blocks chose to drop `age_floor/estado/alcohol/geo/
  other_in`; holdout **0.4466 vs 0.4715 (−0.0249)** — dropping the age floor
  hurts, consistent with D2. Differential evolution over a 3-family blend
  with 16 learned class biases reached inner 0.5281 but holdout **0.4971 vs
  0.5004 (−0.0033)**: a textbook inner-split overfit. Neither adopted. Cache:
  `data/exp_sa_de.json`.
- **D4/D5/D10 (`notebooks/exp/d4_d5_screen.py`, ~2 min):** T0 0.4700.
  Fold-safe stratified imputation (11 293 values, 2 667 rows flagged) 0.4671
  (−0.0029); `O_ANSWERED` (13.6% answered) 0.4641 (−0.0059); pre-declared
  composite 0.4658 (−0.0042). All below the bar → keep sentinels and the
  current feature set. Cache: `data/exp_d4_d5_screen.json`.
- **Two-view blend (`notebooks/exp/two_view_blend.py`, seconds):** averaging
  the frozen 339 and 311 ordinal OOFs at 0.5 gives 0.5073 — between the two
  views (0.5087 / 0.5063), delta −0.0014 vs 339. No variance-reduction gain.
- **M1 (`notebooks/exp/m1_tabpfn5fold.py`, ~1.5 h):** honest 5-fold TabPFN on
  the 311 base, blend weight 0.5 and threshold 0.40 pre-declared. TabPFN alone
  0.4936; **blend 0.5125 vs 311 reference 0.5063 = +0.0062, 4/5 folds**.
  This is the only positive 5-fold delta of the session and it also exceeds
  the 339 reference (0.5087) by +0.0038. It is **below the pre-declared
  +0.010 bar**, so under our own rule it is a recorded tendency, not an
  adoption. Cache: `data/exp_m1_tabpfn_proba.npz`, `data/exp_m1_tabpfn5fold.json`.
  The pre-declared companion **M1b on the 339 base** (`m1b_tabpfn339.py`,
  ~1.6 h) gave TabPFN alone 0.4960 and **blend 0.5143 vs reference 0.5087 =
  +0.0056, 5/5 folds**. Per-fold deltas vs the 339 reference: +0.0055,
  +0.0064, +0.0094, +0.0034, +0.0026 — positive in every fold, so the signal
  is consistent across both bases, but both deltas are below +0.010.
  **Decision: do not adopt.** Relaxing the bar after seeing the result would
  be exactly the post-hoc selection this protocol exists to prevent. Both
  candidates are recorded as the best honest tendencies of the session and
  are the first thing to re-test with a pre-registered bar for the next
  iteration. Cache: `data/exp_m1b_tabpfn_proba.npz`,
  `data/exp_m1b_tabpfn339.json`.

- **T/M/O (`notebooks/exp/tmo_features.py`, `notebooks/exp/tmo_screen.py`, ~20 min):** pré-registo em §9, antes de correr. Ecrã NB18 (T0 0,4700): T +0,0116 e M +0,0102 passam a barra; O +0,0089 e o composto C −0,0040 falham. Confirmação 5-fold só dos passantes, com a mesma XGB 500/6/0,05: baseline 311 0,4782; T 0,4806 (**+0,0025, 4/5**); M 0,4798 (**+0,0017, 3/5**). **Nenhuma adotada** — o ganho do ecrã não sobrevive ao 5-fold, mais um caso de otimismo de seleção. Correção factual incorporada: `IN45` é a idade de abandono do tabaco, não de início (`IN47`); derivar o estado de `SK2_ESTADO`/`IN45_ESTADO` classificaria mal 236 fumadores ocasionais, pelo que `SMOKER_STATUS` vem de `IN43`. Blocos **não** incorporados no NB02 nem nas bases 311/339; sub07 inalterada. Caches: `data/exp_tmo_screen.json`, `data/exp_tmo_confirm.json`.

- **A/B RL (`notebooks/Notebook_20_RL.ipynb`, ~24 min):** pré-registo em §10. **A** (bandit UCB1 sobre 9 blocos, 60 puxões, recompensa no split interno 80/20 com `seed=43`, XGB rápido 200/5/0,08): melhor subconjunto `geo+healthuse+clinical`, recompensa interna 0,4725; ecrã NB18 0,4827 vs 0,4734 = **+0,0093**, 0,0007 abaixo da barra — 5-fold não gasto. **B** (bandit contextual, 5 ações, recompensa `1/n_classe`, `LogisticRegression` sobre OOF interno, contra a regra fixa argmax/mediana/piso): ecrã 0,4740 vs 0,4766 = **−0,0026** — 5-fold aninhado não gasto. **Nada adotado**; sub07 congelada, sem submissões. Caches `data/exp_rl_a.json`, `data/exp_rl_b.json`, `data/exp_rl_b_holdout.npz`. Nota: o ecrã do A usa XGB rápido, não a config 500/6/0,05 dos ecrãs anteriores — 0,4734 não é comparável com 0,4700. Avisos do LGBM sobre nomes de features são inofensivos (matrizes numpy).

- **HSPSO-FS (`notebooks/exp/hspso_fs.py`, ~2 h de campanha + 27 s de ecrã):** pré-registo em §11, antes de correr. Port fiel da replicação (`MaskFitness`, `_hj_fs_sweep`, `run_hspso_fs`) com `D=311`, fitness `θ(1−MacroF1)+(1−θ)k/311` no split interno 80/20 de `itr`, XGB rápido 200/5/0,08. Seis execuções (8 partículas × 12 iterações × 3 sementes; HJ a cada 4 iterações, 5 sondas): θ=0,9 deu k=152/166/150 e F1 interna 0,4828/0,4816/0,4746; θ=0,99 deu k=160/168/150 e 0,4921/0,4797/0,4745. Melhor por θ (fitness interna): θ=0,9 semente 0 e θ=0,99 semente 0. Ecrã NB18 (base 311 = 0,4734, mesmo XGB): θ=0,9 **0,4621 (−0,0114)**; θ=0,99 **0,4505 (−0,0230)**. Nenhum passa a barra; **5-fold não gasto, nada adotado**. O caso mais claro de otimismo de seleção da sessão: o candidato θ=0,99 tinha o maior ganho interno (+0,032 sobre 0,4600 das 311) e o pior holdout, uma reversão de 0,055 — o split interno de 1 754 linhas é pequeno demais para selecionar 311 bits com ~220 máscaras. θ=0,9 também não produziu subconjuntos pequenos (k≈150): a inicialização uniforme e os flips de um bit do HJ mantêm k perto de metade. Divulgação de custo: 1 135 fits XGB nas 6 execuções (203/205/175/188/184/180), 208–238 avaliações de máscara por execução. Caches: `data/exp_hspso_fs_theta{0.9,0.99}_seed{0,1,2}.json`, `data/exp_hspso_fs_screen.json`; nenhuma alteração à base ou às notebooks congeladas.

---

## 9. Pré-registo dos blocos T/M/O (30 nov 2026, antes de qualquer execução)

Base: **311** (`data/train_nb02.csv`); a base 339 e a sub07 ficam congeladas.
Hipóteses pré-declaradas: **H_T**, **H_M**, **H_O**, **H_C** (composto). Barra de
+0,010 no holdout NB18; só quem passa gasta um 5-fold. Adoção exige +0,010 no
holdout **e** +0,010 em 5-fold **e** 5/5 folds; 4/5 é tendência registada.
Sem feedback do leaderboard. Nenhuma estatística do teste ou do alvo é usada
para construir as colunas — os blocos são determinísticos linha a linha.

**T — tabaco (5 colunas).** `SMOKER_STATUS`: 0 nunca, 1 ex-fumador, 2 ocasional
ou diário, −1 recusa; derivado de `IN43` (0/1/2/3, −2→−1). Correção ao D6:
`IN45` é a idade em que **deixou** de fumar (T7.2) e `IN47` é o início; a
derivação por `SK2_ESTADO`/`IN45_ESTADO` classificaria mal os 236 fumadores
ocasionais. `SK2_VAL` = `max(SK2, 0)` com `SK2_ANS` (há 236 zeros legítimos),
`IN45_VAL` = `max(IN45, 0)` com `IN45_ANS`. Sentinela −1 preservado nas
colunas de valor antes do `max`.

**M — contagens de N/A por domínio (4 colunas).** Definição M2: soma, por
linha, de (i) `−1` nas colunas inteiras cujo código base pertence ao domínio,
(ii) `−3` em `HA1A`…`HA1G` no domínio da saúde, (iii) 1 nos dummies
`*_Não aplicável` do domínio. Domínios por `Contexto` de
`data/resumo_variaveis.csv` (versionado): WORK = `Escolaridade e trabalho`;
REPRO = `Saúde reprodutiva`; HEALTH = `Estado de saúde e doenças crónicas`,
`Limitações físicas e sensoriais`, `Autonomia no dia a dia`, `Dor e saúde
mental`, `Utilização de cuidados de saúde`, `Necessidades de saúde não
satisfeitas`, `Medidas corporais`; OTHER = os restantes. Conjuntos de colunas
derivados uma vez do treino e reutilizados; `PID`, alvo, `N_NAO_APLICAVEL`,
`IMC` e os `−1` numéricos de missing excluídos. Variante primária H_M:
**substituir** `N_NAO_APLICAVEL` pelas quatro contagens. A variante aditiva
(manter a original) é apenas descritiva, não é uma hipótese separada.

**O — outliers (9 colunas).** A base 311 não contém `PE7` (removido no §4.1),
logo só entram `IN55`, `IN56`, `IN57`, `IN59`. Para cada uma: valor limitado
a **1000 €** e flag `F_HIGH_*` quando o valor válido excede 1000; `−1`
(introduzido pelo `fillna` do NB02) fica intacto e não conta como alto.
`N_HIGH` = soma dos quatro flags. 1000 € é uma constante de plausibilidade
pré-registada, **não** um máximo do questionário — o campo é de 4 dígitos,
9998/9999 são reservados, e um cap em 9997 € não alteraria nenhum valor
atual. O teste histórico de clipping global (p0,5/p99,5, não fold-safe) deu
−0,0007; não é uma estimativa limpa.

**C — composto pré-declarado.** `X − N_NAO_APLICAVEL + T + M(4) + O`, testado
como **uma única hipótese** com a mesma barra. Nenhum ingrediente pode ser
escolhido depois de ver o resultado (regra D10, §130–148).

Implementação: `notebooks/exp/tmo_features.py` (construtores puros) e
`notebooks/exp/tmo_screen.py` (ecrã + confirmação). Resultados em
`data/exp_tmo_screen.json` e `data/exp_tmo_confirm.json`; cada linha segue o
formato de 9 colunas do §0.6.

---

## 10. Pré-registo das experiências RL (30 nov 2026, antes de qualquer execução)

Pedido dos docentes: tentar *reinforcement learning*. Num problema supervisionado
com rótulos fixos não há ambiente com o qual o agente interaja; usar o
leaderboard público como recompensa é proibido (D4). As duas formulações
abaixo são as únicas traduções honestas. Notebook: `notebooks/Notebook_20_RL.ipynb`
(kernel `daa`, executar de `notebooks/`). Barra pré-declarada: +0,010 no ecrã e
+0,010 em 5-fold com 5/5 folds; 4/5 é tendência. Nada é adotado sem estes
critérios; sub07 fica congelada se nenhum passar.

**A — bandit UCB1 sobre blocos de features.** Braços = os 9 blocos de
`notebooks/exp/evo_search.py` (`age`, `counts`, `estado`, `diet`, `alcohol`,
`tobacco`, `geo`, `healthuse`, `clinical`); estado = subconjunto atual de blocos
mantidos; ação = adicionar/remover um bloco. Recompensa = Macro-F1 num split
interno 80/20 da porção de treino (`seed=43`, o mesmo de `evo_search.py`), com
XGB rápido 200/5/0,08. Orçamento: 60 puxões. Melhor subconjunto é avaliado
**uma vez** no holdout NB18 (8 769/2 193) e só depois vai a 5-fold se passar
a barra. Isto é um substituto do GA (que deu +0,0092 no ecrã e −0,0018 em
5-fold), não um novo espaço de pesquisa.

**B — bandit contextual para decisão por linha.** Ações pré-declaradas:
argmax de cada uma das três famílias (XGB/LGBM/HGB), mediana das três, e
mediana com piso `FAIXA_MINIMA`. Contexto por linha (7 valores): `max(p)`,
margem top1−top2, entropia, e as três probabilidades máximas por família.
Recompensa: acerto ponderado por `1/n_classe`, para aproximar Macro-F1 em vez
de accuracy. Política: `LogisticRegression` multinomial sobre o contexto para
prever a melhor ação, com pesos iguais à melhor recompensa da linha.
**Fold-safe:** a política é ajustada apenas com OOF *interno* da porção de
treino; é proibido usar o OOF global de `exp_d1_probas311.npz` ou
`sub07_oof.npz` para a treinar. Ecrã: OOF interno em `itr`, modelo final
ajustado em `itr`, avaliação única em `ite`. Confirmação 5-fold aninhada
(OOF interno dentro de cada fold externo) só se o ecrã passar a barra.
Famílias rápidas com uma semente (42) e `predict_proba` multiclasse (não as
15 perguntas binárias de Frank & Hall) para tornar o aninhado viável; se algo
passar, a receita ordinal completa da sub07 terá de ser confirmada antes de
adoção.

Saídas: `data/exp_rl_a.json`, `data/exp_rl_b.json`, caches `data/exp_rl_*.npz`,
e tabela de resultados no formato de 9 colunas do §0.6. Sem submissões e sem
qualquer consulta ao leaderboard.

---

## 11. Pré-registo da transferência HSPSO-FS (1 dez 2026, antes de qualquer execução)

**Origem.** Yao et al., *Sci Rep* 14:24928 (2024), HSPSO-FS; replicação em
`/home/rui/Documents/MIA-1/CIN/artigo/replication/replication_hspso.ipynb`
(`MaskFitness`, `_hj_fs_sweep`, `run_hspso_fs`). O artigo aplica PSO binário com
quatro mecanismos — DAIW não linear, aprendizagem reversa, mutação de Cauchy e
Hook–Jeeves — a 279 features do UCI Arrhythmia, com SVM e fitness
`θ(1−accuracy)+(1−θ)k/N`. Resultado publicado: 6 features, 0,802 de accuracy
(binário normal/abnormal). Não é comparável com a nossa tarefa (16 classes,
Macro-F1, 311 features, 10 962 linhas); o que se transfere é o **algoritmo**, não
o número.

**Hipótese.** O HSPSO-FS escolhe um subconjunto de features que, com o mesmo
classificador, supera as 311 features em ≥ +0,010 Macro-F1 no holdout NB18
(8 769/2 193) e em ≥ +0,010 com 5/5 folds na CV de 5 folds. Qualquer resultado
abaixo disso é negativo e não altera a pipeline.

**Espaço.** 311 bits individuais, um por feature de `data/train_nb02.csv`
(exclui `PID` e `AGE_RANGE`); `D=311`. Máscara = `pos > 0,5`; piso `k>=3`
(igual à replicação). Não se usam blocos nem temas.

**Fitness.** `θ(1−MacroF1)+(1−θ)·k/311`, calculada **apenas** no split interno
80/20 de `itr` (`train_test_split(..., test_size=0.2, random_state=43,
stratify=y[itr])`, 7 015/1 754). Classificador: XGB rápido 200/5/0,08,
`subsample=0,8`, `colsample_bytree=0,7`, `reg_lambda=1,0`, `tree_method=hist`,
pesos `balanced`, `n_jobs=2`. θ ∈ {0,9; 0,99}, os dois valores da replicação;
ambos são pré-declarados e nenhum é escolhido depois de ver o holdout.

**Orçamento.** 8 partículas × 12 iterações × 3 sementes por θ (0, 1, 2), num
total de 6 execuções. Hook–Jeeves a cada 4 iterações, 5 features sondadas por
chamada (±δ), δ inicial 0,5 e metade em falha; DAIW `WMIN=0,4`, `WMAX=0,8`,
`B=0,5`; `C1=C2=1,5`; mutação de Cauchy com taxa 0,2 e escala 0,3; velocidade
limitada a [−1, 1]. É uma redução deliberada face ao artigo (20 partículas ×
100 iterações × 20 execuções) por custo: mediram-se 4,4/7,1/18,5 s por fit
(`n_jobs=1`, k=43/100/311) e 3,9/4,4/11,7 s (`n_jobs=2`). O valor de 49 308 s
que apareceu num primeiro benchmark era tempo de parede a atravessar o reboot
da máquina, não CPU. Contam-se e reportam-se os **fits reais** e as avaliações
de máscara, incluindo Hook–Jeeves; o custo escondido do HJ é um dos achados da
replicação.

**Ecrã.** Por θ, escolhe-se **um** candidato: a máscara de melhor fitness
interna entre as 3 sementes. Só esse candidato é avaliado no holdout, uma vez,
com o mesmo XGB rápido ajustado em `itr`; a referência são as 311 features no
mesmo split e com a mesma configuração (0,4734 nas experiências anteriores).
Dois candidatos no total (θ=0,9 e θ=0,99). Barra: +0,010.

**Confirmação.** Só um candidato com Δ ≥ +0,010 gasta 5-fold:
`StratifiedKFold(5, shuffle=True, random_state=42)` sobre as 10 962 linhas,
mesmo XGB rápido, mesmas folds de sempre. Adoção exige Δ ≥ +0,010 e 5/5 folds;
4/5 é tendência, nunca adoção. Se nada passar, sub07 fica congelada e o
resultado entra no relatório como negativo.

**Nota sobre o viés do fitness.** Com θ=0,9 o termo de esparsidade vale até 0,1,
o que equivale a ~0,11 de Macro-F1 entre 311 e 3 features; o ótimo pode ser um
subconjunto pequeno com F1 pior. θ=0,99 reduz essa pressão para ~0,011 e é a
hipótese mais próxima de «bater o teto». Os dois braços ficam registados para
que o resultado seja interpretável: se ambos falharem, não se pode atribuir a
falha apenas ao otimizador.

**Saídas.** `data/exp_hspso_fs_theta{θ}_seed{s}.json` (uma por execução, com
máscara, histórico, fits e tempo) e `data/exp_hspso_fs_screen.json` (ecrã e
confirmação). Sem submissões, sem leaderboard, sem alterações à base ou às
notebooks congeladas.

**Executado (1 dez 2026).** As 6 execuções e o ecrã correram como pré-registado.
Nenhum dos dois candidatos passou a barra: θ=0,9 deu −0,0114 e θ=0,99 deu
−0,0230 no holdout; o 5-fold não foi gasto e nada foi adotado. Detalhe e lição
em §8.

## 12. Pré-registo do filtro de correlação 0,90 e da remoção dos impossíveis (11 dez 2026, antes de qualquer execução)

**Origem.** Pedido explícito: aplicar um filtro de correlação entre features a
90 % e remover as linhas impossíveis. Nenhum dos dois foi testado como
intervenção. A correlação só foi usada de forma descritiva (NB01 §8.1: Spearman
com o alvo, boxplots e heatmap entre as numéricas); o NB02 remove apenas
quase-constantes (≥99 % modal) e duplicadas exatas (409→333), e o §4.1 remove 28
colunas por blocos ruidosos, não por correlação. As linhas impossíveis foram
auditadas e rejeitadas para treino (`plano_modelacao.md:193`), com um teste
global de 0,4608 contra 0,4650.

**Hipótese.** O subconjunto filtrado a |r| ≥ 0,90 supera as 311 features em
≥ +0,010 Macro-F1 no holdout NB18, e a remoção das 7 linhas não piora além do
ruído. Qualquer braço abaixo de +0,010 é negativo e não altera a pipeline; o
braço vencedor teria ainda de passar 5/5 folds.

**Filtro.** Pearson |r| sobre as colunas codificadas, calculado **uma vez em
todas as linhas, antes do split** e sem usar o alvo. Pares por ordem decrescente;
de cada par ainda não tocado acima do limiar sai a coluna com menos respostas
reais (mais sentinelas negativos); no empate sai a de maior índice. Sem VIF e sem
limiar escolhido depois de ver o holdout. Diagnóstico com esta regra: 54 pares e
28 colunas removidas a 0,90 (283 mantidas); 28 pares a 0,95. Inclui o par
`MAINSTAT…` / `JOBSTAT_COD_Não aplicável`, que é complemento exato (r = −1) e que
a deteção de duplicadas exatas não apanha. No par `IDADE_MINIMA`/`FAIXA_MINIMA`
(r = 0,994) fica a primeira; o piso `FAIXA_MINIMA` de `decide()` é um artefacto
pós-previsão separado e não é afetado.

**Honestidade.** O filtro é pré-processamento não supervisionado: vê o X de todas
as linhas, incluindo o holdout, mas nunca o alvo. Não é o canal de leak
retratado (relabel/quarantine), que usava o rótulo; é transdutivo no sentido
estrito e pode tornar o delta ligeiramente otimista, por isso a adoção continua a
exigir o ecrã **e** 5/5 folds. A alternativa fold-safe existe e é uma linha de
código, mas o subconjunto é estável e o efeito esperado é ~0.

**Linhas impossíveis.** Os 7 `PID` de `data/impossiveis.json`, lista fixa
calculada uma vez no NB04, removidos **só da parte de treino** de cada fold; o
holdout fica intacto (1 dos 7 está lá) para que os deltas sejam comparáveis.
Removê-los também da avaliação seria filtrar as linhas pela idade declarada — o
mesmo canal que inflacionou a CV em +0,036–0,061. Qualquer ganho exige 5/5 folds.

**Braços e ecrã.** T0 (311, sem alteração), C90, R7, C90+R7. Mesmo XGB rápido do
`d4_d5_screen.py` (500/6/0,05, `subsample=0,8`, `colsample=0,8`,
`reg_lambda=1`, `tree_method=hist`, pesos balanced, seed 42), mesmas folds NB18
(8 769/2 193). Barra +0,010; 5-fold só para quem passar.

**Saídas.** `data/exp_corr90_rows.json`. Nada é escrito nas bases, nas notebooks
congeladas ou na sub07.

**Estado (11 dez 2026).** Registado e implementado em
`notebooks/exp/corr90_rows.py`; **não executado** por indicação do utilizador.
