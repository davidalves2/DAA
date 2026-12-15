# Experiment scripts (Phase 1+ of `docs/plano_melhorias.md`)

All scripts follow the fixed protocol: `StratifiedKFold(5, shuffle, seed=42)`,
Macro-F1, base declared explicitly, holdout screen with a pre-declared +0.010
bar before any adoption, and fold-safe fitting of anything used inside CV.
Run from the repo root with `conda run -n daa python <script>`. Results are
written to `data/exp_*.json` (gitignored) and copied into `checkpoint/`.

| Script | Question | Result | Verdict |
|---|---|---|---|
| `d1_base311.py` | Does the 28-column drop help the ordinal ensemble? | 311 = 0.5063, 339 = 0.5087, delta −0.0024 (noise) | No evidence the 28 columns help. Delivered sub07 stays on 339; new work uses 311. |
| `arquivo/d2_d3_screen.py` | Which age feature carries the gain? Does a fuller N/A count help? | D2 −0.0030 / −0.0030 / −0.0055; D3 +0.0032 | All below the bar; keep design as-is. |
| `evo_search.py` | Can a genetic algorithm find a better feature-block combination? Can PSO tune the 3-family blend? | GA +0.0092 on holdout (0.0008 below bar); PSO +0.0014 | Not adopted. GA was taken to 5-fold confirmation anyway. |
| `arquivo/ga_confirm.py` | Does the GA candidate survive 5 folds? | 0.4763 vs 0.4781, −0.0018, 1/5 folds | Negative — holdout gain was noise. |
| `sa_de_search.py` | Simulated annealing over features; differential evolution over a class-biased blend | SA −0.0249; DE −0.0033 (inner 0.5281 → holdout 0.4971) | Both negative; DE is a clear inner-split overfit. |
| `arquivo/d4_d5_screen.py` | Fold-safe imputation; `O_ANSWERED` upper-bound feature; pre-declared composite | −0.0029 / −0.0059 / −0.0042 | All below the bar. |
| `two_view_blend.py` | Does averaging the 339 and 311 OOF views help? | 0.5073 vs 0.5087 / 0.5063 | No gain; sits between the two views. |
| `m1_tabpfn5fold.py` | Honest 5-fold TabPFN blend at pre-declared weight 0.5 | 0.5125 vs 0.5063 (+0.0062), 4/5 folds | Only positive 5-fold delta; below the +0.010 bar → tendency, not adopted. |
| `m1b_tabpfn339.py` | Pre-declared companion on the 339 delivery base | 0.5143 vs 0.5087 (+0.0056), 5/5 folds | Consistent with M1 but below the +0.010 bar → recorded tendency, not adopted. |
| `arquivo/tmo_screen.py` (+ `tmo_features.py`) | T (corrected tobacco constructs), M (per-domain N/A counts), O (1000 € caps/flags) and pre-declared composite C | Holdout: T +0.0116, M +0.0102, O +0.0089, C −0.0040; 5-fold: T +0.0025 (4/5), M +0.0017 (3/5) | Not adopted — screen gains do not survive 5-fold; no pipeline/base change. Pre-registered in `docs/plano_melhorias.md` §9. |
| `Notebook_20_RL.ipynb` | A: UCB1 bandit over 9 feature blocks; B: contextual bandit over 5 per-row decisions | A +0.0093 (geo+healthuse+clinical, below +0.010 bar); B −0.0026 | Not adopted — no 5-fold spent; no pipeline/base change. Pre-registered in `docs/plano_melhorias.md` §10. Run from `notebooks/` (uses `../data`). |
| `arquivo/hspso_fs.py` | Can HSPSO-FS (four-mechanism PSO over 311 individual feature bits) beat the full 311 base? | 6 runs (θ 0.9/0.99 × 3 seeds), best inner 0.4921; holdout 0.4621 (−0.0114) and 0.4505 (−0.0230) vs 0.4734 | Not adopted — the +0.032 inner gain reversed by 0.055 on the holdout, the clearest selection overfit in the session; no 5-fold spent. Pre-registered in `docs/plano_melhorias.md` §11. |
| `arquivo/corr_profile.py` | Measure feature-target and feature-feature correlation before deciding (professor's request) | 54 pairs ≥ 0.90; 45 are routing artefacts (|r| < 0.90 among respondents); 9 real; 6 columns worth dropping | Decision in `docs/correlacoes.md`; figures `docs/fig_corr_*.png`. Descriptive only, no base change. |
| `arquivo/feat_v2_screen.py` | Do +170 row-wise features (block aggregates, milestone spread, products) or sentinels→NaN help? | T0 0.4705; V2 −0.0054; NaN −0.0069; V2+NaN −0.0085 | All below the bar. More features do not help this data/model. |
| `arquivo/class_weights_f1.py` | Can 16 per-class weights raise Macro-F1 over argmax? | in-sample +0.0048; nested **−0.0059** | Negative — the argmax rule is already at the empirical optimum; the in-sample gain was 16-parameter overfit. |
| `arquivo/ceiling_proof.py` | Is there headroom left in the 16-class task? | Adjacent-band AUC 0.771 mean (0.612–1.000), control 0.998; learning curve 0.417→0.471; 5-NN 0.253 | Diagnostic. Ceiling evidence in `docs/teto_desempenho.md`; 0.65 matches a ~10-class target. |
| `arquivo/treatment_panel.py` | C6 (6 redundant columns), R7 (7 impossible rows) and an IsolationForest removal sweep (k = 7…200) | T0 0.4705; C6 −0.0018; R7 +0.0074; **C6+R7 +0.0113 (passes)**; IF sweep −0.004…+0.003 | Only C6+R7 passed the screen → sent to 5-fold. |
| `arquivo/c6r7_confirm.py` | Does C6+R7 survive 5 folds? | seed 42: +0.0037, 3/5; seed 7: −0.0026, 2/5 | **Rejected.** The +0.0113 screen gain was noise. Nothing removed; base untouched. |
| `hpo_search.py` | 23 XGB configs (11 params) + 20 LGBM (10 params), 3-fold inner CV | best cv3 XGB 0.4630, LGBM 0.4624; near-baseline config 0.4619 | Search found nothing above noise. |
| `hpo_ordinal_check.py` | Do the tuned 16-class configs transfer to the 15-binary ordinal recipe? | current recipe 0.4923; top-3 holdout 0.4790 / 0.4910 / 0.4787 (best −0.0013) | Negative — inner ranking inverted on the holdout. Current recipe kept. |
| `arquivo/stack_ordinal.py` | Learn a meta-model on the 48 OOF probabilities instead of the equal average? | logreg −0.0164, HGB −0.0402 (nested) | Negative — stacking the 3 families overfits the OOF; the equal average stays. |
| `arquivo/feat_v2_colsample.py` | Is the +170-feature loss just a colsample artefact? | V2 cs0.53 −0.0107; depth 8 −0.0021 | Negative. The +170 features do not help even with matched columns per tree. |
| `arquivo/order_noise.py` | How much does training-row order alone move the holdout? | 0.4705 / 0.4772 / 0.4730 by order, 0.4788 by seed | **Noise is ±0.007**, not ±0.004. Every delta below ~0.010 is unresolvable on this holdout. |
| `arquivo/onehot_screen.py` | Does one-hot encoding every categorical (1133 features) beat ordinal coding? | T0 0.4705; OH 0.4698 / 0.4726 / 0.4703 | No. The ordinal coding loses no information for the trees. |
| `arquivo/soft_label_screen.py` + `arquivo/soft_label_control.py` | Does soft-label ordinal smoothing help? Is the gain just replication? | T0 0.4705; SOFT 0.4850; SOFT2 0.4872; replication control 0.4710 | Screen positive (+0.0167), replication ruled out. Sent to 5-fold. |
| `arquivo/soft_label_confirm.py` | Does soft-label smoothing survive 5 folds? | 0.4766 vs 0.4725, +0.0041, 3/5 | Rejected — another holdout mirage. |
| `arquivo/moe_screen.py` | Mixture of experts: gate + one expert per group of bands | MOE-A +0.0029/+0.0023; **MOE-B soft +0.0138**, hard +0.0103 | MOE-B passed the screen → 5-fold. |
| `arquivo/moe_confirm.py` | Does MOE-B survive 5 folds? | 0.4761 vs 0.4725, +0.0036, 4/5 | Rejected — real but ~+0.004, below the +0.010 bar. |
| `arquivo/pair_experts.py` | One binary specialist per adjacent pair, used when the flat top-2 are adjacent | +0.0075 (360 predictions changed); +0.0070 if uncertain only | Below the bar; no 5-fold spent. |
| `arquivo/coarse_and_catboost.py` | Direct 10-class model; CatBoost with native categoricals | 10 classes **0.6176** (< 0.641 by merging 16-class output); CatBoost abandoned after 60 min | Confirms 0.65 belongs to a coarser target. CatBoost not viable on 4 cores. |
| `arquivo/profile_dupes.py` | Do identical profiles on the strongest features share one band? | 10 features: 100% mixed; 20: 98%; 40: 78% (example: 3 people, bands 4/6/8); 100: no duplicates | Irreducible label noise for near-identical people; complements the adjacent-AUC proof. |
| `arquivo/coarsen_target.py` | What Macro-F1 does the frozen model get on a coarser label? | 16: 0.5044; 12: 0.6108; **10: 0.6408**; 8: 0.7632; 7: 0.7020; 5: 0.8328; exact 0.4995, ±1 band 0.8806 | Reproduces the 0.65/0.70 claims as coarser-target results, not 16-class results. |
| `arquivo/native_cat_lgbm.py` | LightGBM with native categorical splits on the 227 raw categoricals | 0.4660 / 0.4657 (−0.0045 / −0.0048), 27 s / 17 s | No better than ordinal coding. |
| `arquivo/native_cat_catboost.py` + `arquivo/native_cat_catboost2.py` | CatBoost with native categoricals (capped CTR settings) | 0.4435 (−0.027, 8 s); 0.4693 (−0.0012, 113 s); 0.4679 (−0.0026, 519 s) | At parity at best. The 60-min hang was `max_ctr_complexity=4`; with 1–2 it finishes in 2–9 min. |
| `data_treatment_complete.py` | Train/test drift, adversarial validation, routing-module indicators, first target-encoding test | drift max 0.052 (0 features > 0.10); **adversarial AUC 0.502**; MOD −0.0051; TE (in-sample) +0.0052 | No shift. Module indicators do not help. The TE test was not fold-safe for training rows → replaced by `target_encoding_oof.py`. |
| `target_encoding_oof.py` | Fold-safe target encoding (inner 5-fold) of the 22 raw nominals + 4 combos | Flat 16-class: 0.4812 vs 0.4729 (+0.0083, 4/5) — **passes the relaxed rule** | Adopted as a valid treatment; the ordinal view with TE (0.4930) does not improve the blend, so it is not in the submission. |
| `ordinal_te_oof.py` + `ordinal_te_test.py` | Ordinal XGB with fold-safe TE features (15 binary models + test predictions) | OOF 0.4930 | Weak view; rejected in all blends (≤0.5137, 3/5). |
| `final_blend_v2.py` | Blends with the TE view under a-priori weights | 0.5143 (ord+TabPFN 0.5, 5/5); 0.5137 (0.5/0.25/0.25, 3/5); 0.5121 (1/3, 3/5) | Only ordinal + TabPFN passes; sub12 keeps that blend. |
| `build_sub12.py` | Builds `submissions/sub12_ordinal_tabpfn.csv` | **Done: 3655 rows, OOF 0.5143 (+0.0056, 5/5)** | Guards on the OOF result and the official format. |
| `pair_experts_oof.py` | 5-fold OOF of the pairwise-specialist view (soft pair correction) | Flat 0.4736 → pair **0.4886 (+0.0150, 5/5)** standalone | Real gain over the flat model, but in the blend with sub12: 0.5140 (2/5), 0.5133 (2/5), 0.5113 (1/5), 0.5069 (0/5) — **rejected**. |
| `final_blend_v3.py` | Gates the pair view inside the blend under the relaxed rule | Best −0.0002, 2/5 | Fails; sub12 unchanged. |
| `t_view_oof.py` | 5-fold OOF of the T tobacco block on the 339 base | 0.4746 vs flat 0.4736, **1/5 folds** | On 311 it was +0.0025 (4/5); on 339 the tobacco signal is already covered. In the blend −0.0028 to −0.0048, 1/5 — **rejected**. |
| `features_20.py` | 20 curated engineered features (milestones, pregnancy, household, health burden, function, service use) | | Target-free, row-wise. See `docs/plano_melhorias.md` §17. |
| `feat20_screen.py` | Do the 20 features help the flat model on NB18? | T0 0.4705; +20 **0.4727 (+0.0022)** | Below the old bar; sent to the 5-fold gate. |
| `feat20_oof.py` | 5-fold gate of the 20 features | **+0.0025, 3/5** (−0.0037, +0.0073, −0.0004, +0.0038, +0.0053) | Fails the relaxed rule by one fold. |
| `ordinal_feat20_oof.py` | Ordinal XGB with the 20 features (OOF) | 0.5042 standalone; best blend 0.5158 (+0.0015, 3/5) | Not adopted; sub12 stays. |
| `final_blend_v4.py` | Gates the +20 views inside the blend | 0.5116–0.5158, 1–4/5 | No variant passes; documented. |
| `combo_screen.py` | 9 principled combinations of the 20 (+T/M/O) on NB18 | **top-12 +0.0061**; house+burden +0.0056; all20 +0.0022; +T combos negative | Top-2 sent to the 5-fold gate. |
| `combo_oof.py` | 5-fold gate of the two best combinations | **top-12 +0.0057, 5/5 → passes**; house+burden +0.0014, 3/5 | Top-12 adopted. |
| `ordinal_top12_oof.py` + `ordinal_top12_test.py` | Ordinal XGB with top-12 (OOF and test) | OOF 0.5030 | Feeds the blend. |
| `final_blend_v5.py` | Blends sub12 with the top-12 ordinal view | **1/3 each: 0.5171 (+0.0028, 4/5) → adopted**; 0.4/0.4/0.2: 0.5166 (4/5) | sub13. |
| `build_sub13.py` | Builds `submissions/sub13_ordinal_tabpfn_top12.csv` | **Done: 3655 rows, OOF 0.5171** | Guards on the OOF result and the format. |
| `nn_oof.py` | MLP as a fourth view: 351 standardised vs one-hot 1 140 | **0.4290** and 0.4113 (5-fold OOF) | ~0.09 below the ordinal ensemble; reported in `docs/relatorio.md` §4.7. |
| `nn_try2.py` | Replica of archived NB08 E13 and a stronger MLP | 0.4269 and 0.4283 | Confirms the negative result is not a class-weight artefact. |
| `final_blend_v6.py` | Does the MLP add to sub13? | 0.8/0.2: 0.5108 (−0.0063, 0/5); 0.7/0.3: 0.5088; 4 views: 0.5105 (0/5) | No; the NN is not in the delivery. |
| `nn_pl8.py` | PyTorch MLP in the PL8 design (funnel, Kaiming/Xavier, weighted CEL, Adam, mini-batches, early stopping) | **0.4212 OOF** (0.4225/0.4132/0.4152/0.4237/0.4202) | Below the sklearn MLP (0.4290); not adopted. |
| `xgb_convergence.py` | Where does the validation loss stop improving? 4 learning rates, early stopping up to 3,000 trees | lr 0.05: best at **267 trees**, val logloss 1.2148, holdout F1 **0.4823**; lr 0.01: 1,332 trees, 0.4773 | The 500-tree screen is ~1.9× past the plateau; 300 in the ordinal recipe is at it. |
| `tune_random.py` | RandomizedSearchCV for XGB (10 configs) and MLP (12 configs), inner 3-fold, one holdout evaluation | XGB **0.4755** holdout (CV 0.4704); MLP 0.4193 (CV 0.4199) | XGB +0.003 over the flat reference, within noise; MLP tuning does not close the gap. |
| `tune_random2.py` | Round 2: XGB with `gamma` and lr/n fixed on the plateau; MLP with `activation` + `lbfgs` arm | Pending | Runs after round 1. |
| `tune_gate.py` | 5-fold gate of the winners, default on the same 351 features, Nadeau–Bengio t | **Default wins**: XGB 0.4821 vs tuned 0.4786/0.4709; MLP 0.4290 vs 0.4269/0.4289/0.4037 | None passes the relaxed rule; the tuned XGB holdout 0.4833 was a mirage (OOF 0.4709). |
| `calibrate_views.py` | Temperature per view before blending | −0.0008 (1/5) for 1/3; +0.0002 (2/5) for 0.5/0.5 | Rejected. |
| `prior_adjust.py` | One-τ prior adjustment of the TabPFN view before blending | −0.0013 (1/5) | Rejected. |
| `te_focused_oof.py` | Focused TE: 3 top-cardinality columns + 25 pre-declared pairs, fold-safe | Flat +0.0016 (3/5); ordinal +0.0002 (1/5) | Rejected — narrowing the scope loses the gain of the full 22+4 TE. |
| `mia_oof.py` | Item-nonresponse sentinels (-2/-3) to NaN, plus <=10 chisq-selected indicators per fold | M1 +0.0009 (2/5); **M2 +0.0047 (4/5, p 0.41)** | M2 passes the relaxed rule; ordinal transfer in `mia_ordinal_oof.py`. |
| `mia_ordinal_oof.py` | M2 preprocessing on the 15-binary ordinal family | 0.4990 vs 0.4996 delivered XGB member (−0.0006, 2/5) | Rejected — MIA does not reach the blend. |
| `nn_modern.py` | Modern tabular net: robust scaling, residual blocks, BN, dropout 0.15, AdamW (0.9,0.95) + wd 0.02, OneCycle, label smoothing 0.1, class weights, early stop | **0.4087** (per fold 0.3969–0.4129, stops at 38–47 ep) | Worse than the plain sklearn MLP (0.4290); the recipe is not the gap. Report only. |
| `nn_embed.py` | Categorical embeddings (227 tables) + M2 indicators + full OneCycle schedule, no early-stop truncation | **0.4221** (per fold 0.4098–0.4387) | +0.0134 over nn_modern but −0.0069 vs sklearn MLP; report only. |
| `nn_embed_reg.py` | Regularised: dropout 0.3, wd 0.1 (0 on embeddings), emb dim floor 4, 25 epochs, checkpoint by val loss | **0.4225** F1, **1.465** log loss (was 2.026); val-loss min at epochs 5–6 | Calibration fixed, F1 flat; still below sklearn MLP. |
| `final_blend_nn.py` | Blend sub13 views + calibrated NN at a-priori 10/20/25% | −0.0019 / −0.0063 / −0.0100, **0/5 folds each** | NN view dilutes the blend; delivery stays sub13. |
| `ordinal_top12_seedavg.py` | Seed-average the single-seed top-12 ordinal view (seeds 1,2,3 + 42) | View −0.0006 (2/5); blend +0.0005 (3/5) | Below the gate; not adopted. |
| `tabpfn_seedavg.py` | Seed-average TabPFN (extra seeds 0,1,2; n_estimators=2 each) + blend gate | Running | The largest variance source left in the blend. |
| `untested_screen.py` | All never-run prep ideas (**BINARY_D7**, **FREQ**, **BIN3/5_D8**, **SKEW2/3**, **PCA90/95**, **L1** ovR, **FWD/BWD_BLK**, **MISS50/80**, **REFMONTH**) on the NB18 split | T0 0.4700; FWD_BLK **+0.0141 (passes +0.010 bar)**; best others BIN3 +0.0033, BINARY +0.0016, REFMONTH +0.0061; PCA −0.09/−0.11, SKEW −0.02, L1 −0.02, MISS −0.006/−0.015 | Only FWD_BLK clears the screen; nested 5-fold gate in `fwd_blk_gate.py`. |
| `fwd_blk_gate.py` | Nested 5-fold gate of greedy forward block selection (blocks re-chosen inside each fold) | 0.4746 vs 0.4791 (−0.0044, **2/5**); blocks differ per fold | Rejected — the +0.0141 holdout was selection on the split, same as the GA. |
| `positive_gate.py` | 5-fold gate of the stateless screen positives (BINARY_D7, BIN3_D8, REFMONTH) | **BINARY_D7 +0.0033, 4/5 → passes §15** (t 0.82, p 0.46); BIN3 +0.0007; REFMONTH −0.0003 | BINARY goes to the ordinal transfer (`binary_ordinal_oof.py`). |
| `binary_ordinal_oof.py` | 15-binary XGB with binary encoding (101 dummies → 68 bits) vs delivered XGB member | 0.5014 vs 0.4996 (+0.0020, **3/5**, p 0.79) | Below the rule; the view is the 3-family mean, so `binary_ordinal_3fam.py` decides. |
| `binary_ordinal_3fam.py` | Rebuild the delivered 3-family ordinal view (XGB 5 seeds, LGBM 4, HGB 2) with binary encoding | 0.4986 vs 0.5049 (−0.0060, **1/5**) | Rejected — BINARY_D7 stays a flat-model gain only; encoding unchanged. |
| `meta_blend.py` | Nested meta-model over the 3 delivered views (48 log-probs): logreg, HGB | logreg −0.0155, HGB −0.0352 (0/5 each) | Negative — equal thirds stays. |
| `nn_embed_reg.py` with `NN_H=64 NN_BLOCKS=1` | Small net ablation (capacity test): ~10× fewer params, same regularised recipe | **0.4337 OOF, log loss 1.4183** (best NN); blend +0.10 → 0.5178 (+0.0007, 4/5) | Best NN but blend gain below the rule; not adopted. |
| `score_regression.py` | Ordinal forest mechanism with one shape parameter: regress on `(k/15)^γ`, then cut | γ=0.5: 0.4416 (−0.058, 0/5); worse as γ grows | Rejected; loses the per-band calibration of the 15 binary models. |
| `kumo_tabular.py` | NVIDIA Kumo Tabular (foundation model, in-context) on NB18 | 500 ctx: 0.3006; **2,000 ctx: 0.3463** (6.9 GB RSS, CPU) | ~0.12 below the trees; full 8,769-row context needs ~30 GB, not runnable here. Not blended. |
| `moe_oof.py` | 5-fold OOF probabilities of MOE-B | 0.4761 mean at 5 folds (+0.0036, 4/5) | Passes the relaxed rule alone, but see the blend. |
| `final_blend_relaxed.py` | Blends under the relaxed rule with a-priori weights | **ordinal + TabPFN 0.5: 0.5143 (+0.0056, 5/5)**; ordinal + MoE 0.5: 0.4995 (0/5); 1/3 each: 0.5081 (2/5); 0.5/0.25/0.25: 0.5076 (2/5) | **TabPFN adopted**; MoE rejected — the mixture that includes it is worse. |
| `tabpfn_test.py` | TabPFN on the full 339 train → test probabilities | ~20-25 min on CPU | Needed to build the adopted blend's submission. |

> Scripts referidos como `arquivo/<nome>` foram movidos para `notebooks/exp/arquivo/` em 15 dez 2026 (experiências fechadas; a cadeia de entrega fica no nível de cima).

## Reading the results

- A holdout number is a **screen**, not a gain. The holdout has been mined by
  ~30 earlier variants, so the maximum under the null is about +0.02.
- Adoption requires the holdout bar **and** a 5-fold delta of at least +0.010
  with 5/5 folds (strict rule, `docs/plano_melhorias.md` §0.4 and §9); ±0.007 is
  the noise band, not the adoption bar. `arquivo/ga_confirm.py` and `arquivo/tmo_screen.py` are
  examples of why the second gate matters.
- Every search fitness is computed on an inner split of the training portion;
  the outer holdout is evaluated once per candidate. This is what keeps the
  evolutionary searches honest.
