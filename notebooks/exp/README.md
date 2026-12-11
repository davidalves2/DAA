# Experiment scripts (Phase 1+ of `docs/plano_melhorias.md`)

All scripts follow the fixed protocol: `StratifiedKFold(5, shuffle, seed=42)`,
Macro-F1, base declared explicitly, holdout screen with a pre-declared +0.010
bar before any adoption, and fold-safe fitting of anything used inside CV.
Run from the repo root with `conda run -n daa python <script>`. Results are
written to `data/exp_*.json` (gitignored) and copied into `checkpoint/`.

| Script | Question | Result | Verdict |
|---|---|---|---|
| `d1_base311.py` | Does the 28-column drop help the ordinal ensemble? | 311 = 0.5063, 339 = 0.5087, delta −0.0024 (noise) | No evidence the 28 columns help. Delivered sub07 stays on 339; new work uses 311. |
| `d2_d3_screen.py` | Which age feature carries the gain? Does a fuller N/A count help? | D2 −0.0030 / −0.0030 / −0.0055; D3 +0.0032 | All below the bar; keep design as-is. |
| `evo_search.py` | Can a genetic algorithm find a better feature-block combination? Can PSO tune the 3-family blend? | GA +0.0092 on holdout (0.0008 below bar); PSO +0.0014 | Not adopted. GA was taken to 5-fold confirmation anyway. |
| `ga_confirm.py` | Does the GA candidate survive 5 folds? | 0.4763 vs 0.4781, −0.0018, 1/5 folds | Negative — holdout gain was noise. |
| `sa_de_search.py` | Simulated annealing over features; differential evolution over a class-biased blend | SA −0.0249; DE −0.0033 (inner 0.5281 → holdout 0.4971) | Both negative; DE is a clear inner-split overfit. |
| `d4_d5_screen.py` | Fold-safe imputation; `O_ANSWERED` upper-bound feature; pre-declared composite | −0.0029 / −0.0059 / −0.0042 | All below the bar. |
| `two_view_blend.py` | Does averaging the 339 and 311 OOF views help? | 0.5073 vs 0.5087 / 0.5063 | No gain; sits between the two views. |
| `m1_tabpfn5fold.py` | Honest 5-fold TabPFN blend at pre-declared weight 0.5 | 0.5125 vs 0.5063 (+0.0062), 4/5 folds | Only positive 5-fold delta; below the +0.010 bar → tendency, not adopted. |
| `m1b_tabpfn339.py` | Pre-declared companion on the 339 delivery base | 0.5143 vs 0.5087 (+0.0056), 5/5 folds | Consistent with M1 but below the +0.010 bar → recorded tendency, not adopted. |
| `tmo_screen.py` (+ `tmo_features.py`) | T (corrected tobacco constructs), M (per-domain N/A counts), O (1000 € caps/flags) and pre-declared composite C | Holdout: T +0.0116, M +0.0102, O +0.0089, C −0.0040; 5-fold: T +0.0025 (4/5), M +0.0017 (3/5) | Not adopted — screen gains do not survive 5-fold; no pipeline/base change. Pre-registered in `docs/plano_melhorias.md` §9. |
| `Notebook_20_RL.ipynb` | A: UCB1 bandit over 9 feature blocks; B: contextual bandit over 5 per-row decisions | A +0.0093 (geo+healthuse+clinical, below +0.010 bar); B −0.0026 | Not adopted — no 5-fold spent; no pipeline/base change. Pre-registered in `docs/plano_melhorias.md` §10. Run from `notebooks/` (uses `../data`). |
| `hspso_fs.py` | Can HSPSO-FS (four-mechanism PSO over 311 individual feature bits) beat the full 311 base? | 6 runs (θ 0.9/0.99 × 3 seeds), best inner 0.4921; holdout 0.4621 (−0.0114) and 0.4505 (−0.0230) vs 0.4734 | Not adopted — the +0.032 inner gain reversed by 0.055 on the holdout, the clearest selection overfit in the session; no 5-fold spent. Pre-registered in `docs/plano_melhorias.md` §11. |
| `corr90_rows.py` | Does a global, target-free |r| ≥ 0.90 filter help, and does dropping the 7 impossible rows hurt? | Not run | Registered and implemented only; pre-registered in `docs/plano_melhorias.md` §12 at the user's request. Filter computed once on all rows, no target used. Nothing executed, no base changed. |

## Reading the results

- A holdout number is a **screen**, not a gain. The holdout has been mined by
  ~30 earlier variants, so the maximum under the null is about +0.02.
- Adoption requires the holdout bar **and** a 5-fold delta of at least +0.010
  with 5/5 folds (strict rule, `docs/plano_melhorias.md` §0.4 and §9); ±0.004 is
  the noise band, not the adoption bar. `ga_confirm.py` and `tmo_screen.py` are
  examples of why the second gate matters.
- Every search fitness is computed on an inner split of the training portion;
  the outer holdout is evaluated once per candidate. This is what keeps the
  evolutionary searches honest.
