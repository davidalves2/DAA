"""HSPSO-FS transfer to the DAA 311-feature base.

Port of `MaskFitness`, `_hj_fs_sweep` and `run_hspso_fs` from
/home/rui/Documents/MIA-1/CIN/artigo/replication/replication_hspso.ipynb,
with three mandatory changes:

  * fitness is theta*(1 - MacroF1) + (1-theta)*k/311, not accuracy;
  * fitness is computed ONLY on the inner 80/20 split of the NB18 training
    portion (seed 43), never on the holdout;
  * the classifier is the fast XGB of notebooks/exp/evo_search.py, not SVM.

Pre-registered in docs/plano_melhorias.md §11. Budget: 8 particles x 12
iterations x 3 seeds for theta in {0.9, 0.99}; Hook-Jeeves every 4 iterations
with 5 probes. One candidate per theta goes to the holdout; 5-fold only if
delta >= +0.010.

Usage (from the repo root):
    conda run -n daa python notebooks/exp/hspso_fs.py run --theta 0.99 --seed 0
    conda run -n daa python notebooks/exp/hspso_fs.py all
    conda run -n daa python notebooks/exp/hspso_fs.py screen
"""
import argparse
import json
import os
import time

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.utils import compute_sample_weight
from xgboost import XGBClassifier

DATA = 'data'
SEED = 42
BAR = 0.010
D = 311
N_PART, N_ITER, N_SEEDS = 8, 12, 3
THETAS = (0.9, 0.99)
HJ_EVERY, HJ_PROBES = 4, 5
WMIN, WMAX, B = 0.4, 0.8, 0.5
C1 = C2 = 1.5
MUT_RATE, CAUCHY = 0.2, 0.3
LABELS = np.arange(16)

tr = pd.read_csv(f'{DATA}/train_nb02.csv')
assert tr.shape[1] == 313, 'hspso_fs exige a base 311 (313 colunas com PID e alvo)'
y = tr['AGE_RANGE'].to_numpy().astype(int)
COLS = tr.drop(columns=['PID', 'AGE_RANGE']).columns.tolist()
X = tr[COLS].to_numpy(dtype=np.float64)
assert X.shape[1] == D

sp = np.load(f'{DATA}/nb18_split.npz')
itr, ite = sp['itr'], sp['ite']
assert (len(itr), len(ite)) == (8769, 2193)
itr_in, itr_val = train_test_split(itr, test_size=0.2, random_state=43, stratify=y[itr])
print(f'outer train {len(itr)} | holdout {len(ite)} | inner {len(itr_in)}/{len(itr_val)} | D={D}',
      flush=True)

Xa, Xb = X[itr_in], X[itr_val]
ya, yb = y[itr_in], y[itr_val]
SW_A = compute_sample_weight('balanced', ya)
SW_ITR = compute_sample_weight('balanced', y[itr])


def fast_xgb(n_jobs=2):
    return XGBClassifier(n_estimators=200, max_depth=5, learning_rate=0.08,
                         subsample=0.8, colsample_bytree=0.7, reg_lambda=1.0,
                         tree_method='hist', n_jobs=n_jobs, random_state=SEED,
                         eval_metric='mlogloss')


def macro(y_true, pred):
    return float(f1_score(y_true, pred, average='macro', labels=LABELS))


class MaskFitness:
    """Fitness Eq. 9 of the paper with Macro-F1; exact memoisation by mask."""

    def __init__(self, theta, n_jobs=2):
        self.theta = theta
        self.n_jobs = n_jobs
        self.cache = {}
        self.fits = 0
        self.mask_evals = 0
        self.cache_hits = 0

    def __call__(self, mask):
        self.mask_evals += 1
        key = np.packbits(mask).tobytes()
        hit = self.cache.get(key)
        if hit is not None:
            self.cache_hits += 1
            return hit
        k = int(mask.sum())
        if k < 3:
            out = (1.0, 0.0, k)
        else:
            m = fast_xgb(self.n_jobs)
            m.fit(Xa[:, mask], ya, sample_weight=SW_A)
            f1 = macro(yb, m.predict(Xb[:, mask]))
            out = (self.theta * (1.0 - f1) + (1.0 - self.theta) * (k / D), f1, k)
            self.fits += 1
        self.cache[key] = out
        return out


def hj_sweep(pos, fc, delta, rng, n_probe):
    """One Hook-Jeeves sweep over n_probe random features (first improvement)."""
    mask = pos > 0.5
    fbest = fc(mask)[0]
    improved = False
    for d in rng.choice(D, size=n_probe, replace=False):
        for s in (+delta, -delta):
            cand = pos.copy()
            cand[d] = min(max(cand[d] + s, 0.0), 1.0)
            if cand[d] == pos[d]:
                continue
            cmask = cand > 0.5
            if np.array_equal(cmask, mask):
                continue
            f = fc(cmask)[0]
            if f < fbest:
                pos, mask, fbest = cand, cmask, f
                improved = True
                break
    if not improved:
        delta *= 0.5
    return pos, delta, improved


def run(theta, seed):
    t0 = time.perf_counter()
    cpu0 = time.process_time()
    rng = np.random.RandomState(seed)
    fc = MaskFitness(theta)
    pos = rng.rand(N_PART, D)
    vel = rng.uniform(-1.0, 1.0, size=(N_PART, D))
    fit = np.array([fc(m)[0] for m in (pos > 0.5)])
    pb, pbf = pos.copy(), fit.copy()
    gb = int(np.argmin(fit))
    gp, gf = pos[gb].copy(), float(fit[gb])
    deltas = np.full(N_PART, 0.5)
    stf_init = float(np.std(fit)) + 1e-12
    hist_fit, hist_k = [gf], [int((gp > 0.5).sum())]

    for t in range(1, N_ITER + 1):
        for j in range(N_PART):
            fit[j] = fc(pos[j] > 0.5)[0]          # Fig. 1 L19
            if fit[j] < pbf[j]:
                pbf[j], pb[j] = fit[j], pos[j].copy()
            if gf > pbf[j]:
                gf, gp = float(pbf[j]), pb[j].copy()
        hist_fit.append(gf)
        hist_k.append(int((gp > 0.5).sum()))
        stf = float(np.std(fit)) + 1e-12
        for j in range(N_PART):
            div = max(stf / stf_init, 1e-3)       # replication's bounded DAIW
            w = WMAX + (WMIN - WMAX) / (1.0 + np.exp(-10 * B * (2 * t / (div * N_ITER) - 1)))
            r1, r2 = rng.rand(D), rng.rand(D)
            if fit[j] <= pbf[j]:                  # Fig. 1 L32-35
                vel[j] = w * vel[j] + C1 * r1 * (pb[j] - pos[j]) + C2 * r2 * (gp - pos[j])
            else:
                vel[j] = w * vel[j] + C1 * r1 * (gp - pos[j]) + C2 * r2 * (pb[j] - pos[j])
            vel[j] = np.clip(vel[j], -1, 1)
            if rng.rand() < MUT_RATE:
                pos[j] = np.clip(pos[j] * (1 + CAUCHY * np.tan((rng.rand(D) - 0.5) * np.pi)), 0, 1)
            pos[j] = np.clip(pos[j] + vel[j], 0, 1)
            if t % HJ_EVERY == 0:
                pos[j], deltas[j], _ = hj_sweep(pos[j], fc, deltas[j], rng, HJ_PROBES)

    for j in range(N_PART):
        fit[j] = fc(pos[j] > 0.5)[0]
        if fit[j] < pbf[j]:
            pbf[j], pb[j] = fit[j], pos[j].copy()
        if fit[j] < gf:
            gf, gp = float(fit[j]), pos[j].copy()
    hist_fit[-1] = gf
    hist_k[-1] = int((gp > 0.5).sum())
    f, f1, k = fc(gp > 0.5)
    mask = gp > 0.5
    out = {
        'method': 'HSPSO-FS', 'theta': theta, 'seed': seed,
        'n_part': N_PART, 'n_iter': N_ITER, 'hj_every': HJ_EVERY, 'hj_probes': HJ_PROBES,
        'features': int(k), 'macro_f1': round(float(f1), 6), 'fitness': round(float(f), 6),
        'selected_idx': [int(i) for i in np.flatnonzero(mask)],
        'selected_cols': [COLS[i] for i in np.flatnonzero(mask)],
        'hist_fitness': [round(float(v), 6) for v in hist_fit],
        'hist_k': [int(v) for v in hist_k],
        'xgb_fits': fc.fits, 'mask_evals': fc.mask_evals, 'cache_hits': fc.cache_hits,
        'wall_s': round(time.perf_counter() - t0, 1),
        'cpu_s': round(time.process_time() - cpu0, 1),
    }
    return out


def path_for(theta, seed):
    return f'{DATA}/exp_hspso_fs_theta{theta}_seed{seed}.json'


def run_one(theta, seed, force=False):
    p = path_for(theta, seed)
    if os.path.exists(p) and not force:
        print(f'skip {p} (exists)', flush=True)
        return json.load(open(p))
    print(f'=== HSPSO-FS theta={theta} seed={seed} ===', flush=True)
    out = run(theta, seed)
    with open(p, 'w') as fh:
        json.dump(out, fh, indent=2)
    print(f"theta={theta} seed={seed}: k={out['features']} f1={out['macro_f1']:.4f} "
          f"fit={out['fitness']:.4f} | fits={out['xgb_fits']} evals={out['mask_evals']} "
          f"| wall={out['wall_s']:.0f}s cpu={out['cpu_s']:.0f}s -> {p}", flush=True)
    return out


def screen():
    runs = {}
    for theta in THETAS:
        cand = [json.load(open(path_for(theta, s))) for s in range(N_SEEDS)
                if os.path.exists(path_for(theta, s))]
        if not cand:
            print(f'theta={theta}: sem execucoes, salto', flush=True)
            continue
        runs[theta] = min(cand, key=lambda r: r['fitness'])

    m = fast_xgb()
    t0 = time.perf_counter()
    m.fit(X[itr], y[itr], sample_weight=SW_ITR)
    base = macro(y[ite], m.predict(X[ite]))
    print(f'holdout base 311: {base:.4f} ({time.perf_counter() - t0:.0f}s)', flush=True)

    res = {'BAR': BAR, 'holdout_base': round(base, 4), 'model': 'XGB rapido 200/5/0.08, balanced',
           'candidates': {}}
    for theta, r in runs.items():
        cols = r['selected_idx']
        t0 = time.perf_counter()
        m = fast_xgb()
        m.fit(X[np.ix_(itr, cols)], y[itr], sample_weight=SW_ITR)
        f = macro(y[ite], m.predict(X[np.ix_(ite, cols)]))
        d = f - base
        print(f"theta={theta} k={r['features']} holdout={f:.4f} delta={d:+.4f} "
              f"({time.perf_counter() - t0:.0f}s)", flush=True)
        res['candidates'][str(theta)] = {
            'seed': r['seed'], 'k': r['features'], 'inner_f1': r['macro_f1'],
            'inner_fitness': r['fitness'], 'holdout_f1': round(f, 4),
            'holdout_delta': round(d, 4), 'passes_bar': bool(d >= BAR),
            'selected_idx': cols, 'selected_cols': r['selected_cols'],
            'confirm': None,
        }

    passers = [th for th, c in res['candidates'].items() if c['passes_bar']]
    if passers:
        folds = list(StratifiedKFold(5, shuffle=True, random_state=SEED).split(X, y))

        def cv(cols):
            pred = np.zeros(len(y), dtype=int)
            for a, b in folds:
                mm = fast_xgb()
                mm.fit(X[np.ix_(a, cols)], y[a],
                       sample_weight=compute_sample_weight('balanced', y[a]))
                pred[b] = mm.predict(X[np.ix_(b, cols)])
            per = [macro(y[b], pred[b]) for _, b in folds]
            return macro(y, pred), per

        t0 = time.perf_counter()
        base_cv, base_per = cv(list(range(D)))
        print(f'5-fold base: {base_cv:.4f} {[round(v, 4) for v in base_per]} '
              f'({time.perf_counter() - t0:.0f}s)', flush=True)
        res['baseline_cv'] = {'macro_f1': round(base_cv, 4),
                              'per_fold': [round(v, 4) for v in base_per]}
        for th in passers:
            c = res['candidates'][th]
            t0 = time.perf_counter()
            f_cv, per = cv(c['selected_idx'])
            won = int(sum(a > b for a, b in zip(per, base_per)))
            adopt = bool(f_cv - base_cv >= BAR and won == 5)
            print(f'theta={th} 5-fold: {f_cv:.4f} delta={f_cv - base_cv:+.4f} '
                  f'{won}/5 ({time.perf_counter() - t0:.0f}s)', flush=True)
            c['confirm'] = {'macro_f1': round(f_cv, 4), 'delta': round(f_cv - base_cv, 4),
                            'per_fold': [round(v, 4) for v in per], 'folds_won': won,
                            'adopt': adopt}
    else:
        print('Sem candidato acima da barra: 5-fold nao gasto.', flush=True)
    with open(f'{DATA}/exp_hspso_fs_screen.json', 'w') as fh:
        json.dump(res, fh, indent=2)
    print(json.dumps(res, indent=2), flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['run', 'all', 'screen'])
    ap.add_argument('--theta', type=float, default=None)
    ap.add_argument('--seed', type=int, default=None)
    ap.add_argument('--force', action='store_true')
    a = ap.parse_args()
    if a.cmd == 'run':
        assert a.theta in THETAS and a.seed is not None
        run_one(a.theta, a.seed, a.force)
    elif a.cmd == 'all':
        for th in THETAS:
            for s in range(N_SEEDS):
                run_one(th, s, a.force)
    else:
        screen()
