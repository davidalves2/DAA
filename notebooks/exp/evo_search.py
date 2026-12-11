"""Fold-safe evolutionary / swarm searches for the DAA competition.

Two techniques, both with fitness computed ONLY on an inner split of the
training portion, then a SINGLE evaluation on the untouched NB18 holdout:

  GA  — genetic algorithm over 9 feature blocks (drop / keep toggles).
  PSO — particle swarm over the 3-family ordinal blend weights + threshold.

Pre-declared gate: +0.010 over the T0 baseline on the holdout; anything below
is archived, never adopted. No public-leaderboard feedback is used.

Run: conda run -n daa python notebooks/exp/evo_search.py
"""
import json
import time

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from sklearn.utils import compute_sample_weight
from xgboost import XGBClassifier

DATA = 'data'
SEED = 42
BAR = 0.010
OUT = f'{DATA}/exp_evo_search.json'

tr = pd.read_csv(f'{DATA}/train_nb02.csv')
assert tr.shape[1] == 313
y = tr['AGE_RANGE'].to_numpy().astype(int)
fmin = tr['FAIXA_MINIMA'].to_numpy().astype(int)
COLS = tr.drop(columns=['PID', 'AGE_RANGE']).columns.tolist()
X = tr[COLS].to_numpy(dtype=np.float64)
sp = np.load(f'{DATA}/nb18_split.npz')
itr, ite = sp['itr'], sp['ite']
itr_in, itr_val = train_test_split(itr, test_size=0.2, random_state=43, stratify=y[itr])
print(f'outer train {len(itr)} / holdout {len(ite)}; inner train {len(itr_in)} / inner val {len(itr_val)}',
      flush=True)


def fast_xgb():
    return XGBClassifier(n_estimators=200, max_depth=5, learning_rate=0.08,
                         subsample=0.8, colsample_bytree=0.7, reg_lambda=1.0,
                         tree_method='hist', n_jobs=-1, random_state=SEED,
                         eval_metric='mlogloss')


def fit_score(cols, train_idx, val_idx):
    m = fast_xgb()
    m.fit(X[np.ix_(train_idx, cols)], y[train_idx],
          sample_weight=compute_sample_weight('balanced', y[train_idx]))
    return float(f1_score(y[val_idx], m.predict(X[np.ix_(val_idx, cols)]), average='macro'))


# ---------------------------------------------------------------------------
# GA — feature-block toggles
# ---------------------------------------------------------------------------
BLOCKS = {
    'age': lambda c: c in ('IDADE_MINIMA', 'FAIXA_MINIMA'),
    'counts': lambda c: c in ('N_DIFICULDADES', 'N_DOENCAS', 'IMC', 'N_NAO_APLICAVEL'),
    'estado': lambda c: '_ESTADO' in c,
    'diet': lambda c: c.startswith(('DH', 'IN7')),
    'alcohol': lambda c: c.startswith('AL'),
    'tobacco': lambda c: c.startswith(('IN43', 'SK')),
    'geo': lambda c: c.startswith(('REGION', 'NUTS', 'DEG_URB')),
    'healthuse': lambda c: c.startswith(('AC', 'AW', 'AM', 'HO', 'MD', 'IC', 'PA', 'NT')),
    'clinical': lambda c: c.startswith(('CD1', 'PL', 'PC', 'HA', 'HS', 'IN15')),
}
block_cols = {name: [] for name in BLOCKS}
for c in COLS:
    for name, pred in BLOCKS.items():
        if pred(c):
            block_cols[name].append(c)
            break
block_names = list(BLOCKS)
idx_of = {c: i for i, c in enumerate(COLS)}
print('block sizes:', {k: len(v) for k, v in block_cols.items()}, flush=True)

rng = np.random.default_rng(SEED)


def columns_for(ind):
    drop = set()
    for i, keep in enumerate(ind):
        if not keep:
            drop.update(block_cols[block_names[i]])
    return [idx_of[c] for c in COLS if c not in drop]


t0 = time.time()
POP, GEN = 10, 4
pop = [rng.integers(0, 2, size=len(block_names)).astype(bool) for _ in range(POP)]
best_ga, best_fit = None, -1.0
history = []
for gen in range(GEN):
    scores = []
    for ind in pop:
        cols = columns_for(ind)
        s = fit_score(cols, itr_in, itr_val)
        scores.append(s)
        if s > best_fit:
            best_fit, best_ga = s, ind.copy()
    order = np.argsort(scores)[::-1]
    history.append({'gen': gen, 'best': round(float(scores[order[0]]), 4),
                    'mean': round(float(np.mean(scores)), 4)})
    print(f'GA gen {gen}: best {scores[order[0]]:.4f} mean {np.mean(scores):.4f} '
          f'({time.time()-t0:.0f}s)', flush=True)
    nxt = [pop[i].copy() for i in order[:2]]            # elitism
    while len(nxt) < POP:
        a, b = pop[order[0]], pop[order[1]]
        child = a.copy()
        if rng.random() < 0.9:                          # crossover
            pt = rng.integers(1, len(block_names))
            child[pt:] = b[pt:]
        for j in range(len(child)):                     # mutation
            if rng.random() < 0.12:
                child[j] = ~child[j]
        nxt.append(child)
    pop = nxt

ga_cols = columns_for(best_ga)
ga_fit_holdout = fit_score(ga_cols, itr, ite)
ga_base_holdout = fit_score(list(range(len(COLS))), itr, ite)
ga_result = {'selected_blocks': [b for b, k in zip(block_names, best_ga) if k],
             'dropped_blocks': [b for b, k in zip(block_names, best_ga) if not k],
             'inner_best': round(best_fit, 4),
             'holdout_base': round(ga_base_holdout, 4),
             'holdout_best': round(ga_fit_holdout, 4),
             'delta': round(ga_fit_holdout - ga_base_holdout, 4),
             'passes_bar': bool(ga_fit_holdout - ga_base_holdout >= BAR),
             'history': history, 'tempo_s': round(time.time() - t0, 1)}
print('GA result:', json.dumps(ga_result, indent=2), flush=True)

# ---------------------------------------------------------------------------
# PSO — blend weights of the three frozen ordinal families (no refits)
# ---------------------------------------------------------------------------
z = np.load(f'{DATA}/sub07_oof.npz')
assert (z['pid'] == tr['PID'].to_numpy()).all()
P = np.stack([z['proba_xgb'], z['proba_lgbm'], z['proba_hgb']])


def blended(f1, f2, f3, w, thr):
    p = w[0] * P[0] + w[1] * P[1] + w[2] * P[2]
    pred = np.where(p.max(1) >= thr, p.argmax(1), (np.cumsum(p, axis=1) < 0.5).sum(1))
    return np.maximum(pred, fmin)


rng = np.random.default_rng(SEED)
NP, IT = 12, 18
# Particle = [w0, w1, w2, threshold]; weights are normalised at evaluation time.
pos = np.column_stack([rng.dirichlet(np.ones(3), size=NP), rng.uniform(0.30, 0.50, NP)])
vel = rng.normal(0, 0.02, size=(NP, 4))
pbest, pbest_score = pos.copy(), np.full(NP, -1.0)
gbest, gbest_score = pos[0].copy(), -1.0
for it in range(IT):
    for i in range(NP):
        w = pos[i, :3] / pos[i, :3].sum()
        pred = blended(None, None, None, w, float(pos[i, 3]))
        s = float(f1_score(y[itr_val], pred[itr_val], average='macro'))
        if s > pbest_score[i]:
            pbest_score[i], pbest[i] = s, pos[i].copy()
        if s > gbest_score:
            gbest_score, gbest = s, pos[i].copy()
    r1, r2 = rng.random((NP, 4)), rng.random((NP, 4))
    step_w = 0.6 * vel[:, :3] + 1.5 * r1[:, :3] * (pbest[:, :3] - pos[:, :3]) \
             + 1.5 * r2[:, :3] * (gbest[:3] - pos[:, :3])
    step_t = 0.6 * vel[:, 3] + 1.5 * r1[:, 3] * (pbest[:, 3] - pos[:, 3]) \
             + 1.5 * r2[:, 3] * (gbest[3] - pos[:, 3])
    pos[:, :3] = np.clip(pos[:, :3] + step_w, 1e-3, None)
    pos[:, 3] = np.clip(pos[:, 3] + 0.05 * step_t, 0.30, 0.50)
    vel = np.column_stack([step_w, step_t])
    if it % 5 == 0:
        print(f'PSO it {it}: inner best {gbest_score:.4f}', flush=True)

w = gbest[:3] / gbest[:3].sum()
thr_final = float(np.clip(gbest[3], 0.30, 0.50))
ref = blended(None, None, None, np.ones(3) / 3, 0.40)
cand = blended(None, None, None, w, thr_final)
pso_result = {'weights': [round(float(x), 4) for x in w], 'threshold': round(thr_final, 4),
              'inner_best': round(gbest_score, 4),
              'holdout_base': round(float(f1_score(y[ite], ref[ite], average='macro')), 4),
              'holdout_best': round(float(f1_score(y[ite], cand[ite], average='macro')), 4)}
pso_result['delta'] = round(pso_result['holdout_best'] - pso_result['holdout_base'], 4)
pso_result['passes_bar'] = bool(pso_result['delta'] >= BAR)
print('PSO result:', json.dumps(pso_result, indent=2), flush=True)

out = {'protocol': 'fitness on inner 80/20 of outer-train only; single holdout evaluation; bar +0.010',
       'GA': ga_result, 'PSO': pso_result, 'tempo_total_s': round(time.time() - t0, 1)}
with open(OUT, 'w') as f:
    json.dump(out, f, indent=2)
print('written', OUT, flush=True)
