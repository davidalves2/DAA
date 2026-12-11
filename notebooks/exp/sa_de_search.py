"""Two more fold-safe searches: simulated annealing (features) and
differential evolution (class-biased ordinal blend).

Fitness is computed only on an inner split of the outer-training portion;
the untouched NB18 holdout is evaluated once per technique. Bar +0.010.
Run: conda run -n daa python notebooks/exp/sa_de_search.py
"""
import json
import time

import numpy as np
import pandas as pd
from scipy.optimize import differential_evolution
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from sklearn.utils import compute_sample_weight
from xgboost import XGBClassifier

DATA = 'data'
SEED = 42
BAR = 0.010
OUT = f'{DATA}/exp_sa_de.json'

tr = pd.read_csv(f'{DATA}/train_nb02.csv')
assert tr.shape[1] == 313
y = tr['AGE_RANGE'].to_numpy().astype(int)
fmin = tr['FAIXA_MINIMA'].to_numpy().astype(int)
COLS = tr.drop(columns=['PID', 'AGE_RANGE']).columns.tolist()
X = tr[COLS].to_numpy(dtype=np.float64)
sp = np.load(f'{DATA}/nb18_split.npz')
itr, ite = sp['itr'], sp['ite']
it_in, it_val = train_test_split(itr, test_size=0.2, random_state=43, stratify=y[itr])
t0 = time.time()


def quick_xgb():
    return XGBClassifier(n_estimators=120, max_depth=4, learning_rate=0.1,
                         subsample=0.8, colsample_bytree=0.7, tree_method='hist',
                         n_jobs=-1, random_state=SEED, eval_metric='mlogloss')


def score_cols(cols, a, b):
    m = quick_xgb()
    m.fit(X[np.ix_(a, cols)], y[a], sample_weight=compute_sample_weight('balanced', y[a]))
    return float(f1_score(y[b], m.predict(X[np.ix_(b, cols)]), average='macro'))


# ---- Simulated annealing over finer feature blocks ------------------------
BLOCKS = {
    'age_floor': lambda c: c in ('IDADE_MINIMA', 'FAIXA_MINIMA'),
    'counts': lambda c: c in ('N_DIFICULDADES', 'N_DOENCAS', 'IMC', 'N_NAO_APLICAVEL'),
    'estado': lambda c: '_ESTADO' in c,
    'diet': lambda c: c.startswith('DH'),
    'nutrition': lambda c: c.startswith('IN7'),
    'alcohol': lambda c: c.startswith('AL'),
    'tobacco': lambda c: c.startswith(('IN43', 'SK')),
    'geo': lambda c: c.startswith(('REGION', 'NUTS', 'DEG_URB')),
    'health_use': lambda c: c.startswith(('AC', 'AW', 'AM', 'HO', 'MD', 'IC', 'PA', 'NT')),
    'functional': lambda c: c.startswith(('PC', 'HA')),
    'chronic': lambda c: c.startswith(('CD1', 'PL', 'HS')),
    'employment': lambda c: c.startswith(('MAINSTAT', 'JOBISCO', 'LOCNACE', 'HATLEVEL')),
    'household': lambda c: c.startswith(('HH', 'PARTNERS')),
    'other_in': lambda c: c.startswith('IN') and not c.startswith(('IN7', 'IN43')),
}
block_cols = {k: [] for k in BLOCKS}
for c in COLS:
    for k, pred in BLOCKS.items():
        if pred(c):
            block_cols[k].append(c)
            break
names = list(BLOCKS)
idx = {c: i for i, c in enumerate(COLS)}


def cols_of(state):
    drop = set()
    for keep, k in zip(state, names):
        if not keep:
            drop.update(block_cols[k])
    return [idx[c] for c in COLS if c not in drop]


rng = np.random.default_rng(SEED)
state = rng.integers(0, 2, len(names)).astype(bool)
cur = score_cols(cols_of(state), it_in, it_val)
best, best_state = cur, state.copy()
N_ITER = 90
for it in range(N_ITER):
    T = 1.0 * (0.02 / 1.0) ** (it / N_ITER)
    cand = state.copy()
    for _ in range(rng.integers(1, 3)):
        j = rng.integers(len(names))
        cand[j] = ~cand[j]
    s = score_cols(cols_of(cand), it_in, it_val)
    if s > cur or rng.random() < np.exp((s - cur) / max(T, 1e-6)):
        state, cur = cand, s
    if s > best:
        best, best_state = s, cand.copy()
    if (it + 1) % 20 == 0:
        print(f'SA it {it+1}: best {best:.4f} ({time.time()-t0:.0f}s)', flush=True)

sa_cols = cols_of(best_state)
sa_holdout = score_cols(sa_cols, itr, ite)
sa_base = score_cols(list(range(len(COLS))), itr, ite)
sa = {'selected_blocks': [k for k, v in zip(names, best_state) if v],
      'dropped_blocks': [k for k, v in zip(names, best_state) if not v],
      'inner_best': round(best, 4), 'holdout_base': round(sa_base, 4),
      'holdout_best': round(sa_holdout, 4),
      'delta': round(sa_holdout - sa_base, 4),
      'passes_bar': bool(sa_holdout - sa_base >= BAR),
      'tempo_s': round(time.time() - t0, 1)}
print('SA:', json.dumps(sa, indent=2), flush=True)

# ---- Differential evolution over a class-biased blend --------------------
z = np.load(f'{DATA}/sub07_oof.npz')
assert (z['pid'] == tr['PID'].to_numpy()).all()
P = np.stack([z['proba_xgb'], z['proba_lgbm'], z['proba_hgb']])


def predict(v):
    w = v[:3] / v[:3].sum()
    p = w[0] * P[0] + w[1] * P[1] + w[2] * P[2]
    p = p + v[4:]                                  # learned class bias
    p = np.clip(p, 1e-6, None)
    p = p / p.sum(1, keepdims=True)
    thr = v[3]
    pred = np.where(p.max(1) >= thr, p.argmax(1), (np.cumsum(p, axis=1) < 0.5).sum(1))
    return np.maximum(pred, fmin)


def fitness(v):
    return -float(f1_score(y[it_val], predict(v)[it_val], average='macro'))


bounds = [(0.01, 1)] * 3 + [(0.30, 0.50)] + [(-0.05, 0.05)] * 16
de = differential_evolution(fitness, bounds, seed=SEED, maxiter=25, popsize=6,
                            tol=1e-4, polish=False)
v = de.x
ref = predict(np.array([1, 1, 1, 0.40] + [0] * 16))
cand = predict(v)
de_res = {'weights': [round(float(x), 4) for x in v[:3] / v[:3].sum()],
          'threshold': round(float(v[3]), 4),
          'biases': [round(float(x), 4) for x in v[4:]],
          'inner_best': round(-float(de.fun), 4),
          'holdout_base': round(float(f1_score(y[ite], ref[ite], average='macro')), 4),
          'holdout_best': round(float(f1_score(y[ite], cand[ite], average='macro')), 4)}
de_res['delta'] = round(de_res['holdout_best'] - de_res['holdout_base'], 4)
de_res['passes_bar'] = bool(de_res['delta'] >= BAR)
de_res['tempo_s'] = round(time.time() - t0, 1)
print('DE:', json.dumps(de_res, indent=2), flush=True)

json.dump({'protocol': 'fitness on inner split only; single holdout evaluation; bar +0.010',
           'SA': sa, 'DE': de_res}, open(OUT, 'w'), indent=2)
print('written', OUT, flush=True)
