"""Seed-average the ordinal top-12 view, then re-test the sub13 blend.

The ordinal top-12 view in sub13 was trained with a single seed (42). The
3-family ordinal view is already averaged over seeds in NB03. This trains the
same 15-binary recipe with seeds [1, 2, 3], averages all 4 probabilities per
row (variance reduction, not seed selection), and gates the resulting blend
against sub13 (ordinal + TabPFN + top12, 1/3 each, OOF 0.5171).

Relaxed rule §15: adopt if delta >= +0.002 with >=4/5 folds, or >= +0.005 with
>= 3/5.

Run: conda run -n daa python notebooks/exp/ordinal_top12_seedavg.py
"""
import json
import time

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold
from xgboost import XGBClassifier

from delivery import DATA_DIR, blend, decide, load_proba, ordinal_proba
from features_20 import TOP12, build_20

DATA = DATA_DIR
SEEDS = [1, 2, 3]

tr = pd.read_csv(f'{DATA}/train_nb02_339.csv')
y = tr['AGE_RANGE'].to_numpy().astype(int)
fmin = tr['FAIXA_MINIMA'].to_numpy().astype(int)
pid = tr['PID'].to_numpy()
COLS = [c for c in tr.columns if c not in ('PID', 'AGE_RANGE')]
X = np.column_stack([tr[COLS].to_numpy(dtype=np.float64),
                     build_20(tr)[TOP12].to_numpy(dtype=np.float64)])


def make_model(seed):
    return XGBClassifier(n_estimators=300, learning_rate=0.05, max_depth=4,
                         min_child_weight=3, subsample=0.8, colsample_bytree=0.5,
                         tree_method='hist', n_jobs=4, random_state=seed,
                         eval_metric='logloss')


folds = list(StratifiedKFold(5, shuffle=True, random_state=42).split(X, y))
base = load_proba(f'{DATA}/exp_ordinal_top12_oof.npz', y=y)
soma = base.copy()
t0 = time.time()
for seed in SEEDS:
    P = np.zeros((len(y), 16))
    for a, b in folds:
        P[b] = ordinal_proba(lambda: make_model(seed), X[a], y[a], X[b])
    soma += P
    print(f'seed {seed} ok ({time.time() - t0:.0f}s)', flush=True)
P_avg = soma / (1 + len(SEEDS))

f_base = float(f1_score(y, decide(base, fmin), average='macro'))
f_avg = float(f1_score(y, decide(P_avg, fmin), average='macro'))
folds_view = [float(f1_score(y[b], decide(P_avg, fmin)[b], average='macro')) -
              float(f1_score(y[b], decide(base, fmin)[b], average='macro')) for _, b in folds]

# blend gate against sub13
P = {
    'ordinal': load_proba(f'{DATA}/sub07_oof.npz', pid, key='oof_proba'),
    'tabpfn': load_proba(f'{DATA}/exp_m1b_tabpfn_proba.npz', y=y),
    'top12': load_proba(f'{DATA}/exp_ordinal_top12_oof.npz', y=y),
    'top12_avg': P_avg,
}
ref = decide(blend({'ordinal': P['ordinal'], 'tabpfn': P['tabpfn'], 'top12': P['top12']},
                   {'ordinal': 1 / 3, 'tabpfn': 1 / 3, 'top12': 1 / 3}), fmin)
f_ref = float(f1_score(y, ref, average='macro'))
pr = decide(blend({'ordinal': P['ordinal'], 'tabpfn': P['tabpfn'], 'top12': P['top12_avg']},
                  {'ordinal': 1 / 3, 'tabpfn': 1 / 3, 'top12': 1 / 3}), fmin)
f = float(f1_score(y, pr, average='macro'))
v = int(sum(f1_score(y[b], pr[b], average='macro') > f1_score(y[b], ref[b], average='macro')
            for _, b in folds))
res = {
    'view_top12': {'single_seed': round(f_base, 4), 'seed_avg': round(f_avg, 4),
                   'delta_mean_fold': round(float(np.mean(folds_view)), 4),
                   'folds_ganhos': int(sum(d > 0 for d in folds_view))},
    'blend': {'sub13': round(f_ref, 4), 'with_top12_avg': round(f, 4),
              'delta': round(f - f_ref, 4), 'folds_ganhos': v,
              'adotar': bool((f - f_ref >= 0.002 and v >= 4) or
                             (f - f_ref >= 0.005 and v >= 3))},
}
print(json.dumps(res, indent=2), flush=True)
np.savez_compressed(f'{DATA}/exp_ordinal_top12_seedavg_oof.npz', proba=P_avg, y=y)
json.dump(res, open(f'{DATA}/exp_ordinal_top12_seedavg.json', 'w'), indent=2)
