"""Seed-averaged TabPFN view (OOF + test) and blend gate against sub13.

The delivered TabPFN view is one fit: n_estimators=2, random_state=42 (the
library default for n_estimators is 'auto', much larger). This adds fits with
seeds TPFN_SEEDS and averages the probabilities with the existing seed-42 fit —
variance reduction over 2*(1+len(SEEDS)) internal ensemble members, not seed
selection. Then it gates the sub13 blend with the averaged view.

Env:
  TPFN_SEEDS=0,1,2     extra seeds (default)
  TPFN_NEST=2          n_estimators per fit (default 2, same as the existing view)
  TPFN_DEVICE=cuda     device (default: cuda if available else cpu)
  TPFN_SKIP_OOF=1      skip the 5-fold OOF (test only)
  TPFN_SKIP_TEST=1     skip the full-train test prediction (OOF only)

CPU timing: ~97 min per seed for the OOF + ~25 min for the test. A CUDA GPU is
much faster. Outputs: exp_tabpfn_seedavg_{oof,test}.npz and
exp_tabpfn_seedavg.json.

Run: PYTHONPATH=notebooks/exp conda run -n daa python notebooks/exp/tabpfn_seedavg.py
"""
import json
import os
import time

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold
from tabpfn import TabPFNClassifier

from delivery import DATA_DIR, blend, decide, load_proba

DATA = DATA_DIR
SEEDS = [int(s) for s in os.environ.get('TPFN_SEEDS', '0,1,2').split(',')]
NEST = int(os.environ.get('TPFN_NEST', '2'))
DEV = os.environ.get('TPFN_DEVICE') or ('cuda' if torch.cuda.is_available() else 'cpu')
tr = pd.read_csv(f'{DATA}/train_nb02_339.csv')
y = tr['AGE_RANGE'].to_numpy().astype(int)
fmin = tr['FAIXA_MINIMA'].to_numpy().astype(int)
COLS = [c for c in tr.columns if c not in ('PID', 'AGE_RANGE')]
X = tr[COLS].to_numpy(dtype=np.float64)


def tab(seed):
    return TabPFNClassifier(device=DEV, n_estimators=NEST, random_state=seed,
                            show_progress_bar=False, ignore_pretraining_limits=True)


res = {'seeds_extra': SEEDS, 'n_estimators': NEST, 'device': DEV}
t0 = time.time()

if os.environ.get('TPFN_SKIP_OOF') != '1':
    base = load_proba(f'{DATA}/exp_m1b_tabpfn_proba.npz', y=y)
    folds = list(StratifiedKFold(5, shuffle=True, random_state=42).split(X, y))
    soma = base.copy()
    for seed in SEEDS:
        P = np.zeros((len(y), 16))
        for a, b in folds:
            m = tab(seed)
            m.fit(X[a], y[a])
            P[b] = m.predict_proba(X[b])
        soma += P
        print(f'oof seed {seed} ok ({time.time() - t0:.0f}s)', flush=True)
    P_avg = soma / (1 + len(SEEDS))
    f_base = float(f1_score(y, decide(base, fmin), average='macro'))
    f_avg = float(f1_score(y, decide(P_avg, fmin), average='macro'))
    dv = [float(f1_score(y[b], decide(P_avg, fmin)[b], average='macro')) -
          float(f1_score(y[b], decide(base, fmin)[b], average='macro')) for _, b in folds]
    res['view'] = {'single': round(f_base, 4), 'seed_avg': round(f_avg, 4),
                   'delta_mean_fold': round(float(np.mean(dv)), 4),
                   'folds_ganhos': int(sum(d > 0 for d in dv))}

    P = {
        'ordinal': load_proba(f'{DATA}/sub07_oof.npz', tr['PID'].to_numpy(), key='oof_proba'),
        'tabpfn': base,
        'top12': load_proba(f'{DATA}/exp_ordinal_top12_oof.npz', y=y),
        'tabpfn_avg': P_avg,
    }
    if os.path.exists(f'{DATA}/exp_ordinal_top12_seedavg_oof.npz'):
        P['top12_avg'] = load_proba(f'{DATA}/exp_ordinal_top12_seedavg_oof.npz', y=y)
    ref = decide(blend({'ordinal': P['ordinal'], 'tabpfn': P['tabpfn'], 'top12': P['top12']},
                       {'ordinal': 1 / 3, 'tabpfn': 1 / 3, 'top12': 1 / 3}), fmin)
    f_ref = float(f1_score(y, ref, average='macro'))
    res['blend_sub13'] = round(f_ref, 4)
    res['blend_variantes'] = []
    for nome, pk, tk in [('tab_avg + top12', 'tabpfn_avg', 'top12'),
                         ('tab_avg + top12_avg', 'tabpfn_avg', 'top12_avg')]:
        if tk not in P:
            continue
        pr = decide(blend({'ordinal': P['ordinal'], 'tabpfn': P[pk], 'top12': P[tk]},
                          {'ordinal': 1 / 3, 'tabpfn': 1 / 3, 'top12': 1 / 3}), fmin)
        f = float(f1_score(y, pr, average='macro'))
        v = int(sum(f1_score(y[b], pr[b], average='macro') >
                    f1_score(y[b], ref[b], average='macro') for _, b in folds))
        r = {'variante': nome, 'f1': round(f, 4), 'delta': round(f - f_ref, 4),
             'folds_ganhos': v,
             'adotar': bool((f - f_ref >= 0.002 and v >= 4) or (f - f_ref >= 0.005 and v >= 3))}
        res['blend_variantes'].append(r)
        print(r, flush=True)
    np.savez_compressed(f'{DATA}/exp_tabpfn_seedavg_oof.npz', proba=P_avg, y=y)

if os.environ.get('TPFN_SKIP_TEST') != '1':
    te = pd.read_csv(f'{DATA}/test_nb02_339.csv')
    Xt = te[COLS].to_numpy(dtype=np.float64)
    pbase = np.load(f'{DATA}/exp_tabpfn_test_proba.npz')['proba']
    assert pbase.shape[0] == len(Xt)
    soma = pbase.copy()
    for seed in SEEDS:
        m = tab(seed)
        m.fit(X, y)
        soma += m.predict_proba(Xt)
        print(f'test seed {seed} ok ({time.time() - t0:.0f}s)', flush=True)
    ptest = soma / (1 + len(SEEDS))
    np.savez_compressed(f'{DATA}/exp_tabpfn_seedavg_test.npz', proba=ptest,
                        pid=te['PID'].to_numpy())
    res['test_saved'] = True

print(json.dumps(res, indent=2), flush=True)
json.dump(res, open(f'{DATA}/exp_tabpfn_seedavg.json', 'w'), indent=2)
