"""One-parameter prior adjustment of the TabPFN view before blending.

The ordinal and top-12 views are trained with balanced weights; TabPFN is fit
unweighted (m1_tabpfn5fold.py), so its implicit class prior is the natural one.
Averaging the two mixes priors. This divides the TabPFN probabilities by the
training prior^tau (tau=0: no change; tau=1: fully balanced), fits tau on four
folds and applies it to the fifth.

Run: conda run -n daa python notebooks/exp/prior_adjust.py
"""
import json

import numpy as np
from sklearn.metrics import f1_score

from delivery import DATA_DIR, adopt, decide, folds, load_base, load_proba, target

tr, _ = load_base('339')
y, fmin = target(tr)
pid = tr['PID'].to_numpy()
V = {
    'ordinal': np.clip(load_proba(f'{DATA_DIR}/sub07_oof.npz', pid, key='oof_proba'), 1e-9, None),
    'tabpfn': np.clip(load_proba(f'{DATA_DIR}/exp_m1b_tabpfn_proba.npz', y=y), 1e-9, None),
    'top12': np.clip(load_proba(f'{DATA_DIR}/exp_ordinal_top12_oof.npz', y=y), 1e-9, None),
}
folds = folds(y)


def ajustar(p, prior, tau):
    q = p / prior ** tau
    return q / q.sum(1, keepdims=True)


def blend(p_tab, tau, prior):
    return (V['ordinal'] + ajustar(p_tab, prior, tau) + V['top12']) / 3


Taus = np.arange(0.0, 1.51, 0.1)
base = decide((V['ordinal'] + V['tabpfn'] + V['top12']) / 3, fmin)
f_base = float(f1_score(y, base, average='macro'))
pred = np.zeros(len(y), dtype=int)
taus = []
for a, b in folds:
    prior = np.bincount(y[a], minlength=16) / len(a)
    prior = np.clip(prior, 1e-3, None)
    melhor, melhor_tau = -1, 0.0
    for tau in Taus:
        p = blend(V['tabpfn'], tau, prior)
        f = f1_score(y[a], decide(p[a], fmin[a]), average='macro')
        if f > melhor:
            melhor, melhor_tau = f, float(tau)
    taus.append(melhor_tau)
    pred[b] = decide(blend(V['tabpfn'], melhor_tau, prior)[b], fmin[b])
f = float(f1_score(y, pred, average='macro'))
v = sum(f1_score(y[b], pred[b], average='macro') >
        f1_score(y[b], base[b], average='macro') for _, b in folds)
res = {'sem_ajuste': round(f_base, 4), 'com_ajuste': round(f, 4),
       'delta': round(f - f_base, 4), 'folds_ganhos': int(v), 'taus': taus,
       'adotar': adopt(f - f_base, v)}
print(json.dumps(res), flush=True)
json.dump(res, open(f'{DATA_DIR}/exp_prior_adjust.json', 'w'), indent=2)
