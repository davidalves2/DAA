"""Temperature calibration of each view before blending (ordinal research note).

The delivered blend averages raw probabilities from views with different
calibration (ordinal, TabPFN, ordinal-top12, MoE). This fits one temperature per
view, out-of-fold: T for fold k is fitted on the other four folds' OOF
probabilities and applied to fold k, so the evaluation stays honest.

Run: conda run -n daa python notebooks/exp/calibrate_views.py
"""
import json

import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.metrics import f1_score, log_loss

from delivery import (DATA_DIR, adopt, blend, decide, folds, load_base, load_proba,
                      target)

tr, _ = load_base('339')
y, fmin = target(tr)
pid = tr['PID'].to_numpy()
views = {
    'ordinal': load_proba(f'{DATA_DIR}/sub07_oof.npz', pid, key='oof_proba'),
    'tabpfn': load_proba(f'{DATA_DIR}/exp_m1b_tabpfn_proba.npz', y=y),
    'top12': load_proba(f'{DATA_DIR}/exp_ordinal_top12_oof.npz', y=y),
}
views = {k: np.clip(v, 1e-9, None) for k, v in views.items()}
folds = folds(y)


def temp(p, T):
    z = np.log(p) / T
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def fit_T(p, yy):
    def nll(T):
        return log_loss(yy, temp(p, T), labels=np.arange(16))
    r = minimize_scalar(nll, bounds=(0.3, 5.0), method='bounded')
    return float(r.x)


esquemas = {
    'sub13 1/3': {'ordinal': 1 / 3, 'tabpfn': 1 / 3, 'top12': 1 / 3},
    '0.5 ord + 0.5 tab': {'ordinal': 0.5, 'tabpfn': 0.5},
}
res = {}
for nome, pesos in esquemas.items():
    base = decide(blend(views, pesos), fmin)
    f_base = float(f1_score(y, base, average='macro'))
    cal = np.zeros((len(y), 16))
    Ts = {k: [] for k in views}
    for a, b in folds:
        Pc = {}
        for k, p in views.items():
            T = fit_T(p[a], y[a])
            Ts[k].append(T)
            Pc[k] = temp(p[b], T)
        cal[b] = blend(Pc, pesos)
    pred = decide(cal, fmin)
    f_cal = float(f1_score(y, pred, average='macro'))
    v = sum(f1_score(y[b], pred[b], average='macro') >
            f1_score(y[b], base[b], average='macro') for _, b in folds)
    res[nome] = {'sem_calibracao': round(f_base, 4), 'com_calibracao': round(f_cal, 4),
                 'delta': round(f_cal - f_base, 4), 'folds_ganhos': int(v),
                 'T_medio': {k: round(float(np.mean(Ts[k])), 3) for k in views},
                 'adotar': adopt(f_cal - f_base, v)}
    print(nome, json.dumps(res[nome]), flush=True)

json.dump(res, open(f'{DATA_DIR}/exp_calibrate_views.json', 'w'), indent=2)
