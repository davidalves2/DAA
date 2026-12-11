"""T/M/O screen and confirmation — pre-registered in docs/plano_melhorias.md §9.

H_T: X + T (tobacco, 5 cols) beats T0 by >= +0.010 on the fixed NB18 holdout.
H_M: replace N_NAO_APLICAVEL by the 4 domain N/A counts; same bar.
H_O: X + O (money caps/flags, 9 cols); same bar.
H_C: the single pre-declared composite C = X - N_NAO + T + M(4) + O; same bar.

Only screen passers spend a 5-fold. Adoption requires holdout >= +0.010 AND
5-fold >= +0.010 AND 5/5 folds; 4/5 is a recorded tendency, never adoption.
No leaderboard feedback. `train_nb02.csv` is read-only: blocks are in memory.

Run from the repo root: conda run -n daa python notebooks/exp/tmo_screen.py
"""

import json
import time

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.utils import compute_sample_weight
from xgboost import XGBClassifier

from tmo_features import build_M, build_O, build_T

DATA = 'data'
SEED = 42
BAR = 0.010
OUT_SCREEN = f'{DATA}/exp_tmo_screen.json'
OUT_CONF = f'{DATA}/exp_tmo_confirm.json'


def xgb():
    return XGBClassifier(
        n_estimators=500, max_depth=6, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0,
        tree_method='hist', random_state=SEED, n_jobs=-1,
        eval_metric='mlogloss',
    )


tr = pd.read_csv(f'{DATA}/train_nb02.csv')
assert tr.shape[1] == 313, 'tmo_screen exige a base 311 (313 colunas com PID e alvo)'
y = tr['AGE_RANGE'].to_numpy().astype(int)
COLS = tr.drop(columns=['PID', 'AGE_RANGE']).columns.tolist()
Xdf = tr[COLS]
X = Xdf.to_numpy(dtype=np.float64)

z = np.load(f'{DATA}/nb18_split.npz')
itr, ite = z['itr'], z['ite']
assert (len(itr), len(ite)) == (8769, 2193)

# --- pre-declared blocks -----------------------------------------------------
T = build_T(Xdf)
O = build_O(Xdf)
aplicar_M, colunas_M = build_M(Xdf)
M = aplicar_M(Xdf)
print(f'blocos T={T.shape[1]} M={M.shape[1]} O={O.shape[1]} '
      f'(M1+extra={M.to_numpy().sum():.0f} markers)', flush=True)
print('colunas por dominio:', {k: len(v) for k, v in colunas_M.items()}, flush=True)
print('medias M:', M.mean().round(3).to_dict(), flush=True)

SEM_NA = [c for c in COLS if c != 'N_NAO_APLICAVEL']
X_sem_na = Xdf[SEM_NA].to_numpy(dtype=np.float64)


def empilhar(*blocos):
    return np.column_stack([X_sem_na] + [b.to_numpy(dtype=np.float64) for b in blocos])


screens = {
    'T': ('T + tabaco (5)', np.column_stack([X, T.to_numpy(dtype=np.float64)])),
    'M': ('M + N/A por dominio (4, substitui N_NAO)', empilhar(M)),
    'O': ('O + caps/flags de moeda (9)', np.column_stack([X, O.to_numpy(dtype=np.float64)])),
    'C': ('C = T+M+O (composto pre-declarado)', empilhar(T, M, O)),
}
for nome, (_, Xa) in screens.items():
    assert Xa.shape[0] == len(y) and np.isfinite(Xa).all(), nome

# --- holdout screens ---------------------------------------------------------
def avaliar(nome, Xa):
    t0 = time.time()
    m = xgb()
    m.fit(Xa[itr], y[itr], sample_weight=compute_sample_weight('balanced', y[itr]))
    f = float(f1_score(y[ite], m.predict(Xa[ite]), average='macro'))
    print(f'{nome}: {f:.4f} ({time.time() - t0:.0f}s)', flush=True)
    return round(f, 4)


base = avaliar('T0 baseline', X)
res = {'BASE': base, 'BAR': BAR, 'variantes': []}
holdout_f1 = {}
for nome, (rotulo, Xa) in screens.items():
    f = avaliar(rotulo, Xa)
    holdout_f1[nome] = f
    delta = round(f - base, 4)
    res['variantes'].append({
        'variante': rotulo, 'f1': f, 'delta': delta,
        'passa_barra': bool(delta >= BAR),
    })

with open(OUT_SCREEN, 'w') as fh:
    json.dump(res, fh, indent=2)
print(json.dumps(res, indent=2), flush=True)

# --- 5-fold confirmation only for screen passers ----------------------------
passers = [k for k in screens if round(holdout_f1[k] - base, 4) >= BAR]
conf = {
    'base': '311', 'BAR': BAR, 'holdout_base': base,
    'model': 'XGB 500/6/0.05, balanced (igual ao ecra)',
    'candidates': {}, 'tempo_s': None,
}
if passers:
    folds = list(StratifiedKFold(5, shuffle=True, random_state=SEED).split(X, y))

    def cv_xgb(Xa, rotulo):
        pred = np.zeros(len(y), dtype=int)
        t0 = time.time()
        for a, b in folds:
            m = xgb()
            m.fit(Xa[a], y[a], sample_weight=compute_sample_weight('balanced', y[a]))
            pred[b] = m.predict(Xa[b])
        macro = float(f1_score(y, pred, average='macro'))
        per = [float(f1_score(y[b], pred[b], average='macro')) for _, b in folds]
        por_classe = f1_score(y, pred, average=None, labels=np.arange(16))
        piores = np.sort(np.round(por_classe, 4))[:3].tolist()
        print(f'{rotulo}: CV {macro:.4f} {[round(x, 4) for x in per]} '
              f'({time.time() - t0:.0f}s)', flush=True)
        return macro, per, piores

    t0 = time.time()
    f_base, per_base, piores_base = cv_xgb(X, 'baseline 311 (5-fold)')
    conf['baseline_cv'] = {
        'macro_f1': round(f_base, 4),
        'mean': round(float(np.mean(per_base)), 4),
        'sd': round(float(np.std(per_base, ddof=1)), 4),
        'per_fold': [round(x, 4) for x in per_base],
        'worst3': piores_base,
    }
    for k in passers:
        rotulo, Xa = screens[k]
        f_cv, per, piores = cv_xgb(Xa, f'{k} (5-fold)')
        deltas = [c - b for c, b in zip(per, per_base)]
        won = int(sum(d > 0 for d in deltas))
        d_cv = f_cv - f_base
        conf['candidates'][k] = {
            'variante': rotulo,
            'holdout_f1': holdout_f1[k],
            'holdout_delta': round(holdout_f1[k] - base, 4),
            'cv_macro_f1': round(f_cv, 4),
            'cv_mean': round(float(np.mean(per)), 4),
            'cv_sd': round(float(np.std(per, ddof=1)), 4),
            'cv_delta': round(d_cv, 4),
            'per_fold': [round(x, 4) for x in per],
            'delta_per_fold': [round(x, 4) for x in deltas],
            'folds_won': won,
            'worst3': piores,
            'adopt': bool(round(holdout_f1[k] - base, 4) >= BAR
                          and d_cv >= BAR and won == 5),
        }
    conf['tempo_s'] = round(time.time() - t0, 1)
else:
    print('Sem candidato acima da barra: 5-fold nao gasto (protocolo §0.2).', flush=True)

with open(OUT_CONF, 'w') as fh:
    json.dump(conf, fh, indent=2)
print(json.dumps(conf, indent=2), flush=True)
