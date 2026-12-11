"""D2 + D3 — NB18-style holdout screens on the 311 base.

D2: single-feature ablation of IDADE_MINIMA / FAIXA_MINIMA (0.98 correlated).
D3: add N_NAO_APLICAVEL_FULL (all -1/-3 markers + nominal NA dummies) next to
    the current N_NAO_APLICAVEL, which counts only 177 ordinal columns.

Pre-declared bar: +0.010 over T0 baseline. Only variants passing it go to 5-fold.
Run: conda run -n daa python notebooks/exp/d2_d3_screen.py
"""
import json
import time

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.utils import compute_sample_weight
from xgboost import XGBClassifier

DATA = 'data'
BAR = 0.010
OUT = f'{DATA}/exp_d2_d3_screen.json'

tr = pd.read_csv(f'{DATA}/train_nb02.csv')
assert tr.shape[1] == 313
y = tr['AGE_RANGE'].to_numpy().astype(int)
COLS = tr.drop(columns=['PID', 'AGE_RANGE']).columns.tolist()
X = tr[COLS].to_numpy(dtype=np.float64)
z = np.load(f'{DATA}/nb18_split.npz')
itr, ite = z['itr'], z['ite']


def xgb():
    return XGBClassifier(n_estimators=500, max_depth=6, learning_rate=0.05,
                         subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0,
                         tree_method='hist', random_state=42, n_jobs=-1,
                         eval_metric='mlogloss')


def avaliar(nome, Xa):
    t0 = time.time()
    m = xgb()
    m.fit(Xa[itr], y[itr], sample_weight=compute_sample_weight('balanced', y[itr]))
    f = f1_score(y[ite], m.predict(Xa[ite]), average='macro')
    print(f'{nome}: {f:.4f} ({time.time()-t0:.0f}s)', flush=True)
    return round(float(f), 4)


base = avaliar('T0 baseline', X)
res = {'BASE': base, 'BAR': BAR, 'variantes': []}


def registar(nome, valor):
    delta = round(valor - base, 4)
    res['variantes'].append({'variante': nome, 'f1': valor, 'delta': delta,
                             'passa_barra': bool(delta >= BAR)})


# D2 — ablacao das features de idade minima (sem correcao pos-previsao).
for nome, drop in [
    ('D2 sem IDADE_MINIMA e FAIXA_MINIMA', ['IDADE_MINIMA', 'FAIXA_MINIMA']),
    ('D2 so IDADE_MINIMA', ['FAIXA_MINIMA']),
    ('D2 so FAIXA_MINIMA', ['IDADE_MINIMA']),
]:
    keep = [c for c in COLS if c not in drop]
    registar(nome, avaliar(nome, tr[keep].to_numpy(dtype=np.float64)))

# D3 — contagem completa de marcadores "Nao aplicavel".
na_num = (X == -1).sum(axis=1)
na_special = (X == -3).sum(axis=1)
nominais = [c for c in COLS if 'Não aplicável' in c]
na_nom = sum((tr[c].to_numpy() == 1).astype(float) for c in nominais)
full = na_num + na_nom + na_special
atual = tr['N_NAO_APLICAVEL'].to_numpy(dtype=float)
print(f'N_NAO_APLICAVEL: atual media {atual.mean():.2f}, completo media {full.mean():.2f}, '
      f'corr {np.corrcoef(atual, full)[0,1]:.3f}, colunas nominais NA {len(nominais)}', flush=True)
for nome, feat in [('D3 + N_NAO_APLICAVEL_FULL', full),
                   ('D3 substitui por FULL', full)]:
    Xn = X.copy() if 'substitui' not in nome else X.copy()
    if 'substitui' in nome:
        Xn[:, COLS.index('N_NAO_APLICAVEL')] = feat
    else:
        Xn = np.column_stack([Xn, feat])
    registar(nome, avaliar(nome, Xn))

with open(OUT, 'w') as f:
    json.dump(res, f, indent=2)
print(json.dumps(res, indent=2), flush=True)
