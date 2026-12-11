"""D4 (fold-safe imputation) and D5 (O_ANSWERED upper-bound feature) screens.

Fold-safe: all imputation statistics are computed from the training part of
the NB18 split only. D5 uses only official questionnaire routing (no fit).
Pre-declared bar +0.010 over the T0 baseline.
Run: conda run -n daa python notebooks/exp/d4_d5_screen.py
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
OUT = f'{DATA}/exp_d4_d5_screen.json'
tr = pd.read_csv(f'{DATA}/train_nb02.csv')
y = tr['AGE_RANGE'].to_numpy().astype(int)
COLS = tr.drop(columns=['PID', 'AGE_RANGE']).columns.tolist()
X = tr[COLS].to_numpy(dtype=np.float64)
z = np.load(f'{DATA}/nb18_split.npz')
itr, ite = z['itr'], z['ite']


def xgb():
    return XGBClassifier(n_estimators=500, max_depth=6, learning_rate=0.05,
                         subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0,
                         tree_method='hist', n_jobs=-1, random_state=42,
                         eval_metric='mlogloss')


def avaliar(nome, Xa):
    t = time.time()
    m = xgb()
    m.fit(Xa[itr], y[itr], sample_weight=compute_sample_weight('balanced', y[itr]))
    f = float(f1_score(y[ite], m.predict(Xa[ite]), average='macro'))
    print(f'{nome}: {f:.4f} ({time.time()-t:.0f}s)', flush=True)
    return round(f, 4)


base = avaliar('T0 baseline', X)
res = {'BASE': base, 'BAR': BAR, 'variantes': []}


def reg(nome, f):
    d = round(f - base, 4)
    res['variantes'].append({'variante': nome, 'f1': f, 'delta': d, 'passa_barra': bool(d >= BAR)})


# D4 — imputacao estratificada fold-safe de "-2 = Sem resposta" em colunas
# numericas. "-1 = Nao aplicavel" e "-3" ficam intactos (sao routing).
num = [j for j, c in enumerate(COLS) if not c.endswith('_ESTADO')
       and not any(c.startswith(p + '_') for p in
                   ['NUTS2_AG', 'REGION', 'BIRTHPLACE', 'JOBISCO', 'LOCNACE', 'MAINSTAT', 'MARSTALEGAL', 'HATLEVEL'])]
# estrato: MAINSTAT como texto do NB01 (mesma ordem de PID)
nb01 = pd.read_csv(f'{DATA}/train_nb01.csv', keep_default_na=False, na_values=[''])
assert (nb01['PID'].to_numpy() == tr['PID'].to_numpy()).all()
strato = nb01['MAINSTAT'].to_numpy()
itr_mask = np.zeros(len(y), dtype=bool)
itr_mask[itr] = True
Xi = X.copy()
n_fills = 0
for j in num:
    col = X[:, j]
    for s in np.unique(strato[itr]):
        m_tr = itr_mask & (strato == s) & (col >= 0)
        if m_tr.sum() < 10:
            continue
        med = np.median(col[m_tr])
        alvo = np.flatnonzero((strato == s) & (col == -2))
        if len(alvo):
            Xi[alvo, j] = med
            n_fills += len(alvo)
flag = (Xi != X).any(axis=1).astype(float)
X4 = np.column_stack([Xi, flag])
print(f'D4: {n_fills} valores imputados, {int(flag.sum())} linhas com flag', flush=True)
reg('D4 + imputacao estratificada fold-safe', avaliar('D4', X4))

# D5 — O_ANSWERED: o bloco O so e perguntado ate aos 55 (female).
resp = (X[:, [COLS.index(c) for c in ['IN24', 'IN25', 'IN26'] if c in COLS]] >= 0).any(axis=1).astype(float)
print(f'D5: {resp.mean():.1%} com bloco O respondido', flush=True)
X5 = np.column_stack([X, resp])
reg('D5 + O_ANSWERED', avaliar('D5', X5))

# Composite pre-declarado (D10): D4 + D5 juntos, avaliado uma vez.
X45 = np.column_stack([X4, resp])
reg('D10 composite D4+D5', avaliar('D10', X45))

json.dump(res, open(OUT, 'w'), indent=2)
print(json.dumps(res, indent=2), flush=True)
