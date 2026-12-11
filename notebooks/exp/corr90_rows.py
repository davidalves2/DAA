"""C90 and R7 screens: global |r| >= 0.90 redundancy filter and removal of the 7 impossible rows.

Pre-registered in docs/plano_melhorias.md §12, before any execution.

Both decisions are computed once, before the split:
  - the filter is target-free (correlation between features only), so it does not
    look at AGE_RANGE at all;
  - the impossible-row set is the fixed list in data/impossiveis.json (NB04).
Rows are dropped from the training part only, so the NB18 holdout stays fixed
and the deltas are comparable.

Bar: +0.010 over the T0 baseline on the NB18 holdout.
Run: conda run -n daa python notebooks/exp/corr90_rows.py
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
THR = 0.90
OUT = f'{DATA}/exp_corr90_rows.json'

tr = pd.read_csv(f'{DATA}/train_nb02.csv')
assert tr.shape[1] == 313, 'C90/R7 exigem a base 311'
y = tr['AGE_RANGE'].to_numpy().astype(int)
COLS = tr.drop(columns=['PID', 'AGE_RANGE']).columns.tolist()
X = tr[COLS].to_numpy(dtype=np.float64)
z = np.load(f'{DATA}/nb18_split.npz')
itr, ite = z['itr'], z['ite']

pids = np.array(json.load(open(f'{DATA}/impossiveis.json'))['impossiveis'], dtype=float)
mask_imp = tr['PID'].isin(pids).to_numpy()
assert mask_imp.sum() == 7, 'esperadas 7 linhas impossiveis'
if mask_imp[ite].any():
    print(f'R7: {int(mask_imp[ite].sum())} linha impossivel no holdout, mantida na avaliacao', flush=True)


def xgb():
    return XGBClassifier(n_estimators=500, max_depth=6, learning_rate=0.05,
                         subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0,
                         tree_method='hist', n_jobs=-1, random_state=42,
                         eval_metric='mlogloss')


def filtrar(Xa, thr=THR):
    """Greedy |r| >= thr drop, computed once on all rows; tie-break is target-free.

    From each pair the column with fewer real answers (more negative sentinels)
    leaves; on a tie the later column leaves.
    """
    cob = (Xa >= 0).mean(axis=0)
    r = np.abs(np.corrcoef(Xa.T))
    np.fill_diagonal(r, 0.0)
    iu = np.triu_indices_from(r, k=1)
    pares = np.nan_to_num(r[iu])
    fora = set()
    for k in np.argsort(-pares):
        if pares[k] < thr:
            break
        a, b = iu[0][k], iu[1][k]
        if a in fora or b in fora:
            continue
        fora.add(a if (cob[a], -a) < (cob[b], -b) else b)
    return np.array([j for j in range(Xa.shape[1]) if j not in fora])


keep = filtrar(X)
assert 200 <= len(keep) <= len(COLS) and len(filtrar(X, 0.99)) >= len(keep), 'filtro invertido'
X90 = X[:, keep]
print(f'C90: {len(keep)} de {len(COLS)} features, {len(COLS) - len(keep)} removidas', flush=True)


def avaliar(nome, Xa, rows=False):
    t = time.time()
    a = itr[~mask_imp[itr]] if rows else itr
    m = xgb()
    m.fit(Xa[a], y[a], sample_weight=compute_sample_weight('balanced', y[a]))
    f = float(f1_score(y[ite], m.predict(Xa[ite]), average='macro'))
    print(f'{nome}: {f:.4f} ({time.time() - t:.0f}s, {Xa.shape[1]} features)', flush=True)
    return {'variante': nome, 'f1': round(f, 4), 'n_features': int(Xa.shape[1]),
            'n_treino': int(len(a))}


base = avaliar('T0 baseline', X)
res = {'BASE': base['f1'], 'BAR': BAR, 'THR': THR, 'variantes': [base]}
for nome, Xa, rows in [('C90 |r|>=0.90', X90, False),
                       ('R7 -7 impossiveis', X, True),
                       ('C90+R7', X90, True)]:
    r = avaliar(nome, Xa, rows)
    r['delta'] = round(r['f1'] - base['f1'], 4)
    r['passa_barra'] = bool(r['delta'] >= BAR)
    res['variantes'].append(r)

json.dump(res, open(OUT, 'w'), indent=2)
print(json.dumps(res, indent=2), flush=True)
