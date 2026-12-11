"""Confirm the GA feature-block candidate on the full 5-fold CV.

The candidate was selected using ONLY the inner split of the outer-training
portion; this is a single confirmatory evaluation, not a selection step.
Run: conda run -n daa python notebooks/exp/ga_confirm.py
"""
import json
import time

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.utils import compute_sample_weight
from xgboost import XGBClassifier

DATA = 'data'
tr = pd.read_csv(f'{DATA}/train_nb02.csv')
y = tr['AGE_RANGE'].to_numpy().astype(int)
COLS = tr.drop(columns=['PID', 'AGE_RANGE']).columns.tolist()
X = tr[COLS].to_numpy(dtype=np.float64)
res = json.load(open(f'{DATA}/exp_evo_search.json'))
dropped = set(res['GA']['dropped_blocks'])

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
keep = []
for c in COLS:
    if not any(pred(c) and name in dropped for name, pred in BLOCKS.items()):
        keep.append(COLS.index(c))

folds = list(StratifiedKFold(5, shuffle=True, random_state=42).split(X, y))
out = {'dropped_blocks': sorted(dropped), 'features': len(keep), 'folds': []}
t0 = time.time()
for label, cols in [('GA candidate', keep), ('baseline 311', list(range(len(COLS))))]:
    pred = np.zeros(len(y), dtype=int)
    for a, b in folds:
        m = XGBClassifier(n_estimators=200, max_depth=5, learning_rate=0.08,
                          subsample=0.8, colsample_bytree=0.7, reg_lambda=1.0,
                          tree_method='hist', n_jobs=-1, random_state=42,
                          eval_metric='mlogloss')
        m.fit(X[np.ix_(a, cols)], y[a], sample_weight=compute_sample_weight('balanced', y[a]))
        pred[b] = m.predict(X[np.ix_(b, cols)])
    f = float(f1_score(y, pred, average='macro'))
    per = [round(float(f1_score(y[b], pred[b], average='macro')), 4) for _, b in folds]
    out[label] = {'macro_f1': round(f, 4), 'per_fold': per}
    print(f'{label}: {f:.4f} {per} ({time.time()-t0:.0f}s)', flush=True)
out['delta'] = round(out['GA candidate']['macro_f1'] - out['baseline 311']['macro_f1'], 4)
out['folds_won'] = int(sum(a > b for a, b in zip(out['GA candidate']['per_fold'],
                                                  out['baseline 311']['per_fold'])))
out['tempo_s'] = round(time.time() - t0, 1)
json.dump(out, open(f'{DATA}/exp_ga_confirm.json', 'w'), indent=2)
print(json.dumps(out, indent=2), flush=True)
