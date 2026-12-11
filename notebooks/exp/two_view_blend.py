"""Two-view blend of the frozen 339 and 311 ordinal OOFs (no refits).

Single pre-declared comparison on the same 5 folds: average the two 3-family
probability views at 0.5/0.5 and apply the same decision rule. No selection.
Run: conda run -n daa python notebooks/exp/two_view_blend.py
"""
import json

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

DATA = 'data'
tr = pd.read_csv(f'{DATA}/train_nb02.csv')
y = tr['AGE_RANGE'].to_numpy().astype(int)
fmin = tr['FAIXA_MINIMA'].to_numpy().astype(int)
p339 = np.load(f'{DATA}/sub07_oof.npz')['oof_proba']
d1 = np.load(f'{DATA}/exp_d1_probas311.npz')
p311 = d1['oof_proba']
assert (d1['pid'] == tr['PID'].to_numpy()).all()


def decide(p, thr=0.40):
    pred = np.where(p.max(1) >= thr, p.argmax(1), (np.cumsum(p, axis=1) < 0.5).sum(1))
    return np.maximum(pred, fmin)


folds = list(__import__('sklearn.model_selection', fromlist=['StratifiedKFold'])
             .StratifiedKFold(5, shuffle=True, random_state=42).split(p311, y))
out = {}
for name, p in [('339', p339), ('311', p311), ('blend 0.5', 0.5 * p339 + 0.5 * p311)]:
    pred = decide(p)
    out[name] = {'macro_f1': round(float(f1_score(y, pred, average='macro')), 4),
                 'per_fold': [round(float(f1_score(y[b], pred[b], average='macro')), 4) for _, b in folds]}
    print(name, out[name], flush=True)
out['delta_vs_339'] = round(out['blend 0.5']['macro_f1'] - out['339']['macro_f1'], 4)
out['delta_vs_311'] = round(out['blend 0.5']['macro_f1'] - out['311']['macro_f1'], 4)
json.dump(out, open(f'{DATA}/exp_two_view.json', 'w'), indent=2)
print(json.dumps(out, indent=2), flush=True)
