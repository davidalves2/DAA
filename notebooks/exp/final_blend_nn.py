"""Does the calibrated NN view (nn_embed_reg, OOF 0.4225, log loss 1.465) help
the sub13 blend?

Reference: sub13 = ordinal + TabPFN + ordinal-top12 at 1/3 each, OOF 0.5171.
Weights fixed a priori (never tuned on OOF): give the NN a small share w and
split the rest equally between the three delivered views, for w = 0.10, 0.20,
0.25. Relaxed rule §15 against sub13, per fold.

Run: conda run -n daa python notebooks/exp/final_blend_nn.py
"""
import json

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold

from delivery import DATA_DIR, blend, decide, load_proba

DATA = DATA_DIR
tr = pd.read_csv(f'{DATA}/train_nb02_339.csv')
y = tr['AGE_RANGE'].to_numpy().astype(int)
fmin = tr['FAIXA_MINIMA'].to_numpy().astype(int)
pid = tr['PID'].to_numpy()
P = {
    'ordinal': load_proba(f'{DATA}/sub07_oof.npz', pid, key='oof_proba'),
    'tabpfn': load_proba(f'{DATA}/exp_m1b_tabpfn_proba.npz', y=y),
    'top12': load_proba(f'{DATA}/exp_ordinal_top12_oof.npz', y=y),
    'nn': load_proba(f'{DATA}/exp_nn_embed_reg_oof.npz', y=y),
}
folds = list(StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(len(y)), y))
ref = decide(blend(P, {'ordinal': 1 / 3, 'tabpfn': 1 / 3, 'top12': 1 / 3}), fmin)
f_ref = float(f1_score(y, ref, average='macro'))
print(f'sub13 reference: {f_ref:.4f}', flush=True)
res = {'referencia_sub13': round(f_ref, 4), 'variantes': []}
for w in (0.10, 0.20, 0.25):
    rest = (1 - w) / 3
    pesos = {'ordinal': rest, 'tabpfn': rest, 'top12': rest, 'nn': w}
    pred = decide(blend(P, pesos), fmin)
    f = float(f1_score(y, pred, average='macro'))
    v = sum(f1_score(y[b], pred[b], average='macro') >
            f1_score(y[b], ref[b], average='macro') for _, b in folds)
    r = {'variante': f'ord/tab/t12 {rest:.3f} + nn {w:.2f}', 'f1': round(f, 4),
         'delta': round(f - f_ref, 4), 'folds_ganhos': int(v),
         'adotar': bool((f - f_ref >= 0.002 and v >= 4) or (f - f_ref >= 0.005 and v >= 3))}
    res['variantes'].append(r)
    print(f"{r['variante']:34s} {f:.4f}  d={f - f_ref:+.4f}  folds={v}/5  "
          f"adotar={r['adotar']}", flush=True)
json.dump(res, open(f'{DATA}/exp_final_blend_nn.json', 'w'), indent=2)
