"""M1b — pre-declared companion of M1 on the 339 (delivery) base.

Same recipe, same blend weight 0.5, same threshold 0.40, same folds. The
reference is the frozen sub07 339 OOF (0.5087). Decision rule: adopt only if
delta >= +0.010 AND 5/5 folds, exactly as in M1. No other candidate is tried.
Run: conda run -n daa python notebooks/exp/m1b_tabpfn339.py
"""
import json
import time

import numpy as np
from sklearn.metrics import f1_score
from tabpfn import TabPFNClassifier

from delivery import (DATA_DIR, adopt, blend, decide, feature_cols, folds,
                      load_base, load_proba, save_proba, target)

OUT = DATA_DIR / 'exp_m1b_tabpfn339.json'
tr, _ = load_base('339')
y, fmin = target(tr)
X = tr[feature_cols(tr)].to_numpy(dtype=np.float64)
folds = folds(y)
ref = load_proba(DATA_DIR / 'sub07_oof.npz', tr['PID'].to_numpy(), key='oof_proba')

f_ref = float(f1_score(y, decide(ref, fmin), average='macro'))
print(f'reference 339 three-family = {f_ref:.4f}', flush=True)
p_tab = np.zeros((len(y), 16))
t0 = time.time()
for i, (a, b) in enumerate(folds):
    m = TabPFNClassifier(device='cpu', n_estimators=2, random_state=42,
                         show_progress_bar=False, ignore_pretraining_limits=True)
    m.fit(X[a], y[a])
    p_tab[b] = m.predict_proba(X[b])
    print(f'fold {i}: {time.time()-t0:.0f}s acumulados', flush=True)
save_proba(DATA_DIR / 'exp_m1b_tabpfn_proba.npz', p_tab, y=y)

p_blend = blend({'ref': ref, 'tab': p_tab}, {'ref': 0.5, 'tab': 0.5})
pred = decide(p_blend, fmin)
out = {'base': '339', 'blend': 0.5, 'threshold': 0.40,
       'reference_3family': round(f_ref, 4),
       'tabpfn_alone': round(float(f1_score(y, decide(p_tab, fmin), average='macro')), 4),
       'blend_f1': round(float(f1_score(y, pred, average='macro')), 4)}
out['delta_vs_reference'] = round(out['blend_f1'] - f_ref, 4)
out['per_fold'] = [round(float(f1_score(y[b], pred[b], average='macro')), 4) for _, b in folds]
out['folds_won'] = int(sum(f1_score(y[b], pred[b], average='macro') >
                          f1_score(y[b], decide(ref, fmin)[b], average='macro') for _, b in folds))
out['adopt'] = adopt(out['delta_vs_reference'], out['folds_won'], relaxed=False)
out['tempo_s'] = round(time.time() - t0, 1)
json.dump(out, open(OUT, 'w'), indent=2)
print(json.dumps(out, indent=2), flush=True)
