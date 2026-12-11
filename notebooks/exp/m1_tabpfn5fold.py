"""M1 — honest 5-fold TabPFN as an extra family in the ordinal ensemble.

Pre-declared: blend weight 0.5, threshold 0.40, FAIXA_MINIMA floor, base 311.
The reference is the 311 three-family OOF from D1 (0.5063). TabPFN is fitted
per fold on the training part only; no public-leaderboard feedback.
Run: conda run -n daa python notebooks/exp/m1_tabpfn5fold.py
"""
import json
import os
import time

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold
from tabpfn import TabPFNClassifier

DATA = 'data'
OUT = f'{DATA}/exp_m1_tabpfn5fold.json'
tr = pd.read_csv(f'{DATA}/train_nb02.csv')
assert tr.shape[1] == 313
y = tr['AGE_RANGE'].to_numpy().astype(int)
fmin = tr['FAIXA_MINIMA'].to_numpy().astype(int)
X = tr.drop(columns=['PID', 'AGE_RANGE']).to_numpy(dtype=np.float64)
folds = list(StratifiedKFold(5, shuffle=True, random_state=42).split(X, y))
ref = np.load(f'{DATA}/exp_d1_probas311.npz')['oof_proba']


def decide(p, thr=0.40):
    pred = np.where(p.max(1) >= thr, p.argmax(1), (np.cumsum(p, axis=1) < 0.5).sum(1))
    return np.maximum(pred, fmin)


f_ref = float(f1_score(y, decide(ref), average='macro'))
print(f'reference 311 three-family = {f_ref:.4f}; TABPFN_TOKEN set: {bool(os.environ.get("TABPFN_TOKEN"))}',
      flush=True)
p_tab = np.zeros((len(y), 16))
t0 = time.time()
for i, (a, b) in enumerate(folds):
    m = TabPFNClassifier(device='cpu', n_estimators=2, random_state=42,
                         show_progress_bar=False, ignore_pretraining_limits=True)
    m.fit(X[a], y[a])
    p_tab[b] = m.predict_proba(X[b])
    print(f'fold {i}: {time.time()-t0:.0f}s acumulados', flush=True)
np.savez_compressed(f'{DATA}/exp_m1_tabpfn_proba.npz', proba=p_tab, y=y)

out = {'base': '311', 'blend': 0.5, 'threshold': 0.40,
       'reference_3family': round(f_ref, 4),
       'tabpfn_alone': round(float(f1_score(y, decide(p_tab), average='macro')), 4)}
blend = 0.5 * ref + 0.5 * p_tab
pred = decide(blend)
out['blend'] = round(float(f1_score(y, pred, average='macro')), 4)
out['delta_vs_reference'] = round(out['blend'] - f_ref, 4)
out['per_fold'] = [round(float(f1_score(y[b], pred[b], average='macro')), 4) for _, b in folds]
out['folds_won'] = int(sum(f1_score(y[b], pred[b], average='macro') >
                          f1_score(y[b], decide(ref)[b], average='macro') for _, b in folds))
out['tempo_s'] = round(time.time() - t0, 1)
json.dump(out, open(OUT, 'w'), indent=2)
print(json.dumps(out, indent=2), flush=True)
