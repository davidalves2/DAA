"""TabPFN trained on the full 339 training set -> test probabilities.

The M1b screen (docs/plano_melhorias §9) fitted TabPFN inside each fold and
blended it with the ordinal families: +0.0056, 5/5 folds. This produces the
test-side probabilities needed to turn that candidate into a submission.

≈20-25 min on CPU (the 5-fold OOF took ~97 min).

Run: conda run -n daa python notebooks/exp/tabpfn_test.py
"""
import time

import numpy as np
import pandas as pd
from tabpfn import TabPFNClassifier

DATA = 'data'
tr = pd.read_csv(f'{DATA}/train_nb02_339.csv')
te = pd.read_csv(f'{DATA}/test_nb02_339.csv')
y = tr['AGE_RANGE'].to_numpy().astype(int)
COLS = [c for c in tr.columns if c not in ('PID', 'AGE_RANGE')]
X = tr[COLS].to_numpy(dtype=np.float64)
Xt = te[COLS].to_numpy(dtype=np.float64)

t = time.time()
m = TabPFNClassifier(device='cpu', n_estimators=2, random_state=42,
                     show_progress_bar=False, ignore_pretraining_limits=True)
m.fit(X, y)
print(f'fit ok ({time.time() - t:.0f}s), a prever {len(Xt)} linhas', flush=True)
p = m.predict_proba(Xt)
np.savez_compressed(f'{DATA}/exp_tabpfn_test_proba.npz', proba=p,
                    pid=te['PID'].to_numpy())
print(f'guardado data/exp_tabpfn_test_proba.npz {p.shape} ({time.time() - t:.0f}s)',
      flush=True)
