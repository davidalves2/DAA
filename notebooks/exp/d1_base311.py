"""D1 — retrain the sub07 ordinal recipe on the 311 base and compare with 339.

Pre-declared decision (docs/plano_melhorias.md D1): same StratifiedKFold(5,
shuffle, seed=42), same seeds, same decision rule (argmax if max(p)>=0.40 else
median, then max(pred, FAIXA_MINIMA)). The 339 arm is read from the frozen
sub07_oof.npz, so only the 311 arm is retrained. No selection is performed, so
the holdout screen of protocol §0.2 does not apply to this single comparison.

Run from the repo root: conda run -n daa python notebooks/exp/d1_base311.py
"""
import json
import os
import time

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.utils import compute_sample_weight
from xgboost import XGBClassifier

DATA = 'data'
LIMIAR = 0.40
SEED = 42
OUT = os.path.join(DATA, 'exp_d1_base311.json')


def fh_proba(criar, Xtr, ytr, Xpv):
    """Frank & Hall: 15 binary 'faixa > k' questions -> 16 class probabilities."""
    pesos = compute_sample_weight('balanced', ytr)
    acima = np.zeros((len(Xpv), 15))
    for k in range(15):
        m = criar()
        m.fit(Xtr, (ytr > k).astype(int), sample_weight=pesos)
        acima[:, k] = m.predict_proba(Xpv)[:, 1]
    acima = np.minimum.accumulate(acima, axis=1)
    p = np.column_stack([1 - acima[:, 0], acima[:, :-1] - acima[:, 1:], acima[:, -1]])
    p = np.clip(p, 1e-6, None)
    return p / p.sum(axis=1, keepdims=True)


def xgb(sd):
    return XGBClassifier(n_estimators=300, learning_rate=0.05, max_depth=4,
                         min_child_weight=3, subsample=0.8, colsample_bytree=0.5,
                         n_jobs=-1, random_state=sd)


def lgbm(sd):
    return LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=15,
                          min_child_samples=20, subsample=0.8, subsample_freq=1,
                          colsample_bytree=0.5, reg_lambda=1, verbose=-1,
                          n_jobs=-1, random_state=sd)


def hgb(sd):
    return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05,
                                          max_leaf_nodes=15, min_samples_leaf=20,
                                          l2_regularization=1, early_stopping=False,
                                          random_state=sd)


def decide(proba, fmin):
    mediana = (np.cumsum(proba, axis=1) < 0.5).sum(axis=1)
    prev = np.where(proba.max(axis=1) >= LIMIAR, proba.argmax(axis=1), mediana)
    return np.maximum(prev, fmin)


tr = pd.read_csv(os.path.join(DATA, 'train_nb02.csv'))
assert tr.shape[1] == 313, 'D1 exige a base 311'
y = tr['AGE_RANGE'].to_numpy().astype(int)
fmin = tr['FAIXA_MINIMA'].to_numpy().astype(int)
X = tr.drop(columns=['PID', 'AGE_RANGE']).to_numpy(dtype=np.float64)
folds = list(StratifiedKFold(5, shuffle=True, random_state=SEED).split(X, y))

# Braço 339: probabilidades congeladas da sub07 (mesmas folds e sementes).
z = np.load(os.path.join(DATA, 'sub07_oof.npz'))
assert (z['pid'] == tr['PID'].to_numpy()).all(), 'PID da OOF 339 fora de ordem'
p339 = z['oof_proba']
f339 = f1_score(y, decide(p339, fmin), average='macro')

# Braço 311: reproduzir exatamente as três famílias ordinais.
FAMILIAS = {'XGBoost': (xgb, [42, 1, 2, 3, 4]),
            'LightGBM': (lgbm, [42, 1, 2, 3]),
            'HGB': (hgb, [42, 1])}

resultado = {'base311': {}, 'base339_referencia': round(float(f339), 4),
             'protocolo': 'SKF(5,shuffle,42); argmax se max(p)>=0.40 senao mediana; piso FAIXA_MINIMA',
             'folds': []}
probas = []
t0 = time.time()
for nome, (criar, sementes) in FAMILIAS.items():
    p = np.zeros((len(y), 16))
    for sd in sementes:
        for a, b in folds:
            p[b] += fh_proba(lambda: criar(sd), X[a], y[a], X[b]) / len(sementes)
    probas.append(p)
    print(f'{nome}: {time.time() - t0:.0f}s acumulados', flush=True)
    resultado['base311'][nome] = round(float(f1_score(y, decide(p, fmin), average='macro')), 4)

p311 = np.mean(probas, axis=0)
np.savez_compressed(os.path.join(DATA, 'exp_d1_probas311.npz'),
                    oof_proba=p311, y=y, pid=tr['PID'].to_numpy())
for nome, p in [('3-familhas', p311)]:
    pred = decide(p, fmin)
    resultado['base311'][nome] = round(float(f1_score(y, pred, average='macro')), 4)
    resultado['folds'] = [round(float(f1_score(y[b], pred[b], average='macro')), 4) for _, b in folds]
    resultado['base311']['argmax_share'] = round(float((p.max(axis=1) >= LIMIAR).mean()), 4)

resultado['delta_311_menos_339'] = round(resultado['base311']['3-familhas'] - f339, 4)
resultado['tempo_s'] = round(time.time() - t0, 1)
with open(OUT, 'w') as f:
    json.dump(resultado, f, indent=2)
print(json.dumps(resultado, indent=2), flush=True)
