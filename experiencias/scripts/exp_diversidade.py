"""Experiências de 28/11/2026 (registo_experiencias.md, secção 22).

a) Ruído da tabela pública do Kaggle (subamostras de ~30% do teste).
b) Modelos de outra família (Regressão Logística, MLP) na média da submissão 7.
c) Score do Isolation Forest como feature do modelo ordinal.

Mesmas 5 partes do Notebook 3; limiar da mediana escolhido nas 4 partes de treino.
Precisa das previsões fora da amostra guardadas pelo Notebook 3 (oof_ordinal_lgbm_hgb.csv)
e pelo Notebook 4 (previsoes_oof_nb04.csv).

Correr a partir da raiz do projeto:  python experiencias/scripts/exp_diversidade.py   (~3 min)
"""
import os
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

warnings.filterwarnings('ignore')

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'data')
df = pd.read_csv(os.path.join(DATA_DIR, 'train_nb02.csv'), index_col='PID')
X, y = df.drop(columns='AGE_RANGE'), df['AGE_RANGE']
assert X.shape[1] == 339
faixa_min = X['FAIXA_MINIMA'].values
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
partes = list(cv.split(X, y))
LIMIARES = [0.30, 0.35, 0.40, 0.45, 0.50, 0.55]


def mediana(p):
    return (np.cumsum(p, 1) < 0.5).sum(1)


def combinar(p, alt, t):
    return np.maximum(np.where(p.max(1) >= t, p.argmax(1), alt), faixa_min)


def aninhado(p):
    """Limiar escolhido nas 4 partes de treino e aplicado à 5.ª."""
    alt = mediana(p)
    prev = np.zeros(len(y), int)
    for tr, va in partes:
        f = {t: f1_score(y.iloc[tr], combinar(p, alt, t)[tr], average='macro') for t in LIMIARES}
        prev[va] = combinar(p, alt, max(f, key=f.get))[va]
    return prev


def relatorio(nome, prev, ref=None):
    por = [f1_score(y.iloc[v], prev[v], average='macro') for _, v in partes]
    txt = f'{nome:<45} {f1_score(y, prev, average="macro"):.4f}  partes {np.round(por, 3)}'
    if ref is not None:
        d = np.array(por) - np.array([f1_score(y.iloc[v], ref[v], average='macro') for _, v in partes])
        txt += f'  ganha em {int((d > 0).sum())}/5'
    print(txt, flush=True)


# --- Referência: submissão 7 (probabilidades fora da amostra guardadas pelos Notebooks 3 e 4) ---
oof = pd.read_csv(os.path.join(DATA_DIR, 'previsoes_oof_nb04.csv'), index_col='PID')
oof.index = oof.index.astype(int)
p_xgb = oof.loc[X.index, [f'P_{k}' for k in range(16)]].values
o = pd.read_csv(os.path.join(DATA_DIR, 'oof_ordinal_lgbm_hgb.csv'), index_col='PID').loc[X.index]
p_lgbm = o[[f'LightGBM_{k}' for k in range(16)]].values
p_hgb = o[[f'HGB_{k}' for k in range(16)]].values
p3 = (p_xgb + p_lgbm + p_hgb) / 3
ref = aninhado(p3)
relatorio('Referência sub07 (média dos 3 + mediana)', ref)

# --- a) Ruído da tabela pública: 30% do teste ~ 1097 pessoas ---
rng = np.random.default_rng(0)
amostras = [f1_score(y.values[i], ref[i], average='macro')
            for i in (rng.choice(len(y), 1097, replace=False) for _ in range(2000))]
print(f'\nRuído da tabela pública (subamostras de 1097): média {np.mean(amostras):.4f}, '
      f'desvio {np.std(amostras):.4f}, intervalo 95% [{np.percentile(amostras, 2.5):.3f}; '
      f'{np.percentile(amostras, 97.5):.3f}]', flush=True)
print(f'P(público >= 0,52 com o mesmo modelo) = {np.mean(np.array(amostras) >= 0.515):.2f} (arredondado a 0,52)\n')


# --- b) Modelos de outra família (16 faixas diretas) ---
def oof_modelo(criar, pesos=True):
    p = np.zeros((len(y), 16))
    t0 = time.time()
    for tr, va in partes:
        m = criar()
        kw = {}
        if pesos:
            kw[m.steps[-1][0] + '__sample_weight'] = compute_sample_weight('balanced', y.iloc[tr])
        m.fit(X.iloc[tr], y.iloc[tr], **kw)
        p[va] = m.predict_proba(X.iloc[va])
    print(f'   ({time.time() - t0:.0f} s)', flush=True)
    return p


print('Logística (StandardScaler + C=0.01, pesos balanced)...', flush=True)
p_log = oof_modelo(lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.01, max_iter=2000)))
relatorio('Logística sozinha (+ mediana)', aninhado(p_log))
print('MLP (StandardScaler + 1 camada de 64, early stopping)...', flush=True)
p_mlp = np.mean([oof_modelo(lambda s=s: make_pipeline(StandardScaler(), MLPClassifier(
    hidden_layer_sizes=(64,), alpha=1e-2, early_stopping=True, max_iter=300, random_state=s)), pesos=False)
    for s in [42, 1, 2]], axis=0)
relatorio('MLP sozinha, 3 sementes (+ mediana)', aninhado(p_mlp))

for nome, p_extra in [('Logística', p_log), ('MLP', p_mlp)]:
    for w in [0.1, 0.2, 0.3]:
        relatorio(f'sub07 + {nome} (peso {w})', aninhado((1 - w) * p3 + w * p_extra), ref)
for w in [0.1, 0.2]:
    relatorio(f'sub07 + Logística + MLP (peso {w} cada)', aninhado((1 - 2 * w) * p3 + w * p_log + w * p_mlp), ref)


# --- c) Isolation Forest como feature (score calculado só com o treino de cada parte) ---
def ordinal_xgb(Xtr, ytr, Xva, s):
    pesos = compute_sample_weight('balanced', ytr)
    acima = np.zeros((len(Xva), 15))
    for k in range(15):
        m = XGBClassifier(n_estimators=300, learning_rate=0.05, max_depth=4, min_child_weight=3, subsample=0.8,
                          colsample_bytree=0.5, n_jobs=-1, random_state=s)
        m.fit(Xtr, (ytr > k).astype(int), sample_weight=pesos)
        acima[:, k] = m.predict_proba(Xva)[:, 1]
    acima = np.minimum.accumulate(acima, 1)
    p = np.clip(np.column_stack([1 - acima[:, 0], acima[:, :-1] - acima[:, 1:], acima[:, -1]]), 1e-6, None)
    return p / p.sum(1, keepdims=True)


print('\nOrdinal XGB 1 semente: base vs + score do Isolation Forest...', flush=True)
p_base = np.zeros((len(y), 16))
p_iso = np.zeros((len(y), 16))
t0 = time.time()
for tr, va in partes:
    Xtr, Xva = X.values[tr], X.values[va]
    p_base[va] = ordinal_xgb(Xtr, y.values[tr], Xva, 42)
    iso = IsolationForest(n_estimators=300, random_state=42).fit(Xtr)
    Xtr2 = np.column_stack([Xtr, iso.score_samples(Xtr)])
    Xva2 = np.column_stack([Xva, iso.score_samples(Xva)])
    p_iso[va] = ordinal_xgb(Xtr2, y.values[tr], Xva2, 42)
print(f'   ({time.time() - t0:.0f} s)')
b = aninhado(p_base)
relatorio('Ordinal XGB 1 semente (+ mediana)', b)
relatorio('Ordinal XGB 1 semente + Isolation Forest', aninhado(p_iso), b)
print('FIM')
