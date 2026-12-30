"""Testes complementares para o relatório (registo_experiencias.md, secção 24).

a) Dependência do modelo face ao corte dos 55 anos: Gradient Boosting do Notebook 2 (secção 7)
   treinado com todas as features, sem o bloco de perguntas feitas só a partir dos 55,
   e sem esse bloco nem a idade mínima.
b) Sensibilidade do limiar de anomalias do Notebook 4 (secção 4.2): nº de pessoas sinalizadas
   com P_DECLARADA < 1%, 2,5%, 5% e 10%.
c) Efeito da correção pela idade mínima no modelo final (submissão 14).

Mesmas 5 partes do Notebook 3. Usa as previsões fora da amostra guardadas pelos Notebooks 3 e 4
(oof_ordinal_lgbm_hgb.csv e previsoes_oof_nb04.csv), pelo que b) e c) dão o mesmo resultado
em qualquer computador; a) treina modelos e pode variar ligeiramente com outras versões das bibliotecas.

Correr a partir da raiz do projeto:  python experiencias/scripts/testes_relatorio.py   (~3 min)
"""
import os
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

warnings.filterwarnings('ignore')
pd.set_option('display.width', 200)

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'data')
df = pd.read_csv(os.path.join(DATA_DIR, 'train_nb02.csv'), index_col='PID')
X, y = df.drop(columns='AGE_RANGE'), df['AGE_RANGE']
assert X.shape[1] == 339
faixa_min = X['FAIXA_MINIMA'].values
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
partes = list(cv.split(X, y))


def resumo(nome, prev, n_features=None):
    distancia = np.abs(prev - y.values)
    linha = {'Experiência': nome}
    if n_features is not None:
        linha['Nº features'] = n_features
    linha.update({'Macro F1': f1_score(y, prev, average='macro'),
                  'Acerto exato (%)': (distancia == 0).mean() * 100,
                  'A ≤ 1 faixa (%)': (distancia <= 1).mean() * 100,
                  'Erros ≥ 3 faixas': int((distancia >= 3).sum()),
                  'Erros que cruzam os 55': int(((prev >= 9) != (y.values >= 9)).sum())})
    return linha


# ---------------------------------------------------------------------------------------------
# a) Dependência do corte dos 55 anos (Gradient Boosting da secção 7 do Notebook 2, sem correção)
# ---------------------------------------------------------------------------------------------
BLOCO_55 = [c for c in X.columns if c.startswith(('HA1', 'HA2', 'HA3', 'PC'))] + ['IN15']
DERIVADAS_55 = ['N_DIFICULDADES', 'N_NAO_APLICAVEL']          # features do Notebook 2 que resumem o bloco
IDADE = ['IDADE_MINIMA', 'FAIXA_MINIMA']
assert 'HATLEVEL' not in BLOCO_55 and len(BLOCO_55) == 17

PARAMS_GB = {'min_samples_leaf': 20, 'max_leaf_nodes': 15, 'learning_rate': 0.05, 'l2_regularization': 1}  # NB2, secção 7
gb = HistGradientBoostingClassifier(max_iter=500, early_stopping=True, validation_fraction=0.1, n_iter_no_change=20,
                                    class_weight='balanced', random_state=42, **PARAMS_GB)

conjuntos = {
    'Todas as features': X,
    'Sem o bloco dos 55': X.drop(columns=BLOCO_55 + DERIVADAS_55),
    'Sem o bloco dos 55 nem a idade mínima': X.drop(columns=BLOCO_55 + DERIVADAS_55 + IDADE),
}
inicio = time.time()
linhas = []
for nome, dados in conjuntos.items():
    prev = cross_val_predict(gb, dados, y, cv=cv, n_jobs=-1)
    linhas.append(resumo(nome, prev, dados.shape[1]))
print(f'a) Dependência do corte dos 55 anos (Gradient Boosting, sem correção; {time.time() - inicio:.0f} s)')
print(pd.DataFrame(linhas).round(4).to_string(index=False))

# ---------------------------------------------------------------------------------------------
# b) Sensibilidade do limiar de anomalias (Notebook 4, secção 4.2)
# ---------------------------------------------------------------------------------------------
oof = pd.read_csv(os.path.join(DATA_DIR, 'previsoes_oof_nb04.csv'), index_col='PID').loc[X.index]
proba = oof[[f'P_{k}' for k in range(16)]].values
real = oof['REAL'].values
p_declarada = np.array([proba[i, max(0, r - 1):r + 2].sum() for i, r in enumerate(real)])
erro = np.abs(oof['PREVISTO'].values - real)
linhas = []
for limiar in [0.01, 0.025, 0.05, 0.10]:
    sinal = p_declarada < limiar
    linhas.append({'Limiar P_DECLARADA': limiar, 'Pessoas': int(sinal.sum()), '% do treino': sinal.mean() * 100,
                   'Das quais com erro ≥ 3 faixas': int((sinal & (erro >= 3)).sum())})
print('\nb) Sensibilidade do limiar de anomalias (modelo da secção 2 do Notebook 4; o notebook usa 0,05)')
print(pd.DataFrame(linhas).round(3).to_string(index=False))
assert linhas[2]['Pessoas'] == 37                               # o valor do Notebook 4

# ---------------------------------------------------------------------------------------------
# c) Efeito da correção pela idade mínima no modelo final (submissão 14)
# ---------------------------------------------------------------------------------------------
oof_ord = pd.read_csv(os.path.join(DATA_DIR, 'oof_ordinal_lgbm_hgb.csv'), index_col='PID').loc[X.index]
proba_3 = (proba + oof_ord[[f'LightGBM_{k}' for k in range(16)]].values
           + oof_ord[[f'HGB_{k}' for k in range(16)]].values) / 3
mediana = (np.cumsum(proba_3, axis=1) < 0.5).sum(axis=1)
LIMIARES = [0.30, 0.35, 0.40, 0.45, 0.50, 0.55]


def regra(limiar, corrigir):
    prev = np.where(proba_3.max(axis=1) >= limiar, proba_3.argmax(axis=1), mediana)
    return np.maximum(prev, faixa_min) if corrigir else prev


prev_sem, prev_com = np.zeros(len(y), dtype=int), np.zeros(len(y), dtype=int)
for treino, validacao in partes:                                  # limiar da sub. 14, escolhido nas 4 partes de treino (NB3)
    melhor = max(LIMIARES, key=lambda t: f1_score(y.iloc[treino], regra(t, True)[treino], average='macro'))
    prev_sem[validacao] = regra(melhor, False)[validacao]         # o mesmo limiar nas duas versões: só muda a correção
    prev_com[validacao] = regra(melhor, True)[validacao]
linhas = [resumo('Sem correção', prev_sem), resumo('Com correção (sub. 14)', prev_com)]
print('\nc) Efeito da correção pela idade mínima (modelo final, submissão 14)')
print(pd.DataFrame(linhas).round(4).to_string(index=False))
assert round(linhas[1]['Macro F1'], 4) == 0.5077                # o valor do Notebook 3
mudou = prev_sem != prev_com
print(f'Previsões alteradas pela correção: {mudou.sum()} | passam a estar certas: {(mudou & (prev_com == y.values)).sum()} '
      f'| passam a estar erradas: {(mudou & (prev_sem == y.values)).sum()}')
