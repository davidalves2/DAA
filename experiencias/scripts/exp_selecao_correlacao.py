"""Seleção de features por correlação (registo_experiencias.md, secção 25).

a) Correlação com o alvo: retirar as features com |Spearman| abaixo de 0,01 / 0,05 / 0,10 / 0,15.
b) Correlação entre features: em cada par com |Spearman| >= 0,90, retirar a menos correlacionada com o alvo.
c) As duas em conjunto (0,05 com o alvo e 0,90 entre features).

Ponto de partida: as 339 features finais do Notebook 2. Modelo e validação iguais aos da secção 7 do
Notebook 2 (Gradient Boosting, mesmas 5 partes, média do Macro F1 das partes, sem correção pela idade mínima).
A seleção é calculada só com os dados de treino de cada parte: a parte de validação nunca é usada para escolher.

Correr a partir da raiz do projeto:  python experiencias/scripts/exp_selecao_correlacao.py   (~3 min)
"""
import os
os.environ['OMP_NUM_THREADS'] = '1'            # 1 thread por modelo; o paralelismo é feito entre modelos
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'data')
df = pd.read_csv(os.path.join(DATA_DIR, 'train_nb02.csv'), index_col='PID')
X, y = df.drop(columns='AGE_RANGE'), df['AGE_RANGE']
assert X.shape[1] == 339
partes = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=42).split(X, y))

# nome: (mínimo com o alvo, máximo entre features)
EXPERIENCIAS = {
    'Referência (sem remoção)': (None, None),
    'Alvo: |rho| < 0,01': (0.01, None),
    'Alvo: |rho| < 0,05': (0.05, None),
    'Alvo: |rho| < 0,10': (0.10, None),
    'Alvo: |rho| < 0,15': (0.15, None),
    'Entre features: |rho| >= 0,90': (None, 0.90),
    'Alvo < 0,05 e entre features >= 0,90': (0.05, 0.90),
}


def selecionar(X_treino, y_treino, minimo_alvo, maximo_pares):
    """Features a manter, decididas só com o treino. Spearman = Pearson sobre as ordens (ranks)."""
    ordens = X_treino.rank()
    com_alvo = ordens.corrwith(y_treino.rank()).abs().fillna(0)      # coluna constante no treino -> 0
    manter = com_alvo.sort_values(ascending=False, kind='stable')
    if minimo_alvo is not None:
        manter = manter[manter >= minimo_alvo]
    if maximo_pares is None:
        return [c for c in X_treino.columns if c in manter.index]
    # Da mais para a menos correlacionada com o alvo: entra se não for redundante com nenhuma já escolhida
    entre = ordens[manter.index].corr().abs()
    escolhidas = []
    for coluna in manter.index:
        if not (entre.loc[coluna, escolhidas] >= maximo_pares).any():
            escolhidas.append(coluna)
    return [c for c in X_treino.columns if c in set(escolhidas)]


def avaliar(nome, parte):
    treino, validacao = partes[parte]
    colunas = selecionar(X.iloc[treino], y.iloc[treino], *EXPERIENCIAS[nome])
    gb = HistGradientBoostingClassifier(max_iter=500, early_stopping=True, validation_fraction=0.1, n_iter_no_change=20,
                                        class_weight='balanced', random_state=42, learning_rate=0.05,
                                        max_leaf_nodes=15, min_samples_leaf=20, l2_regularization=1)
    gb.fit(X[colunas].iloc[treino], y.iloc[treino])
    prev = gb.predict(X[colunas].iloc[validacao])
    return {'Experiência': nome, 'Parte': parte, 'Features': len(colunas),
            'F1': f1_score(y.iloc[validacao], prev, average='macro'), 'Retiradas': set(X.columns) - set(colunas)}


if __name__ == '__main__':
    inicio = time.time()
    res = pd.DataFrame(Parallel(n_jobs=8)(delayed(avaliar)(n, p) for n in EXPERIENCIAS for p in range(5)))
    f1 = res.pivot(index='Experiência', columns='Parte', values='F1').loc[list(EXPERIENCIAS)]
    ganho = f1 - f1.iloc[0]
    n_feat = res.groupby('Experiência')['Features']
    print(pd.DataFrame({'Features (mín-máx)': n_feat.min().astype(str) + '-' + n_feat.max().astype(str),
                        'Macro F1': f1.mean(axis=1), 'Desvio padrão': f1.std(axis=1, ddof=0),
                        'Diferença': ganho.mean(axis=1), 'Partes em que melhora': (ganho > 0).sum(axis=1)})
          .loc[list(EXPERIENCIAS)].round(4).to_string())
    print('\nDiferença por parte:\n' + ganho.round(4).to_string())
    for nome in ['Alvo: |rho| < 0,05', 'Alvo: |rho| < 0,15', 'Entre features: |rho| >= 0,90']:
        sempre = set.intersection(*res.loc[res['Experiência'] == nome, 'Retiradas'])
        print(f'\n{nome} - retiradas nas 5 partes ({len(sempre)}): {sorted(sempre)}')
    print(f'\nTempo: {time.time() - inicio:.0f} s')
