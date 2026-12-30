"""Clustering sem o alvo: KMeans, KMedoids e DBSCAN (registo_experiencias.md, secção 28).

Pergunta: os grupos naturais dos dados coincidem com as 16 faixas etárias?
Adaptado do Notebook 06 do Rui (ramo rui-1), agora com as 339 features finais do Notebook 2.

Em cada uma das 5 partes, a padronização e os grupos são calculados só com o treino; as pessoas da
validação são depois atribuídas a um grupo. O alvo só é usado no fim, para medir:
- ARI: 0 = grupos ao acaso, 1 = grupos iguais às faixas;
- pureza: % de pessoas que pertencem à faixa mais comum do seu grupo;
- maior: % de pessoas no maior grupo.

- KMeans: k = 16, atribui ao centro mais próximo.
- KMedoids: k = 16, numa amostra de 2 000 pessoas com 30 componentes SVD (precisa das distâncias entre todos os pares).
- DBSCAN: min_samples = 5; eps = quantil 90% da distância ao 5.º vizinho. Cada pessoa da validação fica
  no grupo do ponto central (core) mais próximo; se estiver a mais de eps, é ruído (-1).

Correr a partir da raiz do projeto:  python experiencias/scripts/exp_clustering.py   (~15 s)
"""
import os

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.cluster import DBSCAN, KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics import adjusted_rand_score
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

SEMENTE, K = 42, 16
DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'data')
df = pd.read_csv(os.path.join(DATA_DIR, 'train_nb02.csv'), index_col='PID')
X, y = df.drop(columns='AGE_RANGE').to_numpy(dtype=float), df['AGE_RANGE'].to_numpy()
assert X.shape[1] == 339


def kmedoids(D, k, semente, max_iter=30):
    """KMedoids simples sobre a matriz de distâncias D: devolve as posições dos k medoides."""
    medoides = np.random.default_rng(semente).choice(len(D), k, replace=False)
    for _ in range(max_iter):
        grupo = D[:, medoides].argmin(axis=1)
        novos = medoides.copy()
        for j in range(k):
            membros = np.where(grupo == j)[0]
            if len(membros):               # novo medoide: o membro com menor distância total aos outros
                novos[j] = membros[D[np.ix_(membros, membros)].sum(axis=0).argmin()]
        if np.array_equal(novos, medoides):
            break
        medoides = novos
    return medoides


def medir(parte, metodo, faixas, grupos):
    valido = grupos != -1                  # o ruído do DBSCAN fica fora do ARI e da pureza
    faixas_v, grupos_v = faixas[valido], grupos[valido]
    certos = sum(np.bincount(faixas_v[grupos_v == g]).max() for g in np.unique(grupos_v))
    return {'parte': parte, 'metodo': metodo, 'ARI': adjusted_rand_score(faixas_v, grupos_v),
            'pureza': certos / valido.sum(), 'n_grupos': len(np.unique(grupos_v)),
            'maior': np.unique(grupos_v, return_counts=True)[1].max() / valido.sum(), 'ruido': (~valido).mean()}


linhas = []
for parte, (tr, va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=SEMENTE).split(X, y)):
    escala = StandardScaler().fit(X[tr])
    Xtr, Xva, yva = escala.transform(X[tr]), escala.transform(X[va]), y[va]

    km = KMeans(n_clusters=K, n_init=10, random_state=SEMENTE).fit(Xtr)
    linhas.append(medir(parte, 'KMeans', yva, km.predict(Xva)))

    amostra = np.random.default_rng(SEMENTE + parte).choice(len(tr), 2000, replace=False)
    svd = TruncatedSVD(n_components=30, random_state=SEMENTE).fit(Xtr[amostra])
    Z = svd.transform(Xtr[amostra])
    medoides = kmedoids(cdist(Z, Z), K, SEMENTE + parte)
    linhas.append(medir(parte, 'KMedoids', yva, cdist(svd.transform(Xva), Z[medoides]).argmin(axis=1)))

    # Tal como no notebook do Rui, a própria pessoa conta como o seu 1.º vizinho
    distancias = NearestNeighbors(n_neighbors=5).fit(Xtr).kneighbors(Xtr)[0][:, -1]
    eps = float(np.quantile(distancias, 0.90))
    db = DBSCAN(eps=eps, min_samples=5).fit(Xtr)
    dist, pos = NearestNeighbors(n_neighbors=1).fit(db.components_).kneighbors(Xva)
    grupos = np.where(dist[:, 0] <= eps, db.labels_[db.core_sample_indices_][pos[:, 0]], -1)
    linhas.append(medir(parte, 'DBSCAN', yva, grupos))
    print(f'parte {parte + 1}/5 (eps = {eps:.1f}; pessoas por grupo do DBSCAN no treino: {np.bincount(db.labels_[db.labels_ >= 0]).tolist()})', flush=True)

res = pd.DataFrame(linhas)
print(res.groupby('metodo')[['ARI', 'pureza', 'n_grupos', 'maior', 'ruido']].agg(['mean', 'std']).round(4).to_string())
print(f'Pureza se todos ficassem num só grupo: {np.bincount(y).max() / len(y):.3f}')
