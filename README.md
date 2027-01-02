# Previsão da faixa etária a partir do Inquérito Nacional de Saúde 2019

Trabalho prático de grupo de **Dados e Aprendizagem Automática** (Universidade do Minho, 2026/2027).

**Objetivo:** prever a faixa etária (`AGE_RANGE`, 16 faixas de 15-17 a 85+) de cada pessoa a partir das respostas ao INS 2019. Depois, usar o modelo para **detetar perfis anómalos** e **caracterizar cada faixa etária**. A métrica é o **Macro F1**.

**Resultado:** o modelo final (submissão 14) é uma média de três modelos ordinais (XGBoost, LightGBM e HistGradientBoosting, 165 classificadores binários), com a regra da mediana e uma correção pela idade mínima declarada. Obteve **0,508** na validação cruzada (5 partes) e **0,51** no Kaggle (tabela pública). É o mesmo modelo da submissão 7 (também 0,51), treinado depois de corrigir a idade mínima (`experiencias/registo_experiencias.md`, secção 26).

---

## Estrutura

```
├── README.md
├── requirements.txt                 versões das bibliotecas usadas
├── data/                            dados (os CSV não estão no git; ver "Dados")
├── notebooks/
│   ├── Notebook_01.ipynb            análise exploratória e pré-processamento
│   ├── Notebook_02.ipynb            codificação, seleção e criação de features
│   ├── Notebook_03.ipynb            treino, comparação e otimização de modelos; submissões
│   └── Notebook_04.ipynb            interpretabilidade (SHAP), anomalias, caracterização, clustering
├── report/
│   ├── main.typ                     fonte do relatório (Typst)
│   ├── main.pdf                     relatório final
│   └── Imagens/                     figuras usadas no relatório
├── submissions/                     submissões ao Kaggle: sub01 a sub07, sub11 a sub14 (sub14 = modelo final)
└── experiencias/
    ├── registo_experiencias.md      todas as experiências do grupo, com números e decisões
    ├── experiencias_rui.md          resumo das experiências do ramo do Rui (rui-1 / gpu)
    └── scripts/                     scripts de experiências feitas fora dos notebooks
```

## Ordem de execução

Os notebooks correm **por ordem, de cima a baixo** ("Run All"), a partir da pasta `notebooks/`. Os caminhos são relativos (`../data`, `../submissions`). Cada notebook lê os ficheiros escritos pelo anterior:

| Notebook | Lê | Escreve | Tempo aprox. |
|---|---|---|---|
| 1 | `dataset_train.csv`, `dataset_test_X.csv` | `train_nb01.csv`, `test_nb01.csv`, `resumo_variaveis.csv` | 1 min |
| 2 | `*_nb01.csv` | `train_nb02.csv`, `test_nb02.csv` (339 features) | 5 min |
| 3 | `*_nb02.csv`, `example_submission_10.csv` | `oof_ordinal_lgbm_hgb.csv` (cache), `submissions/sub14_…csv` | 30 min (mais ~25 min sem a cache) |
| 4 | `*_nb02.csv`, `train_nb01.csv` | `previsoes_oof_nb04.csv` e `previsoes_oof_perfil.csv` (caches), `anomalias_nb04.csv`, `anomalias_perfil_nb04.csv` | 2 min com as caches (mais ~6 min sem elas) |

- **Caches:** o Notebook 3 (secção 7.7) e o Notebook 4 (secções 2 e 4.5) guardam previsões fora da amostra em CSV (`oof_ordinal_lgbm_hgb.csv`, `previsoes_oof_nb04.csv` e `previsoes_oof_perfil.csv`) e reutilizam-nas se existirem. Estes três ficheiros estão incluídos no repositório: são eles que garantem que os números escritos nos notebooks (ex.: Macro F1 0,5024 e 51 anomalias no Notebook 4) se reproduzem exatamente. Recalculados noutro computador, com versões diferentes das bibliotecas (sobretudo `xgboost`, `lightgbm` e `scikit-learn`), os modelos dão probabilidades ligeiramente diferentes, e os resultados mudam um pouco (ex.: 46 anomalias em vez de 51). Para recalcular tudo de raiz, basta apagar esses ficheiros; com as versões de `requirements.txt`, o resultado é idêntico.
- **Submissões:** a secção 7.8 do Notebook 3 gera a **sub. 14 (modelo final)** e compara-a com a sub. 7. As sub. 1 a 7 foram geradas em versões anteriores do notebook e os ficheiros mantêm-se como foram enviados ao Kaggle. As sub. 8 a 13 são do ramo do Rui.

## Dados

Os CSV não estão no repositório (`.gitignore`). Para reproduzir:

1. Descarregar da competição Kaggle `dataset_train.csv`, `dataset_test_X.csv` e `example_submission_10.csv`.
2. Pô-los em `data/`.
3. Correr os notebooks 1 → 4.

Notas sobre os dados:
- Os CSV originais têm espaços de alinhamento. São lidos com `dtype=str, skipinitialspace=True` (Notebook 1).
- A coluna `WGT` (ponderador do inquérito) é removida logo no início e nunca é usada. Os ponderadores do INE são calibrados por grupo etário, por isso seria fuga de informação.

## Ambiente

- Python 3.10 (ambiente conda `daa_env`), macOS.
- Bibliotecas e versões em `requirements.txt` (`pip install -r requirements.txt`).
- **Nota técnica (Notebook 3):** o LightGBM instalado com `pip` traz a sua própria biblioteca OpenMP. Carregado ao mesmo tempo que o scikit-learn e o XGBoost, pode fazer o kernel morrer. Por isso é importado só na secção 7.7, e não no início.

## Validação

- Todas as decisões foram tomadas com **validação cruzada estratificada de 5 partes** (`StratifiedKFold(5, shuffle=True, random_state=42)`), sempre com as mesmas partes.
- Diferenças abaixo de ~0,005–0,01 são tratadas como ruído.
- A tabela pública do Kaggle usa só ~30% do teste (≈1 100 pessoas), com um ruído de ±0,016. Por isso **não** foi usada para escolher modelos.

## Experiências

O que foi testado e não adotado, e porquê, está em `experiencias/`:
- **`registo_experiencias.md`**: experiências do grupo, por ordem cronológica (secções 0–28), registo de submissões e lições.
- **`experiencias_rui.md`**: as cerca de 100 experiências do ramo do Rui, agrupadas por tema. Inclui:
  - a fuga de informação do *relabel* (sub. 11: 0,546 na validação, 0,48 no Kaggle);
  - a mistura com o TabPFN (sub. 13: 0,517 na validação, mas sem ganho no Kaggle e fora das técnicas das aulas);
  - as provas de porque o patamar está em ~0,51.
- O código das experiências do Rui está no ramo `origin/gpu` do repositório.
