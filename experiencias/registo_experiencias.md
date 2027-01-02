# Previsão da faixa etária no INS 2019

Dados e Aprendizagem Automática · Universidade do Minho · Grupo 013 · 2026/2027

Começámos por tratar as 16 faixas etárias como classes independentes. Ao analisar os erros da regressão logística, vimos que em 37,9% dos casos a previsão ficava a uma faixa da resposta certa. Foi essa proximidade que quisemos aproveitar ao passar para modelos ordinais.

Na [tabela de submissões](#registo-de-submissões) reunimos os resultados que obtivemos em cada fase. Mantivemos os valores originais para se perceber o que motivou cada decisão. A submissão final foi a 14, com **0,5077 de Macro F1 em validação e 0,51 na tabela pública do Kaggle**.

## Como comparámos os modelos

Usámos as mesmas cinco divisões estratificadas do treino (`StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`). Quando indicamos a média, calculámos o Macro F1 em cada divisão e depois fizemos a média dos cinco valores. Nos resultados agregados, juntámos as previsões fora da amostra e calculámos o Macro F1 uma única vez.

Há uma diferença entre as primeiras experiências e a versão final dos dados. Até dezembro incluíamos `IN26` no cálculo da idade mínima. A variável indica a semana de gravidez da primeira consulta. Na secção 26 comparamos os resultados antes e depois de corrigirmos esse erro.

## 0. Referências mínimas (Notebook 1, secção 3.1)

| Classificador trivial | Macro F1 |
|---|---|
| Prevê sempre a classe maioritária (60-64) | 0,011 |
| Aleatório estratificado | 0,060 |
| Valor teórico do aleatório (1/16) | 0,0625 |

## 1. Árvore de decisão — profundidade (dados v1, 409 colunas)

`class_weight='balanced'`

| max_depth | 4 | 6 | **8** | 10 | 12 | 15 | None |
|---|---|---|---|---|---|---|---|
| Macro F1 | 0,3065 | 0,3729 | **0,4073** | 0,4011 | 0,3933 | 0,3800 | 0,3688 |
| Macro F1 com o pré-processamento do Notebook 3 | 0,3090 | 0,3806 | **0,4044** | 0,3996 | 0,3910 | 0,3780 | 0,3697 |

Nas duas versões dos dados, a árvore de profundidade 8 foi a que melhor generalizou. O desvio padrão passou de 0,006 para 0,013. Na primeira submissão usámos a árvore treinada com as 409 colunas e obtivemos 0,40 no Kaggle.

## 2. Seleção de variáveis (Notebook 2)

Retirámos 70 colunas em que o mesmo valor aparecia em pelo menos 99% das respostas e seis colunas duplicadas. Ficámos com 333 das 409 colunas iniciais. As duplicadas eram `NUTS2_AG_Algarve/Norte/RA Açores/RA Madeira` (= `REGION`), `JOBISCO_COD_Não aplicável`, `LOCNACE_COD_Não aplicável`.

Na árvore, o Macro F1 passou de 0,4073 para 0,4065. Com o Gradient Boosting, a mesma alteração fez o resultado subir de 0,4625 para 0,4688.

## 3. Novas variáveis — contagens e IMC (Notebook 2)

| Variável | Spearman com a idade | Árvore (só esta variável adicionada) |
|---|---|---|
| (nenhuma) | — | 0,4065 |
| `N_DIFICULDADES` (nº de `HA1*`/`PC1*` com dificuldade) | 0,58 | 0,4047 |
| `N_DOENCAS` (nº de `CD1*` = Sim) | 0,53 | 0,4032 |
| `IMC` | 0,18 | 0,4030 |
| `N_NAO_APLICAVEL` | −0,46 | 0,4070 |
| Todas | — | 0,3993 |

A contagem de dificuldades foi a variável mais correlacionada com a idade entre as quatro que criámos. Ainda assim, ao juntá-la à árvore o Macro F1 desceu ligeiramente. Com os quatro atributos, a regressão logística passou de 0,4141 para 0,4260 e o Gradient Boosting de 0,4688 para 0,4663.

## 4. Otimização da árvore (GridSearchCV, dados v2)

Grelha: `criterion` {gini, entropy} × `max_depth` {6, 8, 10, 12} × `min_samples_leaf` {1, 5, 10, 20} = 32 combinações.

A melhor combinação foi `gini`, com profundidade 8 e pelo menos 10 exemplos por folha (0,4028). Com os mesmos parâmetros e os dados v1 obtivemos 0,4110. Os dez melhores resultados na versão v2 ficaram entre 0,398 e 0,403, com desvios padrão entre 0,008 e 0,017. Decidimos explorar outros modelos.

## 5. Regressão Logística (dados v2)

`StandardScaler` + `LogisticRegression(solver='lbfgs', class_weight='balanced', max_iter=2000)` num pipeline.

| C | 0,01 | 0,1 | 1 |
|---|---|---|---|
| Macro F1 | **0,4260** | 0,4260 | 0,4239 |

Como os dois primeiros valores de `C` deram o mesmo resultado, escolhemos 0,01 para a submissão 2. Obtivemos 0,43 no Kaggle.

## 6. Dois modelos especializados (corte dos 55 anos via `HA1A`)

- Treino: 4877 jovens / 6085 seniores; teste: 1626 / 2029.
- Logística: dois modelos 0,4284 ± 0,0099 vs. um modelo 0,4260 → sem ganho claro. Não adotado.
- Explicação (confirmada na secção 7): o modelo único só punha 10 pessoas do lado errado dos 55.

## 7. Análise de erros (Logística, dados v2, agregado)

- Acerto exato 43,3%; erro de 1 faixa 37,9%; 2 faixas 12,5%; ≥3 faixas 6,2% → 81% a no máximo uma faixa.
- Erros que cruzam os 55 anos: 10 pessoas (0,1%).
- F1 por faixa: 15-17 0,723 | 18-19 0,317 | 20-24 0,462 | 25-29 0,371 | 30-34 0,251 | 35-39 0,350 | 40-44 0,339 | 45-49 0,375 | 50-54 0,634 | 55-59 0,631 | 60-64 0,569 | 65-69 0,413 | 70-74 0,318 | 75-79 0,262 | 80-84 0,330 | 85+ 0,481.
- Faixas junto a fronteiras (15-17, 50-54, 55-59) são fáceis; faixas intermédias de cada grupo são difíceis; 65+ com erros mais dispersos.

### 7b. Análise de erros do Gradient Boosting (GB otimizado + correção, dados finais, agregado) — Notebook 3, secção 5

- Macro F1 agregado: 0,4752.
- Acerto exato 47,9% (Logística: 43,3%); erro de 1 faixa 37,0%; 2 faixas 10,7%; ≥3 faixas 4,4% (Logística: 6,2%) → 84,9% a no máximo uma faixa (Logística: 81,2%).
- Erros que cruzam os 55 anos: 5 pessoas (Logística: 10).
- F1 por faixa (GB | Logística): 15-17 0,855 | 0,723 · 18-19 0,371 | 0,317 · 20-24 0,593 | 0,462 · 25-29 0,400 | 0,371 · 30-34 0,299 | 0,251 · 35-39 0,369 | 0,350 · 40-44 0,345 | 0,339 · 45-49 0,397 | 0,375 · 50-54 0,658 | 0,634 · 55-59 0,679 | 0,631 · 60-64 0,648 | 0,569 · 65-69 0,533 | 0,413 · 70-74 0,345 | 0,318 · 75-79 0,266 | 0,262 · 80-84 0,355 | 0,330 · 85+ 0,489 | 0,481.
- O GB melhora todas as faixas; maiores ganhos em 15-17, 20-24, 65-69 e 60-64. As mais difíceis continuam a ser 75-79 (0,27) e 30-34 (0,30).
- 18-19 é previsto como 20-24 em 40% dos casos e como 15-17 em 22%.

## 8. Idade mínima declarada (Notebook 2)

Validação: % de casos em que o valor ultrapassa o limite superior da faixa da pessoa.

| Variável | Nº com valor | Acima da idade máxima | Decisão |
|---|---|---|---|
| IN2 | 1433 | 0 (0,0%) | aceite |
| IN3 | 1273 | 0 (0,0%) | aceite |
| IN4 | 746 | 0 (0,0%) | aceite |
| IN25 | 1000 | 28 (2,8%) | **rejeitada** |
| IN26 | 1334 | 1 (0,1%) | aceite (erro: são semanas de gravidez; retirada a 30/12, secção 26) |
| IN45 | 2232 | 0 (0,0%) | aceite |
| IN47 | 3273 | 0 (0,0%) | aceite |
| IN24 + 15 | 1476 | 3 (0,2%) | aceite |

- `IDADE_MINIMA` = máximo das aceites (15 se nenhuma); `FAIXA_MINIMA` = faixa correspondente.
- 48,1% das pessoas com idade mínima informativa; 4 casos com faixa mínima acima da real (anomalias → Notebook 4).
- Como variável na Logística: 0,4260 → 0,4266 (residual).
- Como variável no Gradient Boosting: 0,4663 → 0,4742 (o maior ganho de uma variável no GB; o GB não consegue calcular o máximo entre várias colunas).

## 9. Correção pela idade mínima (pós-previsão)

Regra: `previsão = max(previsão, FAIXA_MINIMA)`.

- Logística (agregado): 141 previsões impossíveis (1,3%); 0,4272 → 0,4362 (+0,009).
- Gradient Boosting: +0,0002 (o GB já aprende estes limites).
- Mantida porque não piora nada e garante previsões coerentes.

## 10. Comparação de modelos (dados v3, agregado)

| Modelo | Macro F1 | Com correção | Tempo (s) |
|---|---|---|---|
| **Gradient Boosting** (HistGradientBoosting, por defeito, balanced) | **0,4668** | **0,4670** | 66,8 |
| Random Forest (300 árvores, min_samples_leaf=2, balanced) | 0,4497 | 0,4516 | 3,9 |
| Regressão Logística (C=0,01) | 0,4272 | 0,4362 | 2,1 |
| SVM (RBF, balanced) | 0,4201 | 0,4272 | 16,5 |
| Árvore de Decisão (depth 8, leaf 10) | 0,4104 | 0,4161 | 0,4 |
| KNN (k=15) | 0,2939 | 0,3062 | 0,8 |
| Naive Bayes (Gaussiano) | 0,2726 | 0,2808 | 0,3 |

- **Repetido no Notebook 3 (dados finais):** valores idênticos (árvore depth 8 sem leaf: 0,4071 / 0,4116). Previsões impossíveis corrigidas por modelo: GB 7 | RF 30 | Logística 141 | SVM 113 | Árvore 74 | KNN 240 | Naive Bayes 165.
- Conjuntos de árvores > árvore única (reduzem instabilidade).
- KNN: todas as 340 variáveis pesam igual na distância. Naive Bayes: pressuposto de independência violado (variáveis redundantes).
- **Submissão 3 (GB por defeito + correção) → Kaggle 0,46** (validação 0,467).

## 11. Otimização do Gradient Boosting

Base: `HistGradientBoostingClassifier(max_iter=500, early_stopping=True, validation_fraction=0.1, n_iter_no_change=20, class_weight='balanced', random_state=42)`.

**Pesquisa 1** (`RandomizedSearchCV`, 12 combinações, 5,6 min) — grelha: learning_rate {0,03; 0,05; 0,1; 0,2} × max_leaf_nodes {15, 31, 63} × min_samples_leaf {10, 20, 50} × l2_regularization {0; 0,1; 1; 10}.

- **Melhor: learning_rate=0,05, max_leaf_nodes=15, min_samples_leaf=20, l2_regularization=1 → 0,4742 ± 0,0073 (156 árvores).**
- Padrão: árvores pequenas + aprendizagem lenta + regularização; árvores de 63 folhas e l2=0 piores.

**Pesquisa 2 — refinada** (15 combinações, 9,2 min) — learning_rate {0,03; 0,05; 0,07} × max_leaf_nodes {7, 10, 15, 20} × min_samples_leaf {20, 40} × l2 {1, 5, 10}.

- Melhor: 0,4747 (lr 0,03, 15 folhas, leaf 40, l2 1) → igual (dentro do ruído). Não adotado; mantém-se a configuração da pesquisa 1.

## 12. Contributo de cada etapa dos dados para o Gradient Boosting

Mesmos hiperparâmetros (pesquisa 1).

| Versão dos dados | Nº colunas | Macro F1 | Desvio padrão |
|---|---|---|---|
| Apenas codificação | 409 | 0,4625 | 0,0051 |
| + seleção (99% + duplicadas) | 333 | 0,4688 | 0,0035 |
| + contagens e IMC | 337 | 0,4663 | 0,0085 |
| + idade mínima (**dados finais**) | 339 | **0,4742** | 0,0073 |
| (seleção + idade mínima, sem contagens) | 335 | 0,4705 | — |

- Confirmado no Notebook 2 (secção 7); os valores da tabela são anteriores à correção da `IN26` (secção 26). Com a base corrigida, a última linha (339 features) dá 0,4688 no Notebook 2.
- Diferenças da ordem do desvio padrão (0,004–0,009): tendências, não certezas.

**Organização final dos dados:** `train_nb01.csv` → Notebook 2 → `train_nb02.csv` (339 variáveis + alvo). As versões intermédias v2/v3 foram eliminadas; as submissões 1–3 foram feitas com essas versões anteriores.

## 13. Votação suave (GB + Random Forest + Logística, agregado)

- GB otimizado sozinho: 0,4752 | Votação: 0,4717 → pior. Não adotado (os modelos mais fracos degradam o melhor).

## 14. Idade mínima alargada (escolaridade e tipo de agregado)

- `HATLEVEL` → idade mínima de conclusão {Secundário 17, Pós-sec. 18, CTeSP 19, Licenciatura 20, Mestrado 22, Doutoramento 25}: 3693 com valor, 4 violações (0,1%).
- `HHTYPE` "filhos ≥ 25 anos" → 25: 1086 com valor, 0 violações.
- Cobertura 48,1% → 67,1%; 8 casos com faixa mínima acima da real.
- GB: 0,4705 → 0,4698 → sem ganho. Não adotado (regras de uma só coluna, que o GB já aprende).

## 15. Submissão 4: Gradient Boosting com todo o treino (Notebook 3, secção 6)

- Gradient Boosting otimizado treinado com todo o treino: 156 árvores.
- Teste: 5 previsões corrigidas pela idade mínima.
- Distribuição das previsões no teste próxima da do treino (diferenças ≤ 1,1 pontos percentuais em todas as faixas; maior em 55-59: 9,3% → 10,4%).

## 16. Combinação de um classificador com um regressor nos dados v1 — 27/10/2026

Voltámos às 409 colunas originais de `train_nb02.csv` e usámos o `HistGradientBoostingClassifier` com os parâmetros por omissão e as mesmas cinco divisões (semente 42).

- Modelos de base: árvore 0,407 | Random Forest 200 0,446 | HGB 0,4657. 72% dos erros são de uma faixa ao lado.
- Blocos de variáveis (cumulativo): corte de extremos [p0,5; p99,5] 0,4650 | + contagens "Não aplicável"/"Sem resposta" 0,4628 | + nº doenças CD1 e IMC 0,4657 → sem ganho.
- Codificações: one-hot 0,4657 | ordinal pela média da idade dentro de cada parte (`MAINSTAT`, `MARSTALEGAL`) 0,4636 | agrupar categorias < 1% em "RARO" 0,4629 → sem ganho.
- Interações `MAINSTAT×HATLEVEL`, `MARSTALEGAL×nº doenças`: 0,4612 → pior.
- `HalvingRandomSearchCV`: 0,4637 → sem ganho.
- **Classificador + regressor por confiança** (limiar 0,5): 0,4662 → 0,4774. Escalas por classe (fator 0,5–2 por faixa): 0,4662 → 0,4715. Em ambos, o limiar/escalas foram escolhidos e avaliados nas mesmas previsões → números otimistas. Kaggle reportado ~0,48.
Na experiência seguinte escolhemos o limiar apenas com os dados de treino de cada divisão.

## 17. XGBoost e combinação classificador + regressor (Notebook 3, secção 7) — 27/10/2026

Dados finais (339 variáveis), mesmas 5 partes, tudo com correção pela idade mínima, F1 agregado.

**7.1 Classificadores** (`XGBClassifier(n_estimators=350, learning_rate=0.05, max_depth=4, min_child_weight=3, subsample=0.8, colsample_bytree=0.5)` + `compute_sample_weight('balanced')`):

| Modelo | Macro F1 | Desvio padrão | Acerto exato | ≤1 faixa |
|---|---|---|---|---|
| GB otimizado (sub. 4) | 0,4752 | 0,0077 | 47,9% | 84,9% |
| XGBoost | 0,4796 | 0,0146 | 48,1% | 85,4% |
| Média GB + XGBoost | 0,4768 | 0,0089 | 48,0% | 85,3% |

- GB e XGBoost concordam em 77,4% das pessoas. XGBoost sozinho e média → dentro do ruído, não adotados isoladamente.

**7.2 Combinação com regressor** (`HistGradientBoostingRegressor` com `MELHORES_PARAMS_GB` + pesos; sozinho 0,4302). Regra: confiança (prob. máx.) ≥ limiar → classificador; senão → regressor arredondado. Limiar escolhido nas 4 partes de treino de cada parte:

| Combinação | Macro F1 | Limiares | Ganho por parte vs sub. 4 |
|---|---|---|---|
| GB + regressor | 0,4772 | 0,3/0,4/0,4/0,4/0,4 | +0,010 +0,006 −0,001 0,000 −0,005 |
| **XGBoost + regressor** | **0,4888** | 0,35 ×5 | +0,044 +0,018 −0,004 +0,012 −0,001 |
| Média GB + XGBoost + regressor | 0,4802 | 0,35/0,3/0,4/0,35/0,35 | +0,027 +0,005 −0,005 +0,006 −0,007 |

- Curva do limiar (XGBoost, todas as pessoas, só ilustrativa): 0,30 → 0,4851 | 0,35 → 0,4888 (24% pelo regressor) | 0,40 → 0,4862 | 0,50 → 0,4783 | 0,55 → 0,4709.
- **Adotado: XGBoost + regressor, limiar 0,35** (+0,014; ganho claro em 3 de 5 partes, nulo nas outras 2).
- Exploração prévia (script fora do notebook) com XGBoost com paragem antecipada: a melhor era média GB + XGBoost + regressor (0,4863), e o XGBoost sozinho dava 0,474. Conclusão robusta: juntar o regressor ajuda sempre (0,48–0,49); qual o classificador melhor está dentro do ruído.

**7.3 Submissão 5:** regressor com 308 árvores; no teste, 74,0% decididas pelo XGBoost e 26,0% pelo regressor; 5 corrigidas pela idade mínima; 69,8% iguais à sub. 4 (94,7% a ≤1 faixa). Distribuição: 75-79 sobre-prevista (11,8% vs 7,5% no treino) e 65-69 sub-prevista (6,8% vs 9,5%) → efeito do regressor, que puxa os casos duvidosos dos mais velhos para o "meio".

## 18. Otimização do conjunto XGBoost + regressor (scripts fora do notebook) — 27/10/2026

Mesmas 5 partes, correção sempre aplicada, limiar (e restantes escolhas) escolhidos nas 4 partes de treino de cada parte. Referência nestes scripts: XGBoost base 350 + `reg_hgb` = 0,4886 (sub. 5; 0,4888 no notebook). Ganhos por parte medidos contra a sub. 4.

**a) Hiperparâmetros do XGBoost** (12 configurações × 7 nº de árvores = 84 variantes; uma alteração de cada vez face à base):
- Sozinho: todas entre 0,455 e 0,482 (melhor `colsample_bytree=0.3`, 450 árvores: 0,4824). `max_depth=6` e `learning_rate=0.1` piores.
- + regressor: melhor `min_child_weight=1`, 450 árvores: 0,4914 (+0,003), mas escolhido entre 84 variantes → otimista. Não adotado (dentro do ruído).

**b) Média de 5 sementes do XGBoost** (sementes 42, 1, 2, 3, 4): sozinho 0,4824 (600 árv.) | + regressor 0,4901 (600 árv.), com ganho positivo nas 5 partes (+0,038 +0,010 +0,007 +0,014 +0,005) → mais estável.

**c) Regressores** (com XGBoost base): `reg_hgb` 0,4886 | `reg_hgb` 31 folhas sem pesos 0,4909 | `l2=10` sem pesos 0,4901 | XGBRegressor sem pesos 0,4894 | idade esperada das probabilidades (Σ p×faixa) 0,4893 | média HGB/XGB 0,4887 → todos dentro do ruído.

**d) Regras de combinação:**
- Cortes de arredondamento do regressor otimizados (15 cortes, ±0,3 em torno de k+0,5): 0,4913.
- Peso GB/XGBoost escolhido com o limiar: 0,4849 → pior.
- Ao ajustar as escalas por classe apenas no treino obtivemos 0,4849, abaixo da referência.
- Regressor só se as 2 faixas mais prováveis estiverem a ≤2 faixas: 0,4855 → pior.

**e) Junção das melhores:**

| Variante | Macro F1 | Ganhos por parte vs sub. 4 | Acerto | ≤1 faixa |
|---|---|---|---|---|
| **XGB 5 sementes 600 + `reg_hgb` + cortes** | **0,4937** | +0,039 +0,010 +0,018 +0,022 +0,003 | 49,5% | 87,3% |
| XGB 5 sementes 450 + `reg_hgb` + cortes | 0,4925 | +0,041 +0,014 +0,007 +0,018 +0,004 | 49,4% | 87,0% |
| XGB 5 sementes 600 + `reg_hgb` 31 sem pesos + cortes | 0,4922 | +0,036 +0,013 +0,011 +0,016 +0,008 | 49,3% | 87,6% |
| XGB base 350 + `reg_hgb` (sub. 5) | 0,4886 | +0,042 +0,016 −0,008 +0,015 +0,003 | 48,6% | 86,5% |

- A melhor junção ganha +0,005 face à sub. 5 (no limite do ruído; escolhida entre ~12 junções → ligeiramente otimista), mas é positiva nas 5 partes face à sub. 4 e corrige a distribuição: 75-79 prevista em 8,4% (sub. 5: 10,7%; real 7,5%).

## 19. Modelos novos, stacking e modelo ordinal (scripts fora do notebook) — 27/10/2026

Mesmas 5 partes, correção aplicada, limiar escolhido nas 4 partes de treino.

**a) Modelos novos, sozinhos:** ordinal Frank & Hall com XGBoost 0,5008 | LightGBM 0,4744 | CatBoost 0,4739 | ExtraTrees 0,4653 | Logística 0,4364.
- Ordinal (Frank & Hall): 15 classificadores binários XGBoost "faixa > k" (k = 0…14; mesmos parâmetros do XGBoost base, 300 árvores, pesos `balanced` das 16 faixas). Probabilidade de cada faixa = P(>k−1) − P(>k), com P(>k) forçada a não subir com k.

**b) Combinações com os modelos da secção 18:**
- Médias de probabilidades (xgb5, ordinal, LGBM, CatBoost, GB): melhor xgb5 + ordinal + regressor 0,4972. Juntar LGBM/CatBoost não ajuda (erram nos mesmos casos).
- Stacking (Regressão Logística sobre log-probabilidades + valores dos regressores, C ∈ {0,003; 0,01; 0,03}): 0,487–0,492 → não adotado (não supera a média simples).

**c) Afinação do ordinal** (uma alteração de cada vez; ordinal + `reg_hgb`): 300–450 árvores melhor; `max_depth` 3/5 e `colsample_bytree=0.3` sem ganho. Sementes isoladas variam entre 0,498 e 0,507 → instável, daí a média de 5 sementes.

| Variante | Macro F1 | Ganhos por parte vs sub. 4 | ≤1 faixa |
|---|---|---|---|
| Ordinal 5 sementes 300 + `reg_hgb` + cortes | 0,5070 | +0,049 +0,040 +0,014 +0,038 +0,017 | 88,1% |
| **Ordinal 5 sementes 300 + `reg_hgb`** | **0,5062** | +0,047 +0,043 +0,010 +0,037 +0,017 | 88,1% |
| Ordinal 5 sementes 300 + idade esperada própria | 0,5049 | +0,044 +0,040 +0,012 +0,038 +0,014 | 88,3% |
| 0,7·ordinal + 0,3·xgb5 + `reg_hgb` | 0,5051 | +0,051 +0,042 +0,014 +0,028 +0,013 | 87,8% |
| Ordinal 5 sementes 300 sozinho | 0,5039 | — | 87,9% |
| Ordinal 1 semente 300 + `reg_hgb` | 0,5036 | +0,052 +0,035 +0,008 +0,035 +0,012 | 87,9% |
| XGB 5 sementes + `reg_hgb` + cortes (secção 18) | 0,4937 | | 87,3% |

- **Adotado: ordinal 5 sementes × 300 árvores + `reg_hgb`, limiar 0,35** (escolhido nas 5 partes) → 0,506 (+0,018 face à sub. 5; positivo nas 5 partes). Os cortes (+0,0008) não compensam a complexidade.
- **No notebook (secção 7.5, 28/10/2026): 0,5051** em vez de 0,5062. A diferença vem do regressor: no notebook, os pesos são calculados com o `y` completo (como na 7.2); no script, eram calculados em cada parte. É ruído (< 0,002). Limiar 0,35 nas 5 partes; F1 por parte [0,519; 0,516; 0,497; 0,497; 0,495]; acerto exato 50,0%; ≤1 faixa 88,1%; 75-79 prevista em 9,5% (real 7,5%).
- Regressor decide só 11% das pessoas (o ordinal já usa a ordem). Acerto exato 50,1%. Distribuição OOF próxima da real (75-79: 8,0% vs 7,5%).
- Porque funciona: cada classificador binário aprende uma fronteira "mais novo/mais velho que X" com todas as pessoas (não só as de duas faixas), e a ordem das faixas fica embutida nas probabilidades.
- Teste (`sub06_ordinal_regressor.csv`): 12,9% pelo regressor; 4 corrigidas pela idade mínima; 79,6% iguais à sub. 5 (98,2% a ≤1 faixa). 75-79 prevista em 10,2% (treino 7,5%), 85+ 3,5% (4,5%).

## 20. Tentativas de melhorar o ordinal + regressor (scripts fora do notebook) — 28/10/2026

Referência: ordinal XGB 5 sementes + regressor = 0,5051 (notebook, secção 7.5). Mesmas 5 partes; limiar (e outras escolhas) escolhidos nas 4 partes de treino. Triagem com 2 sementes (referência com 2 sementes: 0,5025).

**a) Regras de decisão sobre as probabilidades do ordinal:**
| Variante | Macro F1 | Nota |
|---|---|---|
| Baixa confiança → **mediana** da distribuição do ordinal (em vez do regressor) | 0,5065 | +0,0014, 4/5 partes; dispensa o regressor |
| Baixa confiança → E[faixa] / mistura reg + E | 0,5045–0,5064 | ruído |
| Suavizar probabilidades das vizinhas antes do argmax | 0,5053 | ruído |
| Dividir pela frequência das faixas (P / prior^a) | 0,5051 | escolhe sempre a = 0 |
| Máscara pelo corte dos 55 (`HA1A`) | 0,5045 | o modelo só põe 0,2% da probabilidade do lado errado |

**b) Variantes do modelo ordinal** (2 sementes; sozinho / + regressor):
| Variante | Sozinho | + reg |
|---|---|---|
| Referência XGB (2 sementes) | 0,5009 | 0,5025 |
| Pesos `balanced`^0,5 | 0,4987 | 0,4982 |
| Sem pesos | 0,4981 | 0,4963 |
| LightGBM como base | 0,5021 | 0,5056 |
| HGB como base (9× mais lento) | 0,4974 | 0,4997 |
| XGB `learning_rate=0.03`, 500 árvores | 0,5022 | 0,5050 |
| 150 variáveis mais importantes (escolhidas em cada parte) | 0,5027 | 0,5010 |
| Variáveis novas (adultos, prop. ativos/inativos, nº "Sem resposta", anos a fumar) | 0,5020 | 0,5043 |

→ nenhuma variante isolada supera a referência.

**c) Médias de modelos ordinais de algoritmos diferentes:**
| Variante | + reg | + mediana | Partes positivas (melhor) |
|---|---|---|---|
| XGB ×5 (atual) | 0,5051 | 0,5065 | 4/5 |
| XGB ×5 + LGBM ×4 | 0,5074 | 0,5049 | 2/5 |
| XGB ×5 + LGBM ×4 + HGB ×2 | 0,5060 | **0,5089** | 4/5 |
| Todas as variantes ordinais (~25 modelos) | 0,5083 | 0,5082 | 3–4/5 |

A média dos três modelos ordinais com a regra da mediana melhorou o Macro F1 em 0,0038. Tínhamos previsto submeter apenas melhorias de pelo menos 0,005, mas decidimos testar esta combinação no Kaggle. A submissão 7 obteve 0,51.

## 21. Notebook 4 — descobertas da interpretabilidade (28/10/2026)

- SHAP calculado com `get_booster().predict(DMatrix(...), pred_contribs=True)`: o `shap` 0.49 dá `ValueError` com o `base_score` vetorial dos modelos multiclasse do XGBoost 3.x.
- Importância global (XGBoost 16 faixas, amostra estratificada de 2000): MAINSTAT 6,9%, IN15 5,5%, PC1A 5,3%, MARSTALEGAL 4,8%... Bloco do corte dos 55 (IN15, PC1A–E, HA1B, HA1G) ≈ 28% no total. `IN15` e `PC1A`–`E` seguem o corte dos 55 sem exceções, tal como a `HA1A`.
- **Segundo corte, aos 65 anos:** `HH_ACT + HH_INACT == 0` ⇒ 65+ (3202 pessoas; só 2 exceções, ambas de 15-17). As variáveis contam apenas os membros do agregado com menos de 65 anos (provavelmente 16/18–64), por isso uma pessoa com 65+ que vive só com pessoas de 65+ tem 0. O contrário não é verdade: 807 pessoas com 65+ vivem com pessoas mais novas. O modelo já respeita esta regra (só 5 violações nas previsões OOF); aplicá-la como correção: 0,5051 → 0,5052 (ruído, não adotada).
- Uma pessoa de 15-17 vive sozinha e tem `HH_ACT + HH_INACT = 0` → candidata a anomalia (secção 4).
- **Anomalias (NB4, secção 4):** 16 incoerências lógicas (4 impossíveis, 9 muito improváveis, 3 raras); 36 anomalias segundo o modelo (`P_DECLARADA` = P(faixa real ± 1) < 0,05); só 2 em comum.
- **"Sem resposta" no bloco dos 55** (`HA1*`, `PC1*`, `IN15` = −2) ⇒ 55+, em todas as 43 pessoas (a pergunta foi feita). O modelo não aprende isto (é raro) e prevê menos de 55 em 4 delas. Estas 4 (PID 10646, 13435, 1265, 13291) são artefactos do modelo, não perfis anómalos. Usada como correção: 0,50512 → 0,50514 (ruído; 12 casos no teste) → não adotada.
- **Variáveis derivadas do NB4** (ordinal XGB, 2 sementes; 28/10): `MEMBROS_65_MAIS` = HHNBPERS − HH_ACT − HH_INACT − HHNBPERS_0_13 (0 ⇒ menos de 65, só 3 exceções: a própria pessoa com 65+ conta como membro 65+), `PERGUNTADO_55` (bloco dos 55 ≠ "Não aplicável"), `SEM_MEMBROS_ATIVOS`. Resultados: sozinho 0,5007 (referência 0,5009), + reg 0,5011 (0,5025), + mediana 0,5038 (0,5042); em média com a referência 0,5053–0,5061 → sem ganho. O modelo já combina estas variáveis sozinho.
- Menopausa declarada antes dos 40: 3 pessoas (PID 874, 905, 8743). O PID 874 (20-24, previsto 50-54, confiança 0,92) é o caso mais forte de provável erro na idade.

## 22. Modelos de outra família, Isolation Forest e ruído da tabela pública (script fora do notebook) — 28/11/2026

Usámos a submissão 7 como referência (0,5089) e escolhemos o limiar da mediana nas quatro partes de treino de cada iteração.

**a) Ruído da tabela pública** (o Kaggle usa ~30% do teste ≈ 1097 pessoas): 2000 subamostras de 1097 pessoas das previsões fora da amostra da sub. 7 → média 0,506, desvio 0,016, intervalo 95% [0,476; 0,537]. Com o mesmo modelo, a tabela pública mostra 0,52 ou mais em 30% dos casos. Diferenças de 0,01–0,02 entre grupos na tabela pública não querem dizer que um modelo é melhor.

**b) Juntar modelos de outra família à média da sub. 7** ("combinar modelos diversos"):
| Variante | Macro F1 | Partes melhores que a sub. 7 |
|---|---|---|
| Logística sozinha (`StandardScaler` + `C=0.01`, pesos `balanced`) + mediana | 0,4484 | — |
| MLP sozinha (1 camada de 64, `early_stopping`, 3 sementes) + mediana | 0,4400 | — |
| sub. 7 + Logística (peso 0,1 / 0,2 / 0,3) | 0,5066 / 0,5042 / 0,5048 | 1/5, 0/5, 1/5 |
| sub. 7 + MLP (peso 0,1 / 0,2 / 0,3) | 0,5078 / 0,5073 / 0,5064 | 2/5, 1/5, 2/5 |
| sub. 7 + Logística + MLP (0,1 cada / 0,2 cada) | 0,5060 / 0,5026 | 1/5 |

→ todas pioram. Os modelos lineares/MLP ficam ~0,06 abaixo dos ordinais de árvores; a diversidade não compensa a diferença de qualidade.

**c) Isolation Forest como variável** (score de anomalia treinado só com as 4 partes de treino; ordinal XGB 1 semente + mediana): 0,4952 vs. 0,5026 sem ele → pior (1/5 partes). Nos testes T18 e T18b também observámos diferenças pequenas (KMeans −0,0009, PCA +0,0036).

Nenhuma destas variantes melhorou o resultado da submissão 7. Ficámos pelos testes locais.
- Script: `experiencias/scripts/exp_diversidade.py`.

## 23. Experiências com a base de 311 atributos e combinações de modelos

Entre outubro e dezembro testámos também uma versão dos dados sem 28 atributos dos blocos de atividade física, alimentação, apoio social e saúde mental. Com o modelo ordinal obtivemos 0,5063 com 311 atributos e 0,5087 com 339. Mantivemos os 339 nos notebooks da entrega.

O código destes testes está no ramo `gpu` (pasta `notebooks/exp/`). Os notebooks desse ramo usam outras versões das bibliotecas, nomeadamente pandas 3 e scikit-learn 1.9, e ficheiros de previsões próprios. As experiências com redes neuronais e TabPFN requerem ainda PyTorch e, no segundo caso, o pacote `tabpfn` e acesso ao modelo.

### Como selecionámos as experiências

Para reduzir o tempo de treino, começámos por testar cada alteração numa divisão fixa de 80% para treino e 20% para validação. Repetíamos o teste nas cinco divisões quando o ganho chegava a 0,010. Inicialmente exigíamos uma melhoria média de 0,010 e um ganho nas cinco divisões. Em dezembro passámos a considerar também ganhos de 0,002 em quatro das cinco divisões ou de 0,005 em três.

Só a alteração da ordem das linhas de treino fez o Macro F1 variar cerca de ±0,007 na divisão inicial (`order_noise.py`). Por isso, nas tabelas seguintes distinguimos os resultados preliminares dos que conseguimos repetir.

### O que correu mal na submissão 11

Tentámos perceber se o modelo melhorava ao retirar do treino os 5%, 10% ou 15% de registos menos compatíveis com a respetiva faixa. Na experiência 9 retirámos 10%. Na 10 substituímos a faixa dos 15% menos compatíveis pela previsão do modelo e obtivemos 0,5364. Na submissão 11 combinámos quatro famílias de modelos e chegámos a 0,546 em validação, mas apenas a 0,48 no Kaggle.

Ao revermos o Notebook 16, percebemos que tínhamos selecionado os registos antes de separar os dados de validação. Em 32,4% das etiquetas alteradas, a decisão dependia de dados que depois usávamos para avaliar o modelo. Os valores de validação das experiências 10 e 11 ficaram, por isso, inflacionados.

Repetimos a seleção em cada iteração, usando apenas as quatro partes de treino. A diferença face ao modelo de referência passou a variar entre −0,008 e +0,0004. Mantivemos as etiquetas originais e analisámos os casos suspeitos em separado no Notebook 4.

### TabPFN e submissões 12 e 13

O TabPFN e o XGBoost coincidiam em cerca de 60% das previsões. Como erravam em casos diferentes, testámos a média das probabilidades dos dois tipos de modelo. A 24 de dezembro voltámos a calcular o Macro F1 com as previsões guardadas e o limiar fixo de 0,40.

| Variante | Macro F1 | Diferença para a sub07 | Partes ganhas |
|---|---|---|---|
| sub07 (referência) | 0,5087 | — | — |
| TabPFN sozinho | 0,4960 | −0,013 | 0/5 |
| Ordinal com as 12 variáveis novas, sozinho | 0,5073 | −0,001 | 2/5 |
| sub07 + ordinal com 12 variáveis (sem TabPFN) | 0,5095 | +0,001 | 3/5 |
| **sub12** = ½ sub07 + ½ TabPFN | 0,5143 | +0,006 | 5/5 |
| **sub13** = ⅓ sub07 + ⅓ TabPFN + ⅓ ordinal com 12 variáveis | **0,5171** | **+0,008** | **5/5** |

A combinação da submissão 13 melhorou o resultado nas cinco divisões. Para a diferença face à submissão 7, o intervalo estimado por *bootstrap* foi de +0,003 a +0,014. Escolhemos os 12 atributos entre nove combinações, pelo que parte do ganho pode dever-se a essa seleção.

As submissões 12 e 13 obtiveram ambas 0,50 no Kaggle. A diferença para os 0,51 da submissão 7 é pequena face à variação que estimámos na secção 22. Para a entrega mantivemos os três modelos ordinais, que conseguimos treinar com as bibliotecas dos notebooks principais. Com o TabPFN, só a validação em CPU demorou cerca de uma hora e quarenta minutos.

### Preparação dos dados

| Experiência | O que se testou | Resultado |
|---|---|---|
| Base de 311 variáveis | Retirar 28 colunas (blocos de atividade física PE, alimentação PN, apoio social SS, saúde mental MH) | Ordinal: 311 = 0,5063 vs. 339 = 0,5087 |
| Média das vistas 311 e 339 | Juntar os dois modelos | 0,5073 |
| Separar `IDADE_MINIMA` e `FAIXA_MINIMA`; contagem de "Não aplicável" por bloco | Variantes das variáveis do NB2 | −0,003 a +0,003 |
| Imputação estratificada + indicadores de falta | Substituir os códigos −1/−2 | −0,003 |
| Idade máxima (`O_ANSWERED`) | Limite superior a partir das perguntas respondidas | −0,006 |
| Tabaco, contagens por domínio, montantes limitados (T/M/O) | Variáveis novas por bloco | 80/20 +0,009 a +0,012; nas 5 partes +0,002 a +0,003 |
| +170 variáveis por linha (somas por bloco, produtos…) | Mais variáveis | −0,005 a −0,011 |
| 20 atributos escolhidos manualmente | Marcos da vida, gravidez, agregado, saúde | +0,0025 (3/5) |
| 12 dos 20 atributos | Combinação usada na submissão 13 | +0,0057 (5/5) no modelo simples |
| One-hot em todas as categóricas (1 133 colunas) | Em vez da codificação ordinal | 0,4698–0,4726 vs. 0,4705 |
| Codificação binária das 22 nominais | Menos colunas | +0,003 no modelo simples; −0,006 no ordinal |
| *Target encoding* feito dentro de cada parte | Média do alvo por categoria | +0,008 no modelo simples; não ajuda o ordinal |
| Sentinelas → NaN + indicadores de falta | Tratamento de não-resposta | +0,005 no modelo simples; −0,0006 no ordinal |
| Remover 6 colunas redundantes (correlação ≥ 0,90) + 7 linhas impossíveis | Limpeza | 80/20 +0,011; 5 partes +0,004 / −0,003 |
| Remover anomalias com Isolation Forest (7 a 200 pessoas) | Limpeza não supervisionada | −0,004 a +0,003 |
| PCA (90%/95% da variância), logaritmos, discretização, L1 | Transformações clássicas | PCA −0,09 a −0,11; assimetria −0,02; L1 −0,02 |
| Validação adversária | Treino e teste vêm da mesma distribuição? | AUC 0,502; deriva máxima 0,05 |

A codificação binária e o *target encoding* melhoraram o classificador simples. Quando repetimos os testes com o ordinal, essa vantagem desapareceu. A validação adversária também não revelou uma separação clara entre os conjuntos de treino e de teste.

### Outros modelos

| Experiência | Resultado |
|---|---|
| Redes neuronais (MLP do scikit-learn; MLP em PyTorch ao estilo das aulas; redes "modernas" com *embeddings*, *dropout*, *batch norm*) | 0,409–0,434 sozinhas; na média com a sub13, −0,002 a −0,010 |
| CatBoost com categóricas nativas | 0,444–0,469 (até 9 min) |
| LightGBM com categóricas nativas | 0,466 |
| DART, Balanced Random Forest | 0,478 / 0,430 |
| Mistura de especialistas (um classificador por grupo de faixas) | +0,004 (4/5) sozinho; pior na média |
| Especialista por par de faixas vizinhas | +0,015 sobre o modelo simples; pior na média com a sub12 |
| *Stacking* (meta-modelo sobre as probabilidades das 3 famílias) | Logística −0,016; HGB −0,035 |
| Otimização de hiperparâmetros do XGBoost e LightGBM (RandomizedSearch, 23 + 20 configurações) | Os parâmetros "ótimos" pioram nas 5 partes (0,4709 vs. 0,4821 por defeito) |
| Convergência do XGBoost | Com lr 0,05, o melhor fica nas ~270 árvores |
| Regressão sobre a faixa com cortes (`(k/15)^γ`) | −0,058 |
| Ranking (*lambdarank*) | 0,10–0,11 |
| Kumo (outro modelo pré-treinado) | 0,35 com 2 000 pessoas de contexto |
| *Self-training* (pseudo-etiquetas no teste) | −0,0001 a +0,0006 |
| Função de perda ordinal (RPS) | +0,0016 (3/5) |

Os especialistas por par de faixas melhoraram o modelo simples em 0,015. Ao combiná-los com a submissão 12, o resultado piorou. Observámos algo semelhante com o *stacking*, em que tanto a regressão logística como o HistGradientBoosting ficaram abaixo da média das probabilidades.

### Seleção automática de atributos e pesos

| Método | O que procurava | Dentro da procura | Na confirmação |
|---|---|---|---|
| Algoritmo genético | Combinação de blocos de variáveis | +0,009 na divisão 80/20 | −0,002 nas 5 partes |
| PSO (enxame de partículas) | Pesos da média das 3 famílias | +0,001 | — |
| *Simulated annealing* | Subconjunto de variáveis | — | −0,025 |
| Evolução diferencial | Pesos por faixa | 0,528 | 0,497 (−0,003) |
| HSPSO-FS (PSO sobre 311 variáveis individuais) | Subconjunto de variáveis | +0,032 | −0,011 a −0,023 |
| *Bandits* (aprendizagem por reforço, NB20) | Blocos de variáveis / decisões por linha | +0,009 / −0,003 | Não confirmado |
| Seleção gulosa de blocos (*forward*) | Blocos de variáveis | +0,014 na divisão 80/20 | −0,004 nas 5 partes (blocos diferentes em cada parte) |
| 16 pesos por faixa sobre as probabilidades | Maximizar o Macro F1 | +0,005 | −0,006 |

A maior diferença surgiu com o HSPSO-FS. Durante a procura, o subconjunto escolhido melhorou o Macro F1 em 0,032. Nas divisões de confirmação perdemos entre 0,011 e 0,023. Acabámos por dar o mesmo peso às três famílias de modelos.

### Decisão a partir das probabilidades

| Experiência | Resultado |
|---|---|
| Calibração por temperatura de cada modelo antes da média | −0,001 a +0,0002 |
| Ajuste das probabilidades do TabPFN às proporções do treino | −0,001 |
| Média de várias sementes no TabPFN e no ordinal com 12 variáveis | +0,0005 |
| Limiar da mediana na sub13 (0,30–0,50) | 0,35–0,45 equivalentes; 0,40 mantém-se |

### Que faixas confundimos mais?

Nesta experiência, 72% dos erros ocorreram entre faixas vizinhas. Os pares 55–59 e 60–64, 65–69 e 70–74, e 70–74 e 75–79 representaram, respetivamente, 11%, 9,5% e 8% dos erros.

Ao treinar classificadores para distinguir apenas duas faixas, obtivemos uma AUC média de 0,77 para faixas vizinhas e de 0,998 para faixas afastadas. Mesmo entre os perfis que se repetiam nos 40 atributos mais importantes, 78% apareciam em mais de uma faixa.

Na curva de aprendizagem, o Macro F1 passou de 0,417 para 0,471 à medida que aumentámos o conjunto de treino. Também agrupámos faixas consecutivas e obtivemos 0,61 com 12 classes, 0,64 com 10 e 0,83 com 5. Estes valores correspondem a problemas de classificação diferentes do proposto no enunciado.

### Agrupamento dos perfis

Com 16 grupos, o KMeans obteve um índice de Rand ajustado (ARI) de 0,097 ± 0,006 e uma pureza de 23%. Com apenas dois grupos, a diferença mais evidente foi a proporção de pessoas com pelo menos 55 anos, de 98,1% num grupo e 13,8% no outro.

Usar as distâncias aos centros do KMeans como atributos fez o Macro F1 descer 0,001. O erro de reconstrução da PCA apresentou uma correlação de 0,004 com a idade e de 0,03 com o erro do modelo. Ficámos por este teste e repetimos a comparação entre KMeans, KMedoids e DBSCAN com os 339 atributos na secção 28.

## 24. Testes complementares para o relatório — 29/12/2026

Guardámos estes testes em [testes_relatorio.py](scripts/testes_relatorio.py). No primeiro voltámos a treinar os modelos. Nos outros dois usámos as previsões guardadas em `data/`.

**a) Quanto depende o modelo do corte dos 55 anos?** Gradient Boosting da secção 7 do Notebook 2, sem a correção pela idade mínima. O bloco dos 55 são as 17 perguntas feitas só a partir dessa idade (`HA1A`–`HA1G`, `HA2`, `HA3`, `PC1A`–`PC1E`, `PC2`, `PC3`, `IN15`), retiradas com as 2 variáveis que as resumem (`N_DIFICULDADES`, `N_NAO_APLICAVEL`).

| Variáveis usadas | Nº | Macro F1 | Acerto exato | A ≤ 1 faixa | Erros ≥ 3 faixas | Erros que cruzam os 55 |
|---|---|---|---|---|---|---|
| Todas | 339 | 0,469 | 47,3% | 84,7% | 490 | 5 |
| Sem o bloco dos 55 | 320 | 0,436 | 43,0% | 82,1% | 637 | 621 |
| Sem o bloco dos 55 nem a idade mínima | 318 | 0,439 | 43,1% | 82,1% | 644 | 626 |

- Sem o bloco, o Macro F1 desce 0,033 e os erros que cruzam os 55 anos passam de 5 para 621. O bloco é o que torna esse corte quase perfeito.
- O modelo continua a funcionar sem ele (0,436): a maior parte da informação sobre a idade está nas outras respostas.
- Retirar também a `IDADE_MINIMA` e a `FAIXA_MINIMA` não muda nada (+0,003, dentro do ruído).
- O teste foi feito com o Gradient Boosting e não com o modelo final (165 modelos). Indica a ordem de grandeza, não o valor exato para o modelo final.

**b) O limiar de 5% das anomalias (Notebook 4, secção 4.2) é razoável?**

| Limiar de `P_DECLARADA` | Pessoas | % do treino | Das quais com erro ≥ 3 faixas |
|---|---|---|---|
| 1% | 10 | 0,09% | 8 |
| 2,5% | 14 | 0,13% | 10 |
| **5% (usado)** | **37** | **0,34%** | **26** |
| 10% | 75 | 0,68% | 53 |

- O número de pessoas depende do limiar, mas é sempre inferior a 1% do treino. A conclusão (perfis anómalos são muito raros) não depende da escolha.

**c) O que faz a correção pela idade mínima no modelo final (sub. 14)?** Mesmos limiares de confiança nas duas versões.

| Versão | Macro F1 | Acerto exato | Erros ≥ 3 faixas |
|---|---|---|---|
| Sem correção | 0,5070 | 50,03% | 225 |
| Com correção (sub. 14) | 0,5077 | 50,08% | 226 |

- Só altera 9 das 10 962 previsões: 6 passam a estar certas e 3 continuam erradas. O ganho (+0,0007) está dentro do ruído.
- Mantém-se por coerência lógica (a previsão nunca contradiz uma idade que a pessoa declarou), e não pelo ganho.

## 25. Seleção de variáveis por correlação — 29/12/2026

**Pergunta:** compensa retirar variáveis pouco correlacionadas com a idade, ou muito correlacionadas entre si? No Notebook 2 só foram retiradas as quase constantes (70) e as duplicadas (6). Script: `experiencias/scripts/exp_selecao_correlacao.py`.

**Como foi feito:** partimos das 339 variáveis finais, com o modelo e a validação da secção 7 do Notebook 2 (Gradient Boosting, 5 partes, sem a correção pela idade mínima). Usámos a correlação de Spearman em valor absoluto (|ρ|). A seleção foi calculada só com o treino de cada parte, por isso o nº de variáveis varia um pouco entre partes. Nos pares com |ρ| ≥ 0,90, fica a variável mais correlacionada com a idade.

| Variáveis retiradas | Variáveis que ficam | Macro F1 | Desvio padrão | Diferença | Partes em que melhora |
|---|---|---|---|---|---|
| **Nenhuma (referência)** | **339** | **0,4688** | 0,0074 | — | — |
| \|ρ\| com a idade < 0,01 | 320–322 | 0,4662 | 0,0077 | −0,003 | 2/5 |
| \|ρ\| com a idade < 0,05 | 270–279 | 0,4610 | 0,0042 | −0,008 | 0/5 |
| \|ρ\| com a idade < 0,10 | 210–213 | 0,4394 | 0,0060 | −0,029 | 0/5 |
| \|ρ\| com a idade < 0,15 | 152–153 | 0,4402 | 0,0058 | −0,029 | 0/5 |
| \|ρ\| entre variáveis ≥ 0,90 | 278–279 | 0,4614 | 0,0072 | −0,007 | 0/5 |
| \|ρ\| com a idade < 0,05 e entre variáveis ≥ 0,90 | 221–227 | 0,4527 | 0,0067 | −0,016 | 0/5 |

- **Nenhum filtro melhora o modelo.** Mantêm-se as 339 variáveis.
- **Correlação baixa com a idade não significa variável inútil.** O Spearman só mede relações que sobem ou descem sempre. Por exemplo, a % de casados sobe até aos 65-69 anos e depois desce (Notebook 4, secção 5.1): `MARSTALEGAL_Casado` fica abaixo de 0,15 e seria retirada. O mesmo acontece à `IDADE_MINIMA` com o limiar de 0,05. As árvores aproveitam estas relações e as combinações entre variáveis.
- **Variáveis muito correlacionadas entre si não são iguais.** Muitas destas correlações vêm do "Não aplicável" partilhado (ex.: `PC1A`–`PC1D` e `IN15`, só perguntadas a partir dos 55 anos). Entre quem respondeu, cada pergunta traz informação própria, que se perde ao retirá-la.
- **Cautela:** as quedas até 0,01 (limiares de 0,01 e 0,05 com a idade, e filtro de 0,90 entre variáveis) são da ordem do ruído da validação. Mostram que não há ganho, mas não medem bem o tamanho da perda. As dos limiares de 0,10 e 0,15 são claras.
- **Limitação:** o teste foi feito com o Gradient Boosting, não com o modelo final (165 modelos).
- Na secção 23 combinámos o filtro de 0,90 com a remoção de sete registos. Aqui avaliámos o efeito do filtro em separado.

## 26. Correção da idade mínima: a `IN26` não é uma idade — 30/12/2026

**O erro:** a `IDADE_MINIMA` e a `FAIXA_MINIMA` (Notebook 2, secção 6) usavam a `IN26` como idade declarada. Ao consultarmos o dicionário de variáveis, verificámos que a `IN26` é a semana de gravidez da primeira consulta de vigilância. Quem respondeu "32 semanas" ficava com idade mínima de 32 anos.

**Porque não foi detetado antes:** a verificação (secção 8) só media quantas vezes o valor ultrapassa a idade da pessoa. Como a `IN26` tem valores baixos (mediana 6, máximo "33 ou mais"), passava quase sempre (1 violação em 1 334).

**A correção:** a `IN26` saiu do cálculo da idade mínima e continua como variável normal. Os Notebooks 2, 3 e 4 foram corridos de novo, com as caches refeitas.

| | Antes | Depois |
|---|---|---|
| Pessoas cuja idade mínima muda (treino / teste) | — | 7 / 3 |
| Pessoas cuja faixa mínima muda (treino / teste) | — | 5 / 3 |
| Casos com faixa mínima acima da real | 4 | 3 (sai o PID 11385) |
| Gradient Boosting do Notebook 2, conjunto final | 0,4742 | 0,4688 |
| Gradient Boosting otimizado + correção (NB3, secção 5) | 0,4752 | 0,4710 |
| Ordinal XGBoost sozinho (NB3, 7.4) | 0,5039 | 0,4995 |
| Ordinal + regressor (NB3, 7.5) | 0,5051 | 0,5024 |
| **Modelo final (NB3, 7.7)** | **0,5089** | **0,5077** |
| Anomalias (NB4): total / erros de registo / excecionais / artefactos | 51 / 7 / 40 / 4 | 51 / 6 / 41 / 4 |

- **O desempenho não muda de forma relevante:** as diferenças (0,001 a 0,005) estão dentro do ruído da validação. A correção é feita para o trabalho ficar certo, não pelo resultado.
- **A idade mínima ajuda menos do que pensávamos.** No Gradient Boosting do Notebook 2, o ganho desta variável passa de +0,008 para +0,0025 (0,4663 → 0,4688). O ganho anterior era sobretudo ruído: a correção só mexe em 7 pessoas do treino. O papel principal da idade mínima é corrigir previsões impossíveis e detetar incoerências.
- **No teste**, 3 584 das 3 655 previsões do modelo final são iguais às da submissão 7 (98,1%). No Kaggle, a submissão 14 obteve 0,51, o mesmo valor da submissão 7.
- **Novo modelo final: submissão 14** (`sub14_ordinal_3modelos_corrigido.csv`). Os ficheiros das submissões 1 a 7 mantêm-se como foram enviados ao Kaggle.
- **As secções 8 a 23 deste registo são anteriores à correção.** Cada experiência foi comparada com uma referência da mesma altura, por isso as conclusões mantêm-se. As secções 24 e 25 já foram repetidas com os dados corrigidos.

## 27. Anomalias sem as variáveis que revelam a idade (Notebook 4, secção 4.5) — 30/12/2026

Algumas perguntas do inquérito só se aplicam a partir de determinada idade. Quisemos perceber que casos deixávamos de sinalizar por o modelo reconhecer a faixa através das perguntas a que a pessoa tinha acesso.

**O teste:** o mesmo modelo ordinal do Notebook 4 (5 sementes, 5 partes, limiar de 5%), sem essas variáveis. Decisão igual nas três versões: faixa mais provável se a confiança for ≥ 0,35, senão a mediana.

| | Todas as variáveis | Sem o bloco dos 55 | Só perfil |
|---|---|---|---|
| Variáveis | 339 | 320 | 297 |
| Macro F1 | 0,502 | 0,475 | 0,421 |
| Previsões que cruzam os 55 | 4 | 548 | 868 |
| **Anomalias** | **37** | **47** | **68** |
| Das quais já na secção 4.2 | 37 | 26 | 22 |
| Anomalias que cruzam os 55 | 4 | 19 | 35 |
| Anomalias com erro ≥ 4 faixas | 17 | 27 | 50 |
| Distância média (faixas) | 3,5 | 3,9 | 4,5 |

- "Só perfil" retira também o módulo de saúde da mulher (só até aos ~55 anos) e `HH_ACT`/`HH_INACT` (só contam menores de 65).
- 46 anomalias são novas. Em 22 delas, o modelo principal dava ≥ 50% de compatibilidade com a idade declarada.
- **Decisão:** o modelo final da competição não muda (sub. 14). Para as anomalias, a lista principal (51 pessoas) é completada com a do modelo só com perfil (68 pessoas).
- **Cautela:** o modelo só com perfil é mais fraco, por isso parte das novas anomalias pode ser erro dele.

## 28. Clustering: KMeans, KMedoids e DBSCAN — 30/12/2026

**Pergunta:** sem ver a idade, as pessoas formam grupos que coincidem com as 16 faixas? O Notebook 4 (secção 5.3) responde com o KMeans. Aqui comparamos três métodos, com código adaptado do Notebook 06 do ramo `gpu` e as 339 variáveis finais. Script: `experiencias/scripts/exp_clustering.py` (~15 s).

Em cada uma das 5 partes, os grupos são formados só com o treino e as pessoas da validação são atribuídas depois. O alvo só serve para medir.

| Método | ARI | Pureza | Grupos | Ruído |
|---|---|---|---|---|
| KMeans (k = 16) | 0,095 ± 0,004 | 23,4% | 16 | — |
| KMedoids (k = 16, amostra de 2 000, 30 componentes SVD) | 0,075 ± 0,010 | 21,3% | 16 | — |
| DBSCAN (`min_samples` = 5, `eps` ≈ 21,3) | 0,000 | 9,9% | 1 (quase todos) | 6,9% |

- ARI: 0 = acaso, 1 = grupos iguais às faixas. Pureza: % de pessoas da faixa mais comum do seu grupo; com um só grupo seria 9,7%.
- O `eps` do DBSCAN é o quantil 90% da distância ao 5.º vizinho, calculado no treino. Em 3 das 5 partes aparece um 2.º grupo, mas só com 5 ou 6 pessoas.
- **Conclusão:** nenhum método reencontra as faixas. O DBSCAN junta quase toda a gente, ou seja, com estes parâmetros não há zonas densas separadas. Concorda com a secção 5.3 do Notebook 4.
- Com 311 atributos obtivemos valores quase iguais: KMeans 0,097, KMedoids 0,079 e DBSCAN 0,000 com 6,7% de ruído.

## Registo de submissões

| # | Data | Modelo | Validação | Kaggle |
|---|---|---|---|---|
| 1 | 25/10/2026 | Árvore de decisão (depth 8), dados v1 | 0,407 | 0,40 |
| 2 | 26/10/2026 | Regressão Logística (C=0,01), dados v2 | 0,426 | 0,43 |
| 3 | 26/10/2026 | Gradient Boosting (por defeito) + correção, dados v3 | 0,467 | 0,46 |
| 4 | 26/10/2026 | Gradient Boosting otimizado + correção, dados finais | 0,475 | 0,45 |
| 5 | 27/10/2026 | XGBoost + regressor HGB (limiar 0,35) + correção | 0,489 | 0,48 |
| 6 | 27/10/2026 | Ordinal Frank & Hall (XGBoost, 5 sementes × 300) + regressor HGB (limiar 0,35) + correção | 0,506 (script; 0,505 no notebook, secção 7.5) | 0,49 |
| 7 | 28/10/2026 | Média de 3 ordinais (XGB ×5 + LGBM ×4 + HGB ×2) + mediana se confiança < 0,40 + correção (script fora do notebook) | 0,509 | **0,51** |
| 11 | 04/11/2026 | 4 famílias ordinais com etiquetas substituídas (relabel) — fuga de informação | 0,546 (inflacionada) | 0,48 |
| 12 | dez. 2026 | ½ sub. 7 + ½ TabPFN | 0,514 | 0,50 |
| 13 | dez. 2026 | ⅓ sub. 7 + ⅓ TabPFN + ⅓ ordinal com 12 variáveis novas | 0,517 | 0,50 |
| **14** | 30/12/2026 | O mesmo modelo da sub. 7, com a idade mínima corrigida, sem incluir `IN26` no cálculo da idade mínima (secção 26) — **modelo final** | 0,508 | **0,51** |

Os candidatos 8, 9 e 10 ficaram apenas no ramo `gpu` (pasta `submissions/`). Não os enviámos para o Kaggle. Nesse ramo, `sub07_frank_hall.csv` também é um ensaio local. O ficheiro da submissão 7 é `sub07_ordinal_3modelos_mediana.csv`.

A tabela mantém os valores arredondados das execuções da época. Por exemplo, na submissão 6 obtivemos 0,506 no script e 0,505 no notebook. Para comparar as submissões 7 e 14 com o mesmo procedimento, usámos os resultados do Notebook 3 apresentados na secção 26 (0,5089 e 0,5077).
