# Experiências do ramo do Rui (`rui-1` e `gpu`) — resumo consolidado

Este documento junta, num só sítio e em português, as experiências feitas pelo Rui entre outubro e dezembro de 2026. Estavam espalhadas por cerca de 18 documentos (`docs/`), 20 notebooks e 70 scripts (`notebooks/exp/`), em inglês e português misturados. O objetivo é servir de base ao relatório.

- **Onde está o código:** ramo `origin/gpu` (último commit `05bc1ce`, 15/12/2026), que contém também todo o ramo `origin/rui-1`. A tabela original, com todos os veredictos, está em `notebooks/exp/README.md` desse ramo.
- **O que não foi trazido para o `main` e porquê:** os notebooks do Rui usam outra base (311 features), outro ambiente (pandas 3, scikit-learn 1.9, TabPFN, PyTorch) e caches que só existem no ramo dele. Não correm no `main` sem alterações. Ficam no histórico do git como evidência.
- **Experiências anteriores do Rui** (outubro, Notebooks 4–6 dele): estão no `registo_experiencias.md`, secção 16.

Faixas: 0 = 15-17, 1 = 18-19, 2 = 20-24, …, 9 = 55-59, 10 = 60-64, …, 15 = 85+.

---

## 1. Como o Rui avaliava as experiências

- **As mesmas 5 partes** que nós (`StratifiedKFold(5, shuffle=True, random_state=42)`) e a mesma métrica (Macro F1).
- **Avaliação em dois passos:**
  1. **"Ecrã":** teste rápido numa divisão 80/20 do treino (sempre a mesma). Só passava ao passo 2 com um ganho de pelo menos **+0,010**.
  2. **Confirmação nas 5 partes.** No início exigia **+0,010 e ganho nas 5 partes**. A partir de dezembro passou a usar uma regra mais branda: +0,002 e ganho em 4 das 5 partes, ou +0,005 e ganho em 3 das 5.
- **Ruído medido:** só mudar a ordem das linhas de treino altera o resultado do "ecrã" em ±0,007 (`order_noise.py`). Diferenças menores do que isso não querem dizer nada.
- Muitos ganhos do "ecrã" desapareceram nas 5 partes. Isto mostra que testar dezenas de ideias na mesma divisão acaba por encontrar ganhos que são só sorte.

---

## 2. Submissões do Rui

| Submissão | O que é | Validação | Kaggle (público) | Estado |
|---|---|---|---|---|
| sub09 | Ordinal (5 sementes) + mediana, treinado sem os 10% de pessoas "mais duvidosas" | — | Não submetida | Retirada (ver secção 3) |
| sub10 | Ordinal com as etiquetas dos 15% "mais duvidosos" substituídas | 0,5364 (inflacionado) | Não submetida | Retirada (ver secção 3) |
| **sub11** | Média de 4 famílias com etiquetas substituídas | 0,546 (inflacionado) | **0,48** | **Retirada:** foi esta submissão que revelou a fuga de informação |
| **sub12** | 50% sub07 + 50% TabPFN | **0,5143** (ganha nas 5 partes) | 0,50 (abaixo da sub07, 0,51) | Não adotada |
| **sub13** | ⅓ sub07 + ⅓ TabPFN + ⅓ ordinal com 12 features novas | **0,5171** (ganha nas 5 partes) | 0,50 (abaixo da sub07, 0,51) | Não adotada |

Os ficheiros `sub05_combined`, `sub06_xgb`, `sub07_frank_hall`, `sub07b`, `sub08`, `sub02b` e `teste_rui` do ramo são candidatos locais, nunca submetidos. Atenção: `sub07_frank_hall.csv` (do Rui) **não** é a nossa sub07 (`sub07_ordinal_3modelos_mediana.csv`).

---

## 3. A lição mais importante: a fuga de informação do "relabel" (Notebook 16)

**A ideia:**
- Algumas pessoas têm respostas muito pouco típicas da sua faixa (erros de registo ou perfis excecionais).
- O Rui tentou primeiro **retirá-las do treino** ("quarentena": os 5%, 10% ou 15% piores).
- Depois tentou **substituir-lhes a faixa** pela que o modelo previa ("relabel").

**O que parecia:** a validação subiu de 0,509 para **0,52–0,546**, um ganho enorme.

**O que aconteceu no Kaggle:** a sub11 (0,546 na validação) deu **0,48**, uma diferença de −0,066. Até aí, a diferença entre validação e Kaggle tinha sido sempre de ±0,016.

**Porquê (Notebook 16):**
- As pessoas "duvidosas" eram escolhidas com previsões calculadas sobre **todo** o treino. Isso inclui a parte que depois servia para avaliar.
- O Rui mediu que 32,4% das etiquetas alteradas dependiam da parte de avaliação.
- Ou seja, o modelo era avaliado em dados que já tinham sido "arrumados" a pensar nele. A inflação foi de +0,036 a +0,061.
- Refeito de forma honesta (escolher as pessoas só com as 4 partes de treino), o relabel deixa de ajudar: diferenças entre −0,008 e +0,0004.

**Lição para o relatório:** tudo o que se decide com o alvo (que linhas retirar, que etiquetas mudar, que features escolher) tem de ser decidido **dentro** de cada parte da validação cruzada, só com as partes de treino. Caso contrário, a validação mente. É também por isso que, no nosso Notebook 4, as anomalias foram identificadas mas **não** retiradas do treino.

O commit `0b83faa` do `main` ("0.59", outubro) teve o mesmo problema: uma limpeza feita sobre todos os dados antes da validação. A submissão seguinte deu 0,40.

---

## 4. TabPFN: o único ganho real (sub12 e sub13)

**O que é o TabPFN:**
- É uma rede neuronal (*transformer*) **pré-treinada** pelos autores em milhões de problemas tabulares artificiais.
- Não é treinado no nosso problema no sentido habitual: recebe o treino inteiro como "contexto" e prevê o teste diretamente.
- **Está fora das técnicas das aulas.** Precisa de PyTorch e do pacote `tabpfn` (versão 9.2.0), e de aceitar a licença no site do fabricante.
- No CPU demora cerca de 25 minutos a prever o teste e cerca de 1,6 horas a calcular as 5 partes da validação.

**Resultados (5 partes; recalculados por nós a 24/12 com as previsões guardadas pelo Rui, limiar 0,40 fixo):**

| Variante | Macro F1 | Diferença para a sub07 | Partes ganhas |
|---|---|---|---|
| sub07 (referência) | 0,5087 | — | — |
| TabPFN sozinho | 0,4960 | −0,013 | 0/5 |
| Ordinal com as 12 features novas, sozinho | 0,5073 | −0,001 | 2/5 |
| sub07 + ordinal com 12 features (sem TabPFN) | 0,5095 | +0,001 | 3/5 |
| **sub12** = ½ sub07 + ½ TabPFN | 0,5143 | +0,006 | 5/5 |
| **sub13** = ⅓ sub07 + ⅓ TabPFN + ⅓ ordinal com 12 features | **0,5171** | **+0,008** | **5/5** |

- **Porque ajuda:** o TabPFN sozinho é pior, mas erra **em pessoas diferentes** das que os modelos de árvores erram: no teste do Rui, o TabPFN e o XGBoost só davam a mesma previsão em cerca de 60% das pessoas. Na média, os erros compensam-se em parte.
- **Intervalo de confiança** (bootstrap) da diferença sub13 − sub07: [+0,003; +0,014]. O ganho na validação é real.
- **As 12 features novas** (rácios do agregado, idade da última gravidez + 15, gravidade da falta de autonomia, doenças por década de vida…) foram escolhidas entre 9 combinações. O ganho delas é por isso ligeiramente otimista. Sozinhas não ajudam; só ajudam na mistura com o TabPFN.
- **No Kaggle**, a sub12 e a sub13 deram ambas 0,50, contra 0,51 da sub07. Com cerca de 1 100 pessoas na tabela pública, o ruído é de ±0,016. Um ganho de +0,008 não se consegue ver lá, nem para o bem nem para o mal.
- **Decisão do grupo:** o modelo final continua a ser a **sub07** (desde 30/12 na versão com a idade mínima corrigida, a sub14; ver `registo_experiencias.md`, secção 26. As experiências do Rui são anteriores a essa correção). Tem um ganho na validação de apenas +0,008, não confirmado no Kaggle, e foi construída só com técnicas das aulas e reproduzível nos nossos notebooks. A sub13 é apresentada no relatório como a melhor experiência não adotada.

---

## 5. Dados e features

| Experiência | O que se testou | Resultado | Veredicto |
|---|---|---|---|
| Base de 311 features | Retirar 28 colunas (blocos de atividade física PE, alimentação PN, apoio social SS, saúde mental MH) | Ordinal: 311 = 0,5063 vs. 339 = 0,5087 | Ruído. A entrega fica na base de 339 |
| Média das vistas 311 e 339 | Juntar os dois modelos | 0,5073 | Fica entre os dois |
| Separar `IDADE_MINIMA` e `FAIXA_MINIMA`; contagem de "Não aplicável" por bloco | Variantes das features do NB2 | −0,003 a +0,003 | Abaixo da barra |
| Imputação estratificada + indicadores de falta | Substituir os códigos −1/−2 | −0,003 | Pior |
| Idade máxima (`O_ANSWERED`) | Limite superior a partir das perguntas respondidas | −0,006 | Pior |
| Tabaco, contagens por domínio, montantes limitados (T/M/O) | Features novas por bloco | "Ecrã" +0,009 a +0,012; nas 5 partes +0,002 a +0,003 | Desaparece nas 5 partes |
| +170 features por linha (somas por bloco, produtos…) | Mais features | −0,005 a −0,011 | Pior: mais features não ajudam |
| 20 features curadas | Marcos da vida, gravidez, agregado, saúde | +0,0025 (3/5) | Abaixo da regra |
| **12 das 20 features** | Melhor combinação | +0,0057 (5/5) no modelo simples | Adotada só para a sub13 |
| One-hot em todas as categóricas (1 133 colunas) | Em vez da codificação ordinal | 0,4698–0,4726 vs. 0,4705 | Igual: a codificação ordinal não perde informação |
| Codificação binária das 22 nominais | Menos colunas | +0,003 no modelo simples; −0,006 no ordinal | Rejeitada |
| *Target encoding* feito dentro de cada parte | Média do alvo por categoria | +0,008 no modelo simples; não ajuda o ordinal | Não entra na entrega |
| Sentinelas → NaN + indicadores de falta | Tratamento de não-resposta | +0,005 no modelo simples; −0,0006 no ordinal | Rejeitada |
| Remover 6 colunas redundantes (correlação ≥ 0,90) + 7 linhas impossíveis | Limpeza | "Ecrã" +0,011; 5 partes +0,004 / −0,003 | Rejeitada (ruído) |
| Remover anomalias com Isolation Forest (7 a 200 pessoas) | Limpeza não supervisionada | −0,004 a +0,003 | Sem efeito |
| PCA (90%/95% da variância), logaritmos, discretização, L1 | Transformações clássicas | PCA −0,09 a −0,11; assimetria −0,02; L1 −0,02 | Pior: as árvores não precisam destas transformações |
| Validação adversária | Treino e teste vêm da mesma distribuição? | AUC 0,502 (= acaso); deriva máxima 0,05 | Treino e teste são equivalentes |

---

## 6. Modelos

| Experiência | Resultado | Veredicto |
|---|---|---|
| Redes neuronais (MLP do scikit-learn; MLP em PyTorch ao estilo das aulas; redes "modernas" com *embeddings*, *dropout*, *batch norm*) | 0,409–0,434 sozinhas; na média com a sub13, −0,002 a −0,010 | ~0,08 abaixo das árvores; pioram a média |
| CatBoost com categóricas nativas | 0,444–0,469 (até 9 min) | Igual ou pior do que o XGBoost |
| LightGBM com categóricas nativas | 0,466 | Igual ou pior |
| DART, Balanced Random Forest | 0,478 / 0,430 | Sem ganho |
| Mistura de especialistas (um classificador por grupo de faixas) | +0,004 (4/5) sozinho; pior na média | Rejeitada |
| Especialista por par de faixas vizinhas | +0,015 sobre o modelo simples; pior na média com a sub12 | Rejeitada |
| *Stacking* (meta-modelo sobre as probabilidades das 3 famílias) | Logística −0,016; HGB −0,035 | Pior: o meta-modelo decora as previsões. A média simples ganha |
| Otimização de hiperparâmetros do XGBoost e LightGBM (RandomizedSearch, 23 + 20 configurações) | Os parâmetros "ótimos" pioram nas 5 partes (0,4709 vs. 0,4821 por defeito) | A receita atual mantém-se |
| Convergência do XGBoost | Com lr 0,05, o melhor fica nas ~270 árvores | As 300 árvores do ordinal estão no ponto certo |
| Regressão sobre a faixa com cortes (`(k/15)^γ`) | −0,058 | Muito pior do que os 15 binários |
| Ranking (*lambdarank*) | 0,10–0,11 | Inútil |
| Kumo (outro modelo pré-treinado) | 0,35 com 2 000 pessoas de contexto | Muito pior; não cabe na memória com o treino todo |
| *Self-training* (pseudo-etiquetas no teste) | −0,0001 a +0,0006 | Neutro |
| Função de perda ordinal (RPS) | +0,0016 (3/5) | Abaixo da barra |

---

## 7. Procuras automáticas (todas acabaram em sobreajuste)

O Rui testou vários algoritmos de procura para escolher features ou pesos automaticamente. Em todos, o ganho encontrado dentro da procura **desapareceu** quando avaliado em dados novos.

| Método | O que procurava | Dentro da procura | Em dados novos |
|---|---|---|---|
| Algoritmo genético | Combinação de blocos de features | +0,009 no "ecrã" | −0,002 nas 5 partes |
| PSO (enxame de partículas) | Pesos da média das 3 famílias | +0,001 | — |
| *Simulated annealing* | Subconjunto de features | — | −0,025 |
| Evolução diferencial | Pesos por faixa | 0,528 | 0,497 (−0,003) |
| HSPSO-FS (PSO sobre 311 features individuais) | Subconjunto de features | +0,032 | **−0,011 a −0,023** (o caso mais claro) |
| *Bandits* (aprendizagem por reforço, NB20) | Blocos de features / decisões por linha | +0,009 / −0,003 | Não confirmado |
| Seleção gulosa de blocos (*forward*) | Blocos de features | +0,014 no "ecrã" | −0,004 nas 5 partes (blocos diferentes em cada parte) |
| 16 pesos por faixa sobre as probabilidades | Maximizar o Macro F1 | +0,005 | −0,006 |

**Lição:** com cerca de 11 000 pessoas e 16 faixas, qualquer procura com muitos graus de liberdade encontra padrões que são só ruído. Regras simples e fixadas antes de olhar para os resultados (como a média de ⅓ cada, ou o limiar 0,40) são mais fiáveis.

---

## 8. Regras de decisão sobre as probabilidades

| Experiência | Resultado | Veredicto |
|---|---|---|
| Calibração por temperatura de cada modelo antes da média | −0,001 a +0,0002 | Rejeitada |
| Ajuste das probabilidades do TabPFN às proporções do treino | −0,001 | Rejeitada |
| Média de várias sementes no TabPFN e no ordinal com 12 features | +0,0005 | Sem efeito |
| Limiar da mediana na sub13 (0,30–0,50) | 0,35–0,45 equivalentes; 0,40 mantém-se | — |

---

## 9. Porque é difícil passar de ~0,51 (diagnóstico)

O Rui juntou várias provas de que o limite está nos dados, e não nos modelos:

- **72% dos erros são para a faixa vizinha.** Os pares mais confundidos: 55-59 ↔ 60-64 (11% dos erros), 65-69 ↔ 70-74 (9,5%) e 70-74 ↔ 75-79 (8%).
- **Faixas vizinhas quase indistinguíveis:** um classificador só para separar duas faixas vizinhas tem AUC média de 0,77 (de 0,61 a 1,00). Para comparar, faixas afastadas dão 0,998.
- **Pessoas iguais em faixas diferentes:** com as 10 variáveis mais fortes, 100% dos perfis repetidos aparecem em faixas diferentes. Com as 40 mais fortes, ainda 78%. Exemplo: 3 pessoas com as mesmas respostas, em 35-39, 45-49 e 55-59.
- **Curva de aprendizagem:** o Macro F1 sobe de 0,417 para 0,471 com mais dados, mas cada vez mais devagar.
- **Com menos faixas, o mesmo modelo dá muito mais:** 12 faixas → 0,61; 10 faixas → 0,64; 5 faixas → 0,83. Os valores de 0,62–0,65 que se ouviam de outros grupos são compatíveis com um alvo mais grosseiro, não com as 16 faixas.

---

## 10. Análise não supervisionada (Notebook 06 do Rui)

- **KMeans com k = 16** (339 ou 311 features padronizadas, sem o alvo): ARI de 0,09–0,11 face às faixas reais. Os grupos naturais **não** coincidem com as faixas. Repetido dentro das 5 partes, dá ARI 0,097 ± 0,006 e pureza de 23%.
- **KMedoids** (amostra de 2 000, 30 componentes SVD): ARI 0,079. **DBSCAN**: junta toda a gente num só grupo (6,7% de ruído).
- **PCA como "autoencoder" simples:** o erro de reconstrução não tem relação com a idade (ρ = 0,004) nem com o erro do modelo (ρ = 0,03). Por isso o autoencoder com rede neuronal não foi treinado.
- **Distâncias ao KMeans como features:** −0,001. Sem ganho.
- Esta análise foi integrada no **nosso Notebook 4, secção 5.3** (KMeans, versão simplificada sobre a base de 339).
- A comparação dos três métodos foi repetida com as 339 features finais: `scripts/exp_clustering.py` (`registo_experiencias.md`, secção 28).

---

## 11. Lições principais (para o relatório)

1. **O maior ganho de todo o projeto foi a formulação ordinal** (+0,024 sobre o XGBoost de 16 classes). Nenhuma das cerca de 100 experiências do Rui se aproximou disto.
2. **Validação honesta:** a fuga de informação do relabel (secção 3) é o melhor exemplo do projeto de como uma validação mal feita engana. A sub11 é a prova no Kaggle.
3. **Ganhos pequenos no "ecrã" são quase sempre ruído:** dos cerca de 15 candidatos que passaram o "ecrã", só a mistura com o TabPFN se confirmou nas 5 partes.
4. **Mais complexidade não compensa:** redes neuronais, *stacking*, procuras automáticas e centenas de features novas ficaram todas abaixo ou ao nível da receita simples.
5. **O limite está nos dados:** pessoas com respostas iguais em faixas diferentes e faixas vizinhas quase indistinguíveis explicam o patamar de ~0,51.
