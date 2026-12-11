# Guião da apresentação de checkpoint — DAA 2026/27

**Duração:** 10 min, dois oradores de 5 min. **Língua:** PT-PT.
**Ecrã partilhado = branch `main`**: `Notebook_01–04.ipynb`, `registo_experiencias.md`,
`submissions/sub01–07*.csv`. `cN` = célula N do notebook indicado (numeração do `main`).
O que não está no `main` é marcado `[ramo]` e só é dito de palavra.

| Orador | Bloco | Minutos |
|---|---|---|
| 1 | O que aprendemos com os dados + decisões de tratamento | 0:00–5:00 |
| 2 | Modelos, interpretação e só no fim as experiências | 5:00–10:00 |

**Regras:** sem desculpas; "CV observada" e "estimativa" quando for o caso; declarar a base
(339/311) e a OOF ao lado de cada número; números retratados só no contexto da retração.
Ritmo: 4:30 por orador, 30 s de folga. Número fora do guião → "não medimos".

---

## Orador 1 — O que aprendemos com os dados e como os tratámos (0:00–5:00)

[0:00] **O problema e a métrica.**
- Prever `AGE_RANGE` (16 faixas, 0–15) do INS 2019; 10 962 treino, 3 655 teste, 236 variáveis.
- Métrica Macro-F1, não accuracy: as classes rara e comum pesam o mesmo. Rácio 6,17× (172 vs 1 062 casos); prever sempre a maior dá 0,011. *(NB01 c10, c13)*

[0:40] **O que a exploração nos disse.**
- Integridade: zero duplicados, `PID` único, `HHID` único por linha. *(c7)*
- A falta não é `NaN`: vem como texto "Sem resposta" (210 colunas) e "Não aplicável" (109 colunas). Só `IN16` tem `NaN` verdadeiro, e é "Não aplicável" mal codificado. *(c16, c19, c22)*
- 198 categóricas, 30 numéricas mistas, 6 colunas com limites de escala (`>=7`, `>=3`, `>=25`, `>=60`), `PE7`/`PE9` em HHMM e `PA1` com cinco códigos de resposta, não uma data. *(c25, c31, c34, c37)*
- Distribuições muito assimétricas (`IN59` até 8 000, `IN55` até 7 000). *(c43)*
- **Descoberta central:** os sinais mais fortes com a idade são `IN24` (ρ 0,81), `HH_ACT` (−0,66), `IN4` (0,57), `IN3` (0,44), `IN45` (0,43) e, entre categóricas, `MAINSTAT`. Muitos são *routing* do questionário ou marcos de vida, não biologia — e separam as grandes etapas, não idades adjacentes. *(c46, c50)*
- **Verificação de missingness por faixa `[ramo]`:** `Não aplicável`/linha cai de 78,1 (15–17) para 58,1 (55–59) e estabiliza perto de 63 — correlação −0,83 entre faixa e média. `Sem resposta` tem só −0,05. É a prova quantitativa de que a ausência é routing; tabela em `docs/relatorio.md` §2.4.

[2:00] **Decisões de tratamento — cada uma com a sua prova.**
1. **`WGT` fora:** o peso do INE é calibrado por grupo etário quinquenal, logo codifica o alvo. *(c4, nota c5)*
2. **Sentinelas distintos, sem imputação:** "Não aplicável" = −1, "Sem resposta"/NR = −2, respostas especiais = −3. A ausência é informação de percurso. *(c16, c19)*
3. **Colunas mistas divididas** em valor + `_ESTADO`; limites de escala convertidos; HHMM→minutos; `PA1`→estado+meses; `IN24`→anos desde a entrevista. *(c31, c34, c37, c40)*
4. **Identificadores e constantes removidos:** `HHID`, `PROXY`, `COUNTRY`, `REFYEAR`, `REFMONTH`, `NUTS1`. *(c52)*
5. **Codificação (NB02):** 227 categóricas → 70 escalas; 44 ordinais/binárias numa coluna cada, 22 nominais → 171 one-hot; 33 numéricas → **409** features. *(NB02 c4, c6, c8)*
6. **Seleção:** 70 quase constantes + 6 duplicadas → **333**. O ganho medido foi 0,4625→0,4688. *(c11, c23)*
7. **Novas features:** `N_DIFICULDADES` (0,58), `N_DOENCAS` (0,53), `IMC` (0,18), `N_NAO_APLICAVEL` (−0,46). *(c14)*
8. **Idade mínima declarada:** `IN2/3/4/26/45/47` e `IN24+15` validadas contra o limite superior da faixa; `IN25` rejeitada (2,8% de violações). `IDADE_MINIMA`/`FAIXA_MINIMA`: 48,1% informativos, só 4 casos acima da faixa real. É a feature com maior ganho (0,4663→0,4742). *(c17, c20, c23)*

[4:30] **Transição.** "Com 339 features limpas, qual foi o modelo que melhor explorou esta ordem?"

**Mostrar [main]:** NB01 c7, c10/c13, c16/c19, c31/c37, c46/c50, c52; NB02 c8, c11, c14, c17/c20, c23. O detalhe de cada decisão e as figuras estão na ficha de apoio abaixo.

---

## Ficha de apoio — cada decisão de tratamento, o que significa e como provar

*Não é para ler em voz alta; é para ter à mão quando o professor perguntar "porquê?".*

### 1. `WGT` removida — fuga do alvo
**O que é:** peso amostral do INE, calculado por NUTS II, **grupo etário quinquenal**, sexo, escolaridade e tamanho do agregado. Ou seja, contém a idade usada para o calibrar.
**O que fizemos e porquê:** removida no carregamento, antes de qualquer análise, para o modelo não receber a resposta disfarçada de peso. Decisão dos docentes, confirmada depois pela republicação dos ficheiros sem a coluna — o NB01 do ramo passou a fazer o drop condicional.
**Prova [main]:** NB01 c4 (código e dimensões antes/depois) e nota metodológica em c5. Não há gráfico — é uma decisão de princípio, e o argumento é a calibração por faixa etária.

### 2. Sentinelas textuais mantidos como valores distintos
**O que significam:** "Não aplicável" (−1) = a pergunta **não foi feita** por routing (ex.: autonomia só a 55+); "Sem resposta"/NR (−2) = foi feita e não houve resposta; respostas especiais como "nunca tentou"/"não consegue avaliar" (−3) = categoria semântica própria.
**O que fizemos e porquê:** em vez de imputar ou transformar em `NaN`, preservámos as três situações com códigos negativos distintos e criámos colunas `_ESTADO` paralelas. A ausência é informação sobre o percurso no questionário — imputá-la apagaria o sinal (e foi por isso que rejeitámos imputação estratificada depois: −0,0029).
**Prova [main]:** NB01 c16 (tabela de valores), c19 ("Sem resposta"/NR em 213 colunas e "Não aplicável" em 109; só `IN16` tem `NaN` verdadeiro), c22 (cruzamento `AM1` × `IN16`). **Gráfico:** c49 mostra a amplitude de idade média por resposta categórica — é a prova visual de que a resposta diz muito sobre a faixa. **Prova nova `[ramo]`:** tabela de `Não aplicável` por faixa em `docs/relatorio.md` §2.4 (78,1 → 58,1, correlação −0,83) — é a prova *quantitativa* do gate dos 55 anos.

### 3. Colunas numéricas mistas desdobradas
**O que são:** colunas onde a resposta é um número mas há também um motivo ("valor", "não aplicável", "nunca"), e colunas com limites de escala ("7 ou mais", "60 ou mais").
**O que fizemos e porquê:** 30 colunas passaram a valor + `_ESTADO`; os limites viraram o número mínimo (7, 3, 25, 60...). Assumir "7 ou mais" como exatamente 7 é conservador e monotónico — a árvore ainda consegue separar.
**Prova [main]:** c25 (tipificação: 198 categóricas, 30 mistas), c31 (tabela dos 6 limites), c40 (268 colunas após conversão).

### 4. Durações, vacina e gravidez
**PE7/PE9** vinham em HHMM (horas e minutos) → convertidos em minutos para serem grandeza contínua e comparável. **PA1** parecia uma data mas tem cinco situações de resposta → dividida em `PA1_ESTADO` + `PA1_MESES` (meses desde a vacina). **IN24** é o ano da última gravidez → convertido em anos decorridos desde a entrevista, porque é isso que o modelo pode usar como sinal etário.
**Prova [main]:** c34 (PE7/PE9: min 10, máx 3000), c37 (5 e 6 caracteres em PA1), c46 (`IN24` tem Spearman 0,81 com a idade — o maior sinal numérico). **Gráfico:** c46, boxplots das 8 variáveis mais correlacionadas por faixa etária.

### 5. Identificadores e constantes fora
**PID** virou índice (nunca feature). **HHID** é único por linha, logo não identifica agregados; `PROXY`, `COUNTRY`, `REFYEAR`, `REFMONTH` são constantes ou metadados; `NUTS1` é redundante com `NUTS2_AG` — verificámos que o mapeamento é idêntico em treino e teste.
**Prova [main]:** c7 (zero duplicados, PID e HHID únicos), c52 (lista impressa das colunas removidas e formato final 10962×261).

### 6. Codificação para 409 features
**227 categóricas** agrupadas em **70 escalas de resposta**. As 44 escalas ordinais/binárias (ex.: "Nenhuma/Alguma/Muita/Não consegue") viram **uma coluna cada**, preservando a ordem; as 22 nominais sem ordem (ex.: região, profissão) viram **171 one-hot**; somam-se 33 numéricas → **409**.
**Porquê:** codificar ordinais como one-hot perderia a monotonicidade; one-hot em variáveis ordenadas explode a dimensionalidade sem ganho.
**Prova [main]:** NB02 c4 (227→70 escalas), c6 (44+22), c8 (205+171+33=409, zero NaN, zero texto). **Justificação escrita `[ramo]`:** `docs/relatorio.md` §2.2 contém a tabela exigida pela decisão D2 — ordem nativa do questionário, nunca aprendida com o alvo; direção da escala de saúde explicitada (0 = melhor); `MAINSTAT`/`MARSTALEGAL`/`HATLEVEL` **não** foram reordenados à mão porque one-hot/ordinal/raro empataram em CV (0,4657/0,4636/0,4629).

### 7. Seleção para 333
Regra: valor modal em ≥99% das linhas → quase constante; colunas idênticas → duplicadas. Saíram 70 quase constantes (sobretudo categorias raras do one-hot, `IN13` com 99,94% "Não aplicável") e 6 duplicadas (4 `NUTS2_AG` que repetem `REGION`, e os "Não aplicável" de `JOBISCO`/`LOCNACE`). Ganho medido: 0,4625→0,4688. Foi higiene com evidência, não adivinhação.
**Prova [main]:** c11 (tabela com as 70 e as 6), c23 (ablação com as quatro etapas).

### 8. Quatro features derivadas — o que contam
- **`N_DIFICULDADES`** (ρ=0,58): soma das 12 perguntas `HA1A–HA1G` e `PC1A–PC1E` com resposta ≥1 — número de atividades de autonomia com dificuldade. Só são perguntadas a partir dos 55 anos: é sinal etário legítimo, mas é routing.
- **`N_DOENCAS`** (ρ=0,53): conta `CD1A–CD1P` iguais a 1 — número de doenças crónicas declaradas.
- **`IMC`** (ρ=0,18): `BM2/(BM1/100)²`, −1 quando falta peso ou altura. Fraco e não monotónico — fica porque é barato e ajuda modelos lineares.
- **`N_NAO_APLICAVEL`** (ρ=−0,46): conta os −1 nas colunas ordinais. **Não é "todas as não aplicáveis"** — exclui numéricas e dummies nominais; mede a intensidade do percurso no questionário. É negativo porque quem é mais novo salta mais perguntas.
**Prova [main]:** c14 (tabela de correlações de Spearman). **Gráfico relacionado [ramo]:** `docs/fig_routing.png` — mapa pergunta × idade × sexo que explica por que razão estas contagens são informativas.

### 9. Idade mínima declarada — a feature com maior ganho
**O que é:** várias perguntas são idades declaradas (deixou de fumar, anos desde a gravidez+15). Um valor alto é um **limite inferior** para a idade atual. Validámos cada candidata verificando quantas vezes o valor ultrapassa o limite superior da faixa declarada: `IN2/3/4/26/45/47` e `IN24+15` com 0–3 casos; **`IN25` com 2,8% → rejeitada**. `IDADE_MINIMA` é o máximo entre as aceites (mínimo 15); `FAIXA_MINIMA` é a faixa correspondente. 48,1% têm informação; só 4 pessoas têm faixa mínima acima da faixa real — ficam para a análise de anomalias. Ganho na ablação: 0,4663→0,4742, o maior isolado, porque um modelo de árvores não consegue calcular ele próprio o máximo entre colunas.
**Prova [main]:** c17 (tabela de violações por variável), c20 (48,1% / 4 casos), c23 (ablação). **Gráfico [ramo]:** `docs/fig_sub6_anomalias.png` mostra casos em que a faixa mínima contradiz a faixa declarada.

### Onde estas decisões podem ser questionadas — respostas honestas

- **Seleção 409→333:** o ganho de +0,0063 está perto do ruído (±0,004). Apresentar como higiene, não como melhoria de modelo.
- **Aplicar transformações ao teste — dois casos distintos.** (a) As transformações de c40 são **funções determinísticas e locais a cada linha** — `(v//100)*60 + v%100`, `REFYEAR − IN24`, `(REFYEAR−ano)*12 + (REFMONTH−mes)`, valor+`_ESTADO`. Aplicá-las ao teste é obrigatório e **não é fuga**: não se estima nenhuma estatística do teste, e sem isso o teste ficaria noutra representação. (b) Já a *descoberta das regras* usou `pd.concat([treino, teste])` em c16/c25/c31/c37 (tipos de coluna, textos de limite, formatos da PA1) e no NB02 (escalas e one-hot). Isto é **transdutivo não supervisionado** — sem rótulos, impacto medido de uma coluna (`IN5_ADM`) — mas não é estritamente "só treino". Dizer as duas coisas, não só a primeira.
- **Validação das idades candidatas:** a contagem de violações usa o `y` completo de treino — regra informada pelo alvo, calculada uma vez fora das folds. É otimismo de seleção ligeiro, não fuga por linha. Declarar.
- **`N_NAO_APLICAVEL`:** conta só `-1` nas ordinais; não é o total de "Não aplicável", e muda em 10 702 linhas entre bases. A versão completa deu +0,0032 (abaixo da barra) — ficou a original por coerência com a sub07.
- **Piso em 4 linhas:** `FAIXA_MINIMA > AGE_RANGE` em 4 pessoas; a correção empurra essas previsões para cima. É uma suposição explícita, não um erro escondido.
- **Contagens e IMC:** a ablação original mostra que não ajudam o HGB (0,4688→0,4663). A justificação "ajudam modelos lineares" **não foi medida** — dizer "mantidas por serem baratas e interpretáveis", sem alegar ganho.
- **Imputação:** foi testada de forma fold-safe, mas só no XGB (−0,0029). A comparação com Logística/SVM/KNN continua desfavorável porque o `StandardScaler` trata `-1` como valor baixo — não dizer "imputação rejeitada" em geral, dizer "testada no XGB".
- **`IN16`:** 43 linhas com `AM1="Sem resposta"` e `IN16` vazia foram preenchidas como "Não aplicável". É uma suposição (0,4% das linhas).

---

## Orador 2 — Modelos, interpretação e (no fim) experiências (5:00–10:00)

[5:00] **Protocolo e progressão dos modelos.**
- `StratifiedKFold(5, shuffle, seed=42)`, mesmas folds; ecrã em holdout com barra +0,010; adoção com 5/5 folds acima de ±0,004.
- Árvore: melhor `max_depth=8`, 0,404. Sete famílias: o Gradient Boosting lidera (0,467); tuning para 20/1, 156 árvores, 0,475. *(NB03 c4, c7, c10, c13)*
- XGBoost 16 classes 0,480. O regressor sozinho é fraco (0,430), mas ajuda quando a confiança é baixa. *(c19, c22)*
- **Ordinal de Frank e Hall:** 15 perguntas "faixa > k?" em vez de 16 classes → 0,504, o maior ganho isolado (+0,024, 5/5). A ordem do alvo é informação que o modelo deve usar. *(c26)*
- Combinação ordinal+regressor: sub06, 0,5051. *(c29)*
- **Sub07:** XGB(5 sementes)+LGBM(4)+HGB(2) = 165 binários; argmax se `max(p) ≥ 0,40`, senão mediana; piso `FAIXA_MINIMA`. **0,5089 CV observada, 0,51 público**; 80,5% argmax, 4 correções. *(c33, c36; `registo_experiencias.md` → "Registo de submissões")*

[6:40] **Por que acreditamos no modelo — interpretação.**
- SHAP: `MAINSTAT` é a variável mais importante; as fronteiras aprendidas coincidem com marcos de vida (20, 35, 55, 65 anos). *(NB04 c7, c13)*
- Anomalias: 16 incoerências lógicas, 36 perfis improváveis pelo modelo, 51 pessoas no total (0,47%); as 43 com "Sem resposta" no bloco dos 55+ têm todas 55+. *(c19, c22, c25, c28)*
- Cerca de 36% da massa |SHAP| é routing: ótimo para prever, limitação para explicar biologia. *(c7)*

[7:50] **Experiências — no fim, e curtas.**
- O ramo `[ramo]` testou se o modelo aguentava validação honesta: NB16 mediu o canal de vazamento do relabel (32,4%, inflação +0,036…+0,061); a sub11 deu 0,48 público contra 0,546 CV. A linha de relabel está retratada; teto honesto 0,504–0,509.
- D1: a mesma receita na base 311 dá 0,5063 (−0,0024, ruído). D2–D5, genético, PSO, annealing, evolução diferencial, imputação: nenhum passou a barra.
- Melhor sinal: TabPFN em 5-fold com peso 0,5 pré-declarado — 0,5143 na 339 (+0,0056, 5/5 folds), abaixo da barra de +0,010: tendência, não adotado. **Não baixámos a barra depois de ver o resultado.**

[9:20] **Fecho.** O modelo entregue continua a ser a sub07. Um resultado negativo com protocolo limpo também é resultado: o teto é dos dados, não da falta de tentativas.

**Mostrar [main]:** NB03 c4, c7, c10, c19, c26, c29, c33, c36; NB04 c7, c13, c19/c28; CSV sub07.

**Se perguntarem:** *por que não accuracy?* desequilíbrio 6,17×. *Por que ordinal?* 72% dos erros são de uma faixa. *Por que não usar o 0,5143?* abaixo da barra pré-declarada.

---

## Perguntas prováveis (após a apresentação)

1. **Porque Macro-F1?** A maior classe tem 1 062 casos e a menor 172; accuracy ignoraria as raras.
2. **O que é o routing?** O percurso do questionário: quem responde o quê. Explica "Não aplicável" e os gates dos 55 anos; é sinal legítimo no Kaggle e limitação em produção.
3. **Porque sentinelas em vez de imputar?** A ausência é informação de routing; imputação estratificada fold-safe foi testada no ramo e deu −0,0029.
4. **Porque remover `WGT`?** É calibrado por faixa etária quinquenal — leakage do alvo.
5. **Porque 339 e 311?** A 339 é a da entrega; a 311 retira 28 colunas `PE/PN/SS/MH` e recalcula o `N_NAO_APLICAVEL` em 10 702 linhas. Cada número declara a sua.
6. **O 0,5089 é sem enviesamento?** Não: hiperparâmetros, variante e limiar foram escolhidos nas mesmas folds. O público 0,51 confirma a ordem de grandeza.
7. **Há um modelo melhor?** O TabPFN deu +0,0056 em 5/5 folds, mas abaixo da barra de +0,010 que definimos antes. Fica como tendência para re-testar.
8. **E o 0,62 externo?** Score público sem código, ~10σ acima do teto e inverificável. O repo tem o precedente `0b83faa "0.59"` seguido de 0,40.
9. **Quão reproduzível?** `conda run -n daa`, ordem do `runbook.md`, NB03 verifica 339 features; re-execução deu 3 507/3 655 previsões iguais à sub07 entregue.
10. **O que fariam a seguir?** Re-testar o TabPFN com barra pré-registada; só adotar se passar +0,010 com 5/5 folds.

---

**Slide final [main]:** NB03 §7.4–7.8 (receita ordinal e 0,5089), `registo_experiencias.md` → "Registo de submissões" (0,51), `submissions/sub07_ordinal_3modelos_mediana.csv`, NB04 §4 (anomalias).

---

## Perguntas para os professores (se houver espaço para feedback)

Por ordem de prioridade — as duas primeiras resolvem decisões que tomámos sem eles.

1. **Base final.** "Temos a base de 339 features, que deu a sub07 entregue (0,5089 CV, 0,51 público), e a de 311 features, mais limpa, onde a mesma receita dá 0,5063 — diferença dentro do ruído. Para o relatório, mantenhamos a 339 ou devemos treinar e reportar a 311?"
2. **Como citar o resultado.** "O 0,5089 é um máximo observado: hiperparâmetros, variante e limiar foram escolhidos nas mesmas folds. Deve constar como 'CV observada' com a ressalva, ou preferem que tentemos uma estimativa aninhada antes da entrega?"
3. **Routing.** "Cerca de 36% da massa de SHAP vem de perguntas de routing do questionário. Aceitam manter essas features e declarar a limitação no relatório, ou preferem uma análise sem elas, mesmo perdendo desempenho?"
4. **`WGT` (confirmação curta).** "O peso amostral foi excluído por ser calibrado por faixa etária e os dados foram depois republicados sem ele — confirmam que não deve entrar em nenhuma análise?"

**Não perguntar:** pelo número 0,62 de terceiros (não há código para auditar); matéria de nota. Se quiserem saber o que valorizam, perguntar antes: "Para o checkpoint, querem que aprofundemos a justificação do tratamento de dados ou a comparação de modelos?"
