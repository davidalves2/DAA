#set page(
  paper: "a4",
  margin: (
    top: 2cm,
    bottom: 2cm,
    left: 2.5cm,
    right: 2.5cm,
  ),
)

#set text(
  font: "Calibri",
  size: 11pt,
)

#show figure.caption: set text(size: 8.5pt)
#show table: set text(size: 9pt)
#set table(inset: 2pt)

// CAPA

#align(center)[

  // Logótipo da Universidade do Minho
  #image("Imagens/EEUM_logo.png", width: 5cm)

  #v(1.6cm)

  // Título do projeto
  #text(
    size: 16pt,
    weight: "bold",
    style: "italic",
  )[
    Projeto Dados e Aprendizagem Automática
  ]

  #v(0.7cm)

  // Cursos
  #text(style: "italic")[
    Mestrado em Inteligência Artificial \
    Mestrado em Engenharia Informática
  ]

  #v(1.2cm)

  // Unidade curricular
  #text(style: "italic")[
    Dados e Aprendizagem Automática \
    Universidade do Minho \
    2026/2027
  ]

  #v(2.5cm)

  // Grupo
  #text(
    size: 12pt,
    weight: "bold",
  )[
    Grupo 013
  ]

  #v(0.8cm)

  // Elementos do grupo
  #text(size: 11pt)[
    PG63937 - David José Barbosa Alves \
    PG63942 - Diogo Alves Ferreira \
    A106898 - Mariana Vivas Rodrigues \
    PG64180 - Rui Alexandre Oliveira Faria
  ]

]

#set par(
  first-line-indent: (
    amount: 0.5cm,
    all: true,
  ),
)

// ÍNDICE

#pagebreak()

#set heading(numbering: "1.1")

#outline(
  title: [Índice],
  depth: 2,
)

// CONFIGURAÇÕES DO RELATÓRIO

#pagebreak()

#set page(numbering: "1")

#set text(
  font: "Calibri",
  size: 11pt,
  lang: "pt",
)

#set par(
  justify: true,
  leading: 0.58em,
  spacing: 0.6em,
)

= Introdução

== Contextualização

No âmbito da unidade curricular de Dados e Aprendizagem
Automática (Universidade do Minho, 2026), foi desenvolvido um projeto baseado nos dados
do Inquérito Nacional de Saúde de 2019, realizado em
Portugal. Este inquérito reúne informação sobre o estado de saúde, a presença de doenças crónicas, a autonomia, os hábitos de vida e as características socioeconómicas dos indivíduos.

O problema consiste na previsão da faixa etária de um indivíduo, entre 16 faixas possíveis, a partir das suas respostas ao inquérito. As previsões para o conjunto de teste foram avaliadas numa competição no Kaggle.
Além disso, pretende-se explorar
a relação entre a idade declarada e o perfil de cada indivíduo, identificando situações em que os dois apresentam discrepâncias significativas.

== Objetivos

O principal objetivo deste trabalho consiste no desenvolvimento e otimização de modelos de aprendizagem automática capazes de prever a faixa etária dos
indivíduos, utilizando o Macro F1-Score como métrica
principal de avaliação.

Assim, definimos os seguintes objetivos:

- Explorar e compreender as características do conjunto
  de dados disponibilizado.
- Aplicar técnicas de pré-processamento, seleção e
  engenharia de atributos.
- Desenvolver, comparar e otimizar diferentes modelos
  de aprendizagem automática.
- Identificar os atributos mais relevantes para a
  previsão da faixa etária.
- Caracterizar as diferentes faixas etárias ao nível
  da saúde, dos comportamentos e das condições
  socioeconómicas.
- Identificar e analisar perfis anómalos relativamente
  à faixa etária declarada.
- Avaliar criticamente os resultados obtidos e garantir
  a reprodutibilidade da metodologia aplicada.

A metodologia aplicada foi organizada em etapas sucessivas de compreensão e preparação dos dados, engenharia de atributos, desenvolvimento e validação dos modelos, interpretação dos resultados e identificação de perfis anómalos. O processo foi iterativo, permitindo rever decisões de preparação e modelação com base nos resultados experimentais.

= Análise Exploratória dos Dados

== Caracterização do conjunto de dados

O conjunto de dados disponibilizado é constituído por 14 617 indivíduos, distribuídos por um conjunto de treino com 10 962 registos e um conjunto de teste com 3 655 registos. Na versão inicial, o conjunto de treino contém 237 colunas, incluindo a variável alvo `AGE_RANGE`. O conjunto de teste contém as mesmas colunas, à exceção da variável alvo, cuja classificação se pretende prever.

O INS 2019 (INE, 2020) abrangeu 22 191 alojamentos e obteve 14 617 respostas
válidas (taxa global de 65,9%), recolhidas entre setembro de 2019 e janeiro
de 2020, na população residente com 15 ou mais anos.

As variáveis abrangem diferentes dimensões do perfil dos indivíduos, nomeadamente características sociodemográficas, situação profissional, composição do agregado familiar, estado de saúde, doenças crónicas, autonomia e hábitos de vida.

A variável WGT foi excluída por indicação dos docentes, uma vez que os ponderadores do inquérito foram ajustados considerando, entre outros fatores, a faixa etária dos indivíduos. A sua utilização poderia, assim, introduzir fuga de informação.
Das 236 variáveis restantes, excluindo o alvo, identificaram-se 198 categóricas, 30 numéricas mistas (valores numéricos combinados com códigos especiais), quatro numéricas, dois identificadores e duas constantes. Esta heterogeneidade justificou a adoção de tratamentos distintos no pré-processamento.

A análise de integridade não revelou registos duplicados ao ignorar os identificadores, nem identificadores de pessoa (`PID`) ou de agregado familiar (`HHID`) repetidos ou partilhados entre treino e teste. Os identificadores foram excluídos dos atributos preditivos, mantendo-se o `PID` apenas para referência aos indivíduos.

Um classificador adversarial treinado para distinguir o treino do teste obteve uma AUC de 0,502, próxima do acaso, pelo que não foram encontradas diferenças relevantes entre os dois conjuntos. A deriva máxima das variáveis foi de 0,052 desvios-padrão. Identificaram-se 7 linhas com combinações impossíveis (ex.: estudante com 75–79 anos); a sua remoção baixou o Macro F1 em 0,0017, pelo que ficaram no treino. As 3 linhas em que `FAIXA_MINIMA` excede a faixa declarada são tratadas como anomalias no Notebook 4.

== Distribuição da variável alvo

A variável `AGE_RANGE` é ordinal e assume 16 classes, codificadas de 0 a 15, correspondentes a intervalos etários desde os 15–17 anos até aos 85 ou mais anos.

#figure(
image("Imagens/distribuicao_alvo.png", width: 75%),
  caption: [Distribuição das faixas etárias no conjunto de treino.],
) <fig-distribuicao-alvo>

Conforme se pode observar, a classe mais representada é a dos 60–64 anos, com 1 062 indivíduos (9,69%), enquanto a dos 18–19 anos apresenta apenas 172 indivíduos (1,57%). O rácio entre a maior e a menor classe é de 6,17. As diferenças na amplitude dos intervalos etários contribuem para este desequilíbrio, embora não o expliquem na totalidade.

A utilização do Macro F1-Score é particularmente relevante neste contexto, uma vez que atribui o mesmo peso a todas as classes, independentemente da sua frequência. Como referência, um classificador que prevê sempre a classe maioritária obteve 0,0110, enquanto um classificador aleatório baseado nas proporções observadas obteve 0,0603. Estes resultados motivaram a utilização de estratégias que consideram o desequilíbrio durante o treino e a validação.

== Valores em falta e códigos especiais

A análise revelou que a ausência de informação não se encontra representada exclusivamente por células vazias. Foram identificadas 213 colunas com os códigos `Sem resposta` ou `NR` e 109 com o código `Não aplicável`, no conjunto de treino. A primeira situação corresponde à ausência de uma resposta, enquanto a segunda representa a não aplicabilidade da pergunta ao indivíduo.

A proporção máxima de não respostas foi de 6,61%, na variável `IN19`. Em contraste, algumas perguntas de seguimento apresentam proporções muito elevadas de não aplicabilidade, atingindo 99,94% em `IN13`. Assim, eliminar indiscriminadamente estas respostas poderia provocar uma perda de informação acerca do perfil dos indivíduos e da própria estrutura do questionário.

Os códigos de ausência distinguem três mecanismos: routing (`Não aplicável`,
pergunta não administrada), recusa (`Sem resposta`/`NR`) e códigos especiais.
O número médio de `Não aplicável` por pessoa cai de 78,1 aos 15–17 anos para
58,1 aos 55–59, quando o bloco de autonomia (`PC1*`, `HA1*`, `IN15`, 55,5% da
amostra) passa a ser administrado, e estabiliza perto de 63 nas faixas
seguintes (correlação entre a média da faixa e o código: −0,83; a recusa
correlaciona −0,05). O segundo corte é aos 65 anos: `HH_ACT + HH_INACT == 0`
ocorre em 3 204 pessoas, das quais 3 202 têm 65 ou mais anos. A variável `IN24`
(gravidez recente) tem valor em 13,5% da amostra.

A variável `IN16`, relativa ao motivo da última ida ao dentista, foi a única com células vazias no conjunto de treino (5 602 registos, ou 51,1%). O cruzamento com `AM1` demonstrou que `IN16` estava preenchida precisamente nos casos em que era declarada uma consulta nos últimos 12 meses. Nos restantes casos, incluindo a ausência de resposta em `AM1`, encontrava-se vazia. Este padrão sustentou a recodificação desses valores como `Não aplicável`, em vez da imputação de um motivo de consulta. O significado da IN16 foi deduzido das suas categorias de resposta e da relação com a AM1.

== Relação entre as variáveis e a faixa etária

Para quantificar a associação entre os atributos numéricos e a faixa etária, utilizou-se a correlação de Spearman, adequada à natureza ordinal do alvo e à assimetria de várias distribuições. As correlações foram calculadas considerando apenas os registos com valores numéricos disponíveis para cada atributo.

#figure(
  table(
    columns: (1.7fr, 1fr, 1.1fr),
    align: (left, center, center),
    table.header([*Variável*], [*Spearman*], [*N.º de valores*]),
    [`IN24`], [0,81], [1 476],
    [`HH_ACT`], [−0,66], [10 962],
    [`IN4`], [0,57], [746],
    [`HHNBPERS_COD`], [−0,47], [10 962],
    [`HHNBPERS_0_13_COD`], [−0,41], [10 962],
    [`BM1`], [−0,30], [10 747],
  ),
  caption: [Correlações de Spearman de atributos numéricos selecionados com `AGE_RANGE`.],
) <tab-spearman>

A variável `IN24`, originalmente correspondente
ao ano da última gravidez, foi convertida no
número de anos decorridos até à entrevista. Contudo, correlações calculadas sobre poucos registos, como em `IN4`, devem ser interpretadas atendendo à população abrangida. A ausência de correlação monotónica, como no peso (`BM2`, aproximadamente 0,00), também não implica ausência de valor preditivo.

Para os atributos categóricos, calculou-se a diferença entre os valores médios da classe etária associados à resposta mais jovem e à mais velha, considerando apenas categorias com pelo menos 30 registos. A situação profissional (MAINSTAT) apresentou a maior amplitude (11,2 classes: a classe média é 1,2 nos estudantes e 12,4 nos reformados), seguida de diversas perguntas de autonomia. Destacaram-se também o estado civil (7,4), a escolaridade (6,7) e a saúde autoavaliada (6,6).

#figure(
image("Imagens/relacao_categoricas.png", width: 80%),
  caption: [Distribuição das respostas das quatro variáveis
    categóricas com maior amplitude etária.],
) <fig-relacao-categoricas>

Na imagem, observa-se a passagem de um perfil predominantemente estudantil nas classes mais jovens para um perfil profissionalmente ativo nas idades intermédias e, posteriormente, para a reforma. Identificou-se ainda que, no treino, a pergunta de autonomia `HA1A` assume o valor `Não aplicável` para todos os indivíduos com menos de 55 anos e outros valores para os restantes. Assim, parte da associação observada resulta das regras de aplicação do questionário, e não apenas do estado de saúde dos indivíduos.

Os resultados desta análise orientaram o pré-processamento e a engenharia de atributos, com especial atenção à composição do agregado, à autonomia, à saúde e à preservação dos códigos de resposta informativos.

= Pré-processamento e Engenharia de Atributos

== Limpeza e transformação dos dados

A preparação dos dados foi realizada de forma consistente nos conjuntos de treino e de teste. Inicialmente, os ficheiros foram lidos como texto, removendo-se os espaços em branco nos nomes das colunas e nas respostas, de modo a assegurar que a interpretação dos tipos de dados não dependia do ficheiro de origem.

As 30 variáveis numéricas mistas foram desdobradas em duas componentes: o valor numérico e uma variável de estado (`_ESTADO`), que preserva o motivo da ausência de informação. Foram ainda efetuadas conversões específicas, nomeadamente:

- Conversão de categorias com intervalos abertos superiormente, como `>=7` e `53 ou mais`, para o respetivo limite inferior numérico;
- Conversão das durações de `PE7` e `PE9`, inicialmente no formato HHMM, para minutos;
- Transformação do ano registado em `IN24` em anos decorridos até à entrevista e desdobramento de `PA1` em estado e meses decorridos desde a vacinação, quando a data está disponível;
- Recodificação dos valores vazios de `IN16` como `Não aplicável`, conforme a análise exploratória.

Foram também excluídos o identificador do agregado (`HHID`), as constantes `PROXY` e `COUNTRY`, o ano e mês da entrevista (já utilizados nas conversões) e `NUTS1`, por ser determinada por `NUTS2_AG` nos dados analisados. O identificador `PID` foi mantido como índice, mas não como atributo do modelo. Após esta etapa, o conjunto continha 260 atributos: 33 numéricos e 227 categóricos.

== Codificação das variáveis categóricas

A codificação foi definida de acordo com a natureza das variáveis. Identificaram-se 70 conjuntos distintos de respostas e definiram-se 44 escalas de codificação ordinal ou binária. Desta forma, 205 variáveis foram representadas por um único atributo cada. Por exemplo, a escala de dificuldade foi codificada de 0 (nenhuma dificuldade) a 3 (não consegue de todo), preservando a ordem das categorias.

As 22 variáveis nominais, incluindo a região, a situação profissional e o estado civil, foram submetidas a _one-hot encoding_, originando 171 atributos binários, sem introduzir uma ordem artificial entre as respostas.

Nas escalas ordinais e binárias, os códigos especiais foram representados por valores negativos, distinguindo `Não aplicável` (−1), `Sem resposta` ou `NR` (−2) e determinadas respostas fora da escala (−3). Os valores numéricos em falta foram preenchidos com −1, sendo o respetivo estado preservado numa coluna adicional quando aplicável.

O inventário das categorias e a codificação utilizaram os atributos de treino e de teste em conjunto, sem recorrer ao alvo do teste. Esta opção assegurou um esquema comum de 409 atributos numéricos, sem valores em falta, adequado ao cenário da competição. Trata-se, contudo, de uma preparação que conhece antecipadamente a estrutura dos dados de teste.

== Seleção de atributos
Para reduzir a dimensionalidade, foram removidos 70 atributos quase constantes, definidos como aqueles cujo valor mais frequente ocorre em pelo menos 99% dos registos, e seis atributos duplicados, identificados pela igualdade integral dos seus valores. O conjunto passou de 409 para 333 atributos. Esta seleção foi feita com o treino e o teste em conjunto, sem usar a variável alvo. Repetida apenas com o treino, a diferença é de um único atributo (334 em vez de 333), pelo que o impacto esperado é reduzido.

A seleção eliminou sobretudo categorias raras e informação redundante, como indicadores geográficos equivalentes. O impacto desta redução foi posteriormente avaliado através da comparação do desempenho do mesmo modelo em diferentes versões dos dados.

Para aprofundar a seleção de atributos, avaliou-se a
utilização da correlação de Spearman, tanto entre cada atributo e a variável alvo como entre pares de atributos.

Foram testados diferentes limiares de correlação absoluta com o alvo, bem como um limiar de 0,90 para identificar atributos potencialmente redundantes. Neste último caso, privilegiou-se o atributo com maior correlação com o alvo.

A seleção foi realizada exclusivamente nos dados de treino de cada parte da validação cruzada, mantendo o mesmo modelo e os mesmos hiperparâmetros.

#figure(
  table(
    columns: (2fr, 1fr, 1fr),
    align: (left, center, center),
    table.header(
      [*Critério de remoção*],
      [*Atributos restantes*],
      [*Macro F1*],
    ),
    [Nenhuma remoção], [339], [*0,4688*],
    [Correlação com o alvo < 0,01], [320–322], [0,4662],
    [Correlação com o alvo < 0,05], [270–279], [0,4610],
    [Correlação com o alvo < 0,10], [210–213], [0,4394],
    [Correlação com o alvo < 0,15], [152–153], [0,4402],
    [Correlação entre atributos ≥ 0,90], [278–279], [0,4614],
    [Combinação dos critérios 0,05 e 0,90], [221–227], [0,4527],
  ),
  caption: [Impacto da seleção de atributos por correlação
    absoluta de Spearman no Gradient Boosting.],
)

Nenhum dos critérios de seleção produziu uma melhoria
relativamente à configuração de referência. Os resultados demonstram que uma associação reduzida com o alvo não implica ausência de capacidade de previsão, uma vez que os modelos baseados em árvores conseguem explorar relações não monotónicas e interações entre atributos.

Verificou-se ainda que algumas correlações elevadas entre atributos resultam da aplicação das mesmas regras do questionário, nomeadamente nos blocos de autonomia. A sua remoção pode eliminar informação relevante entre os indivíduos que efetivamente responderam às perguntas.

Assim, decidimos manter os 339 atributos.

== Criação de novos atributos
Com base no conhecimento obtido na análise exploratória, foram construídos quatro atributos agregados que sintetizam diferentes dimensões do perfil dos indivíduos.

#figure(
  table(
    columns: (1.45fr, 2.6fr, 0.75fr),
    align: (left, left, center),
    table.header([*Atributo*], [*Descrição*], [*Spearman*]),
    [`N_DIFICULDADES`], [Contagem de atividades realizadas com dificuldade nos blocos de autonomia.], [0,58],
    [`N_DOENCAS`], [Contagem de respostas afirmativas relativas a doenças crónicas.], [0,53],
    [`IMC`], [Rácio entre o peso (kg) e o quadrado da altura (m).], [0,18],
    [`N_NAO_APLICAVEL`], [Contagem de respostas não aplicáveis nas variáveis ordinais mantidas.], [−0,46],
  ),
  caption: [Atributos agregados e correlação de Spearman com a faixa etária.],
) <tab-atributos-agregados>

Foi construída uma estimativa da idade mínima a partir
das durações de residência (`IN2`, `IN3` e `IN4`),
das idades de início e abandono do consumo de tabaco
(`IN47` e `IN45`) e do número de anos decorridos desde
a última gravidez (`IN24`), acrescido de 15 anos como
referência heurística.

A compatibilidade das variáveis candidatas foi avaliada
por comparação com o limite superior da faixa etária
declarada. As variáveis `IN25` e `IN26` foram excluídas
desta construção por representarem durações em semanas,
e não idades ou durações em anos. A verificação contra o limite superior da faixa não encontrou violações em `IN2`, `IN3`, `IN4`, `IN45` e `IN47`, registou 3 casos em 1 476 (0,2%) para `IN24 + 15`, 28 em 1 000 (2,8%) para `IN25` e 1 em 1 334 para `IN26`, que representa semanas de gravidez na primeira consulta e não uma idade (continua como atributo normal). Numa primeira versão, a IN26 foi usada como idade, por ter passado na verificação estatística. Ao confirmar o seu significado, foi retirada e os modelos foram treinados de novo.

O atributo `IDADE_MINIMA` corresponde ao máximo entre
os valores disponíveis das candidatas, com um mínimo
de 15 anos. O atributo `FAIXA_MINIMA` representa a faixa
etária correspondente. Para 5 270 indivíduos (48,1% do
treino), a idade mínima estimada foi superior a 15 anos.
Identificaram-se três casos em que a faixa mínima
excedia a faixa declarada.

A adição de 15 anos ao tempo decorrido desde a última
gravidez constitui uma hipótese heurística, não um limite biológico universal. Importa ainda salientar
que a seleção inicial das variáveis candidatas recorreu à variável alvo do conjunto de treino.

== Avaliação do impacto das transformações

O contributo de cada etapa foi avaliado com um modelo HistGradientBoosting, utilizando a mesma configuração de hiperparâmetros e validação cruzada estratificada de cinco partes. Os resultados da execução final do Notebook 2 são apresentados na @tab-ablacao-features.

#figure(
  table(
    columns: (2.1fr, 0.8fr, 1fr, 1fr),
    align: (left, center, center, center),
    table.header([*Etapa*], [*Atributos*], [*Macro F1*], [*Desvio padrão*]),
    [Codificação], [409], [0,4625], [0,0051],
    [Seleção], [333], [0,4688], [0,0035],
    [Contagens e IMC], [337], [0,4663], [0,0085],
    [Idade e faixa mínimas], [339], [0,4688], [0,0074],
  ),
  caption: [Impacto cumulativo das etapas de engenharia de atributos.],
) <tab-ablacao-features>

A seleção de atributos foi acompanhada de um aumento de 0,0063 no Macro F1, da ordem da variação entre as partes. A inclusão das contagens e do IMC não produziu ganho, embora estes atributos sejam úteis para a caracterização dos perfis.
A inclusão da idade mínima aumentou ligeiramente o macro F1 (+0,0025). A principal utilidade da idade mínima está na identificação de incoerências e na correção das previsões. 

Para aprofundar esta análise, foram efetuadas experiências adicionais de engenharia de atributos. Uma versão alternativa com 311 atributos foi construída pela remoção de 28 colunas de atividade física, alimentação, apoio social e saúde mental, recalculando também `N_NAO_APLICAVEL`. Apesar de resultados promissores em modelos multiclasse, o desempenho observado do ensemble ordinal foi de 0,5063, face a 0,5087 com 339 atributos (valores anteriores à correção da IN26), não sustentando a adoção desta redução no modelo final.

Testou-se também a codificação _one-hot_ de todas as variáveis categóricas, que originou 1 133 atributos, sem uma melhoria consistente no teste exploratório. A redução de dimensionalidade por PCA piorou o Macro F1 em cerca de 0,1, e a criação de grandes conjuntos de atributos derivados também não trouxe vantagens. Estas experiências reforçaram a opção pela codificação mista e pela manutenção dos 339 atributos, evitando aumentar a complexidade sem evidência suficiente de melhoria.

O conjunto final utilizado na modelação contém, assim, 339 atributos numéricos, sem valores em falta, mantendo o treino e o teste em ficheiros separados e a ordem original dos indivíduos.

= Modelação

== Metodologia de validação

O desempenho dos modelos foi avaliado através de validação cruzada estratificada de cinco partes (`StratifiedKFold`, com baralhamento e semente 42), preservando aproximadamente a distribuição das 16 classes. Em cada iteração, quatro partes foram utilizadas no treino e a restante na validação. A concatenação das previsões das cinco partes originou previsões fora da amostra (_out-of-fold_, OOF) para todos os indivíduos do treino.

A métrica principal foi o Macro F1-Score, correspondente à média aritmética dos valores de F1 de cada classe, sem ponderação pela sua frequência. Complementarmente, analisaram-se o acerto exato, a proporção de previsões a uma faixa ou menos da correta e a variabilidade entre as cinco partes. Nos modelos em que foi utilizada a normalização, o `StandardScaler` foi integrado num _pipeline_, sendo ajustado aos dados de treino de cada parte.

Para avaliar novas abordagens, foram ainda realizadas experiências exploratórias numa divisão 80/20 do treino, seguindo-se a validação cruzada dos candidatos mais promissores. Verificou-se que melhorias observadas numa única divisão nem sempre se mantinham nas cinco partes, pelo que a seleção não se baseou exclusivamente nessa avaliação inicial.

Toda a transformação supervisionada (seleção de atributos, codificação alvo,
limiar de decisão) é ajustada apenas nas quatro partes de treino de cada parte;
o limiar de decisão é escolhido por validação interna. Os classificadores de
boosting/ordinal usam `compute_sample_weight('balanced', y)`; os restantes usam
`class_weight='balanced'` quando aplicável. O ruído de uma única medição
(variação de ordem/semente no holdout) é ±0,007, pelo que diferenças abaixo de
~0,01 são tratadas como ruído e não como ganho.

Os resultados de validação apresentados correspondem ao desempenho observado durante o desenvolvimento, e não a uma estimativa completamente independente da seleção de hiperparâmetros e variantes. Para uma avaliação adicional sem este efeito de seleção, seria necessário reservar um conjunto independente ou recorrer a uma validação cruzada integralmente aninhada.

== Modelos de referência

Foram consideradas duas referências triviais: a previsão da classe maioritária (Macro F1 de 0,0110) e a classificação aleatória segundo as proporções das classes (0,0603). A árvore de decisão constituiu o primeiro modelo de aprendizagem automática, permitindo avaliar o efeito da profundidade e o compromisso entre a capacidade de aprendizagem e o sobreajustamento. A profundidade 8 foi selecionada para a comparação posterior.

== Comparação dos modelos de classificação

Compararam-se sete famílias de classificadores na base de 339 atributos. A Regressão Logística utilizou `C=0.01`, o KNN utilizou 15 vizinhos, a Random Forest utilizou 300 árvores e o SVM utilizou um kernel RBF. Foram usados pesos de classe equilibrados nos modelos selecionados que os suportam, para reduzir a influência do desequilíbrio das faixas etárias.

#figure(
  table(
    columns: (2fr, 1fr, 1fr, 1fr),
    align: (left, center, center, center),
    table.header([*Modelo*], [*Macro F1*], [*Com correção*], [*Correções*]),
    [Gradient Boosting], [0,4642], [0,4645], [8],
    [Random Forest], [0,4490], [0,4511], [35],
    [Regressão Logística], [0,4271], [0,4363], [139],
    [SVM], [0,4200], [0,4273], [112],
    [Árvore de Decisão], [0,4074], [0,4116], [70],
    [KNN], [0,2939], [0,3062], [240],
    [Naive Bayes], [0,2727], [0,2810], [163],
  ),
  caption: [Macro F1 agregado das previsões OOF, antes e depois da correção pela faixa mínima.],
) <tab-comparacao-modelos>

O Gradient Boosting apresentou o melhor desempenho inicial, seguido da Random Forest. Os resultados sugerem que as interações entre os atributos e as relações não lineares com a faixa etária favorecem os modelos baseados em conjuntos de árvores. A correção pela `FAIXA_MINIMA` melhorou sobretudo os modelos com mais previsões abaixo do limite estimado, como o KNN e a Regressão Logística.

== Otimização de hiperparâmetros

A otimização do HistGradientBoostingClassifier foi realizada através de `RandomizedSearchCV`, avaliando 12 combinações dos seguintes hiperparâmetros:

#figure(
  table(
    columns: (1.7fr, 1.8fr, 0.9fr),
    align: (left, center, center),
    table.header([*Hiperparâmetro*], [*Valores considerados*], [*Selecionado*]),
    [`learning_rate`], [0,03; 0,05; 0,10; 0,20], [0,05],
    [`max_leaf_nodes`], [15; 31; 63], [15],
    [`min_samples_leaf`], [10; 20; 50], [10],
    [`l2_regularization`], [0; 0,1; 1; 10], [10],
  ),
  caption: [Pesquisa de hiperparâmetros do HistGradientBoosting na execução de referência.],
) <tab-tuning-hgb>

O treino utilizou um máximo de 500 iterações, paragem antecipada após 20 iterações sem melhoria
e uma fração interna de validação de 10%.

A melhor configuração obteve um Macro F1 de 0,4701, com um desvio padrão de 0,0065. O ajuste aos dados de treino completos selecionou
209 iterações. Após a correção pela faixa mínima, o Macro F1 agregado das previsões fora da amostra
foi de 0,4710.

Para além da otimização do HistGradientBoosting,
foram realizadas experiências de seleção de
hiperparâmetros noutros modelos, procurando encontrar
um compromisso entre desempenho, complexidade e
capacidade de generalização.

#figure(
  table(
    columns: (1.3fr, 2.5fr, 2fr),
    align: (left, left, left),

    table.header(
      [*Modelo*],
      [*Parâmetros investigados*],
      [*Decisão*],
    ),

    [Árvore de decisão],
    [Profundidade: 4, 6, 8, 10, 12, 15 e ilimitada;
    critérios Gini e entropia; mínimo de registos
    por folha: 1, 5, 10 e 20.],
    [Profundidade máxima de 8, evitando árvores
    excessivamente complexas.],

    [Regressão Logística],
    [Parâmetro de regularização C:
    0,01; 0,1; 1.],
    [C = 0,01, privilegiando maior regularização
    sem perda de desempenho relativamente a 0,1.],

    [XGBoost],
    [Profundidade, número de árvores, taxa de
    aprendizagem, subamostragem de registos e
    de atributos, e peso mínimo por nó.],
    [As melhorias das configurações alternativas
    foram consideradas insuficientes para justificar
    maior complexidade.],

    [Classificação ordinal],
    [Número de árvores, profundidade, sementes
    aleatórias e limiares de confiança.],
    [Árvores pouco profundas, 300 iterações
    e agregação de diferentes sementes.],
  ),
  caption: [Síntese das experiências de seleção
  de hiperparâmetros dos restantes modelos.],
) <tab-hiperparametros-adicionais>

A pesquisa de hiperparâmetros do XGBoost (Chen e Guestrin, 2016) incluiu
84 variantes. Apesar de algumas configurações
apresentarem pequenas melhorias, estas não foram
consideradas suficientemente consistentes para
justificar a sua adoção.

Na formulação ordinal, verificou-se que configurações
com 300 a 450 árvores apresentavam resultados
competitivos. A utilização de diferentes sementes
permitiu reduzir a dependência de uma única execução
dos modelos.

Nos restantes classificadores, foram utilizadas
configurações de referência para efeitos de comparação,
sem uma pesquisa exaustiva de hiperparâmetros.

== Classificação ordinal

A classificação multiclasse convencional não explora diretamente a ordem existente entre as faixas etárias. Foi, por isso, adotada a formulação ordinal proposta por Frank e Hall (2001), na qual um problema com 16 classes é decomposto em 15 problemas de classificação binária. Para cada fronteira $k$, o classificador estima a probabilidade de a classe real ser superior a $k$.

Representando estas estimativas por $q_k = P(Y > k)$, obtêm-se as probabilidades das classes pela diferença entre fronteiras consecutivas:

$ P(Y = k) = q_(k-1) - q_k, quad k = 0, ..., 15, $

com $q_(-1) = 1$ e $q_15 = 0$. Como os classificadores são ajustados independentemente, a sequência de probabilidades acumuladas é tornada não crescente através do mínimo acumulado. As probabilidades resultantes são limitadas inferiormente por um valor positivo muito pequeno e normalizadas.

O XGBoost ordinal, agregado sobre cinco sementes, obteve 0,4995 de Macro F1, face a 0,4800 do XGBoost multiclasse. A proporção de previsões a uma faixa ou menos da real aumentou de 85,4% para 87,9%. Este foi o maior ganho observado na evolução dos modelos principais, embora a comparação também inclua diferenças de parametrização e agregação por sementes.

== Combinação de modelos e modelo final

Numa primeira abordagem, combinaram-se probabilidades de classificação com a previsão de um HistGradientBoostingRegressor. Quando a confiança máxima do XGBoost ordinal era inferior a 0,35, utilizava-se a faixa obtida a partir da previsão do regressor, arredondada e limitada ao intervalo de classes válido. A combinação, correspondente à submissão 6, obteve um Macro F1 de 0,5024, utilizando o regressor em 11,1% dos casos de validação.

O modelo final, correspondente à submissão 14, combina três famílias de classificadores ordinais (XGBoost, LightGBM e HistGradientBoosting; Ke et al., 2017; Pedregosa et al., 2011). Cada família agrega as probabilidades de várias sementes, sendo posteriormente calculada a média com pesos iguais das três famílias. Foram treinados 165 classificadores binários (15 fronteiras multiplicadas por 11 sementes distribuídas pelas famílias).

#figure(
  table(
    columns: (1.45fr, 2.8fr, 0.75fr),
    align: (left, left, center),
    table.header([*Família*], [*Configuração principal*], [*Sementes*]),
    [XGBoost], [300 árvores; taxa 0,05; profundidade 4; peso mínimo de nó 3; subamostras 0,8 e 0,5 de atributos.], [5],
    [LightGBM], [300 árvores; taxa 0,05; 15 folhas; mínimo 20 registos por folha; subamostras 0,8 e 0,5; L2 = 1.], [4],
    [HistGradientBoosting], [300 iterações; taxa 0,05; 15 folhas; mínimo 20 registos por folha; L2 = 1; sem paragem antecipada.], [2],
  ),
  caption: [Configuração das três famílias utilizadas no ensemble ordinal final.],
) <tab-ensemble-ordinal>

As decisões são tomadas de acordo com duas regras: se a probabilidade máxima for igual ou superior a 0,40, é escolhida a classe mais provável; senão, utiliza-se a mediana da distribuição, ou seja, a primeira classe cuja probabilidade acumulada atinge 50%. Aplica-se depois a correção pela faixa mínima estimada.

Para selecionar o limiar de confiança, foram testados
os valores 0,30, 0,35, 0,40, 0,45, 0,50 e 0,55.
O valor de 0,40 foi selecionado em três das cinco partes da validação cruzada, enquanto nas restantes foi selecionado o valor de 0,45.
Assim, adotou-se o limiar fixo de 0,40 para a previsão do conjunto de teste.

Esta regra explora a ordem das faixas nos casos de menor confiança e dispensa um regressor adicional. A concordância de 77,7% entre as classes mais prováveis das três famílias indica que estas apresentam alguma diversidade, permitindo que a média atenue parte dos erros individuais.

= Análise de Resultados
== Desempenho dos modelos

A evolução das abordagens foi marcada por duas melhorias principais: a passagem dos classificadores individuais para modelos de _boosting_ e a reformulação ordinal do problema. A combinação de três famílias ordinais com a regra da mediana obteve o melhor desempenho entre as variantes principais avaliadas.

#figure(
  table(
    columns: (2.7fr, 1fr),
    align: (left, center),
    table.header([*Variante*], [*Macro F1*]),
    [XGBoost multiclasse], [0,4800],
    [XGBoost ordinal], [0,4995],
    [XGBoost ordinal + regressor], [0,5024],
    [XGBoost ordinal + mediana], [0,5031],
    [LightGBM ordinal + mediana], [0,5040],
    [HistGradientBoosting ordinal + mediana], [0,4988],
    [Média dos três + regressor], [0,5053],
    [Média dos três + mediana], [0,5077],
  ),
  caption: [Comparação das principais variantes a partir das previsões de validação cruzada.],
) <tab-variantes-ordinais>

O ensemble ordinal obteve um Macro F1 de 0,5077, com 50,1% de acerto exato e 89,1% das previsões a uma
faixa ou menos da correta, utilizando o limiar
selecionado em cada parte da validação cruzada.

== Análise dos erros de classificação
#figure(
  image("Imagens/matriz_confusao_sub14.png", width: 70%),
  caption: [
    Matriz de confusão normalizada do ensemble ordinal
    final, obtida através das previsões OOF com os
    limiares de decisão selecionados em cada fold.
    Valores apresentados em percentagem.
  ],
) <fig-matriz-confusao-gb>

A matriz de confusão foi obtida a partir das previsões OOF
do ensemble ordinal final, utilizando os limiares de
decisão selecionados em cada fold e a correção pela
faixa etária mínima. A normalização por linha permite
comparar o desempenho entre classes com diferentes
números de indivíduos.

A faixa dos 15–17 anos apresentou o melhor F1-Score
(0,8638), seguida das faixas dos 60–64 (0,6845),
55–59 (0,6824) e 50–54 anos (0,6522). Estes resultados
são consistentes com a existência de perfis
socioeconómicos mais diferenciados e com as regras de
aplicação de determinadas perguntas do questionário.

Em contrapartida, observaram-se maiores dificuldades
na distinção das faixas dos 30–34 e 75–79 anos, com
valores de F1 de 0,3439 e 0,3545, respetivamente.
O desempenho não depende exclusivamente da frequência
das classes, uma vez que a faixa dos 15–17 anos,
com apenas 207 indivíduos, apresentou resultados
superiores aos da faixa dos 70–74 anos, constituída
por 1 000 indivíduos e com um F1 de 0,3802.

As confusões concentram-se sobretudo entre faixas
adjacentes. Por exemplo, 36,0% dos indivíduos dos
18–19 anos foram classificados na faixa dos 20–24,
enquanto 31,9% dos indivíduos dos 55–59 anos foram
classificados na faixa dos 60–64. No sentido inverso,
26,0% dos indivíduos dos 60–64 anos foram classificados
na faixa dos 55–59.

Das 5 472 previsões incorretas, 4 282 (78,3%)
correspondem a faixas adjacentes. Embora o acerto
exato tenha sido de 50,1%, em 89,1% dos casos a
previsão encontra-se a uma faixa ou menos da declarada.
Apenas 226 indivíduos (2,06%) apresentaram discrepâncias
de três ou mais faixas etárias.

O predomínio de erros de reduzida magnitude ordinal
sugere uma sobreposição considerável dos perfis de
indivíduos pertencentes a faixas próximas, reforçando
a pertinência de considerar a estrutura ordinal do
problema e de complementar o Macro F1 com métricas
sensíveis à distância entre classes.

== Limites do desempenho e análise crítica

O patamar de ~0,51 não resulta de falta de capacidade do modelo, mas da
informação disponível. A AUC dos classificadores binários entre faixas
vizinhas (5 folds, no próprio par) varia entre 0,612 e 1,000 (média 0,771):
as fronteiras 50–54/55–59 (1,000) e 60–64/65–69 (0,990) são estruturais
(corte dos 55 anos e reforma), enquanto 70–74/75–79/80–84/85+ ficam em
0,61–0,66. A curva de aprendizagem sobe apenas de 0,417 (25% do treino)
para 0,471 (100%), ~+0,004 por cada +25% de dados. Cerca de 94% / 82% das
linhas partilham o perfil exato nas 10 / 20 variáveis mais associadas ao
alvo com pelo menos outra faixa (78% com 40 variáveis), pelo que parte do
erro é irredutível.

#figure(
  table(
    columns: (1.5fr, 1fr, 1fr, 1fr, 1fr, 1fr),
    align: (left, center, center, center, center, center),
    table.header([*Alvo*], [*16 classes*], [*12 classes*], [*10 classes*], [*8 classes*], [*5 classes*]),
    [Macro F1], [0,504], [0,611], [*0,641*], [0,763], [0,833],
  ),
  caption: [Macro F1 do modelo congelado após agrupar faixas adjacentes (sem retreino).],
) <tab-faixas-grosseiras>

Agrupando faixas adjacentes, o mesmo modelo sobe para 0,641 a 10 classes, e
a tolerância de ±1 faixa dá 0,881; estas são métricas mais grosseiras, não
comparáveis à métrica oficial de 16 classes. Um modelo treinado diretamente
a 10 classes obtém 0,6176, abaixo dos 0,641 por fusão. A literatura sobre
idade a partir de inquéritos de saúde não reporta 0,65–0,70 em 16 classes
(o benchmark público mais próximo, NHANES, é binário 65+), e com
biomarcadores objetivos o R² cai para perto de zero dentro de uma década.

== Resultados da competição Kaggle

Ao longo do desenvolvimento foram efetuadas diferentes submissões, permitindo avaliar o desempenho no conjunto de teste através da pontuação pública da competição.

#figure(
  table(
    columns: (0.65fr, 2.6fr, 1fr, 1fr),
    align: (center, left, center, center),
    table.header([*Sub.*], [*Abordagem*], [*Validação*], [*Kaggle*]),
    [1], [Árvore de Decisão], [0,4074], [0,40],
    [2], [Regressão Logística], [0,4271], [0,43],
    [3], [Gradient Boosting], [0,4642], [0,46],
    [4], [Gradient Boosting otimizado], [0,4710], [0,45],
    [5], [XGBoost + regressor], [0,4890], [0,48],
    [6], [Ordinal + regressor], [0,5024], [0,49],
    [7], [Ensemble ordinal + mediana], [*0,509*], [*0,51*],
    [11], [Ensemble com reetiquetagem], [0,546#super("a")], [0,48],
    [12], [Ensemble ordinal + TabPFN], [0,514], [0,50],
    [13], [Ensemble + TabPFN + 12 atributos], [0,517], [0,50],
    [14], [Ensemble ordinal corrigido], [0,5077], [0,51],
  ),
  caption: [Resultados de validação e pontuações públicas observadas nas submissões.
  
  #super[a] Valor tendencioso por fuga de informação
  (secção 5.5).
  ],
) <tab-submissoes>

A submissão 14 igualou a melhor pontuação pública observada (0,51), tal como a submissão 7. As submissões 12 e 13 apresentaram resultados superiores na validação, mas essa vantagem não se refletiu na pontuação pública. A diferença entre o desempenho de validação e o resultado do Kaggle deve ser interpretada considerando a seleção de variantes, a variabilidade do subconjunto avaliado e a precisão de apresentação da pontuação. Em 2 000 reamostragens bootstrap de 1 097 pessoas, as previsões da sub07 dariam 0,506 ± 0,016 (IC 95% [0,476; 0,537]); o mesmo modelo mostraria ≥ 0,52 em cerca de 30% dos casos, pelo que a tabela pública não distingue diferenças abaixo de ~0,02.

A submissão 14 foi selecionada como modelo final, correspondendo à arquitetura da submissão 7
treinada após a correção da idade mínima. Ambas obtiveram uma pontuação pública de 0,51
no Kaggle.

== Experiências e abordagens não adotadas

Foram testadas várias alternativas para melhorar o desempenho. As experiências incluíram a afinação de modelos, representação dos dados, combinação de previsões e a seleção automática de atributos e pesos.

#figure(
  table(
    columns: (1.25fr, 2.95fr),
    align: left,
    table.header([*Experiência*], [*Resultado e decisão*]),
    [Redes neuronais], [MLP e variantes com _embeddings_, _dropout_ e normalização obtiveram aproximadamente 0,409–0,434; não superaram os modelos de árvores nem melhoraram o ensemble.],
    [CatBoost e DART], [Foram avaliadas alternativas de _boosting_, sem um ganho suficientemente consistente face à configuração selecionada.],
    [_Stacking_ e especialistas], [Os meta-modelos e classificadores especializados não melhoraram a combinação final; a média simples das probabilidades revelou-se mais robusta nas experiências realizadas.],
    [Procura automática], [Algoritmos genéticos, PSO, _simulated annealing_ e seleção gulosa produziram melhorias exploratórias que não se confirmaram na avaliação posterior.],
    [Aprendizagem por reforço], [Experiências com _multi-armed bandits_ na seleção de atributos e decisões individuais não demonstraram ganhos confirmados.],
    [PCA e remoção de anomalias], [Não produziram ganhos consistentes nas configurações avaliadas; decidiu-se preservar os dados e os atributos da versão final.],
  ),
  caption: [Síntese das principais alternativas experimentadas e respetivas conclusões.],
) <tab-alternativas>

*Deteção não supervisionada de anomalias:* Foi avaliada a utilização do Isolation Forest
para identificar indivíduos com perfis pouco comuns.
A pontuação de anomalia obtida por este algoritmo foi utilizada como atributo adicional de um modelo
ordinal baseado em XGBoost.

#figure(
  table(
    columns: (2fr, 1fr),
    align: (left, center),

    table.header(
      [*Configuração*],
      [*Macro F1*],
    ),

    [Modelo ordinal de referência], [0,5026],
    [Modelo ordinal com Isolation Forest], [0,4952],
  ),
  caption: [Impacto da utilização da pontuação
  de anomalia como atributo adicional.],
) <tab-isolation-forest>

A inclusão deste atributo não melhorou o desempenho
preditivo. Uma possível explicação reside no facto
de uma observação pouco frequente no conjunto de dados
não corresponder necessariamente a um perfil incompatível com a sua faixa etária.

Assim, privilegiou-se a deteção baseada na relação
entre a faixa declarada, a previsão do modelo e
as regras de coerência do questionário.

Uma abordagem promissora consistiu na combinação com TabPFN, um modelo pré-treinado para dados tabulares. Isoladamente, obteve 0,4960, abaixo do ensemble ordinal. Contudo, a combinação em proporções iguais produziu 0,5143, enquanto a combinação adicional com uma variante ordinal com 12 atributos derivados obteve 0,5171. As duas variantes melhoraram o resultado de referência de 0,5087 nas cinco partes da validação. Esta melhoria é compatível com a complementaridade entre os erros dos modelos, mas não permite concluir que a vantagem se manteria em novos dados, uma vez que foram avaliadas várias configurações.

*Identificação de fuga de informação:* Investigou-se também a remoção e a reetiquetagem dos registos considerados pouco compatíveis com a faixa declarada. A reetiquetagem dos 15% de registos selecionados com base em previsões OOF globais produziu um resultado aparentemente elevado, de 0,5460. Apesar de cada previsão ser obtida por um modelo que não treinou com o próprio registo, os modelos utilizados para gerar os novos rótulos podiam ter tido acesso à parte que posteriormente seria utilizada na avaliação. Criou-se, desta forma, um canal indireto de fuga de informação.

A submissão obteve 0,48 no Kaggle. Quando a parte de avaliação foi excluída dos modelos geradores dos rótulos, 32,4% dos rótulos anteriormente alterados apresentaram diferenças. Numa variante de ensemble, a validação revista, com regeneração dos rótulos dentro de cada parte de treino, obteve 0,4981, não superando a variante equivalente sem reetiquetagem (0,5023). Embora a alteração do protocolo não permita atribuir toda a diferença exclusivamente à fuga de informação, ficou demonstrado que o procedimento inicial não assegurava uma avaliação independente.

Esta experiência evidencia a importância de executar as etapas supervisionadas de seleção, limpeza e transformação exclusivamente com os dados de treino de cada parte da validação. Por essa razão, os rótulos originais foram preservados no modelo final.

= Interpretabilidade e Caracterização das Faixas Etárias

== Importância global dos atributos

A análise de interpretabilidade foi conduzida através de valores SHAP (_SHapley Additive exPlanations_; Lundberg e Lee, 2017), que quantificam o contributo dos atributos para a pontuação de cada classe, relativamente a um valor de referência. Os valores permitem analisar previsões individuais e, através da agregação dos valores absolutos, identificar os atributos que mais contribuem para as decisões do modelo.

Devido à complexidade do ensemble final, utilizou-se um XGBoost multiclasse treinado com os mesmos 339 atributos como modelo de referência para a interpretabilidade global e por classe. Foram ainda explicados classificadores binários individuais da formulação ordinal. Os resultados SHAP não constituem, por isso, uma decomposição direta das decisões dos 165 classificadores do ensemble.

Os valores foram calculados numa amostra estratificada de aproximadamente 2 000 indivíduos, através de TreeSHAP. Para obter a importância global, calculou-se a média dos valores absolutos de SHAP, agregando as 16 classes e as categorias _one-hot_ da mesma variável de origem.

#figure(
  image("Imagens/shap_global.png", width: 65%),
  caption: [Importância global dos atributos segundo
    os valores SHAP.],
) <fig-shap-global>

As 20 variáveis mais importantes representam cerca
de 60% da importância total agregada. A situação
profissional (`MAINSTAT`), com 7%, e o estado civil (`MARSTALEGAL`), com 4,8%, refletem a influência
das diferentes etapas da vida social e familiar.

Destacam-se também as variáveis `IN15`, relativa à dificuldade em lavar as mãos e a cara, e `PC1A`,
relativa ao grau de dificuldade em alimentar-se sozinho. As questões de autonomia presentes entre
os atributos mais relevantes concentram aproximadamente
28% da importância total, resultado influenciado
pelo facto de parte destas perguntas ser aplicada
exclusivamente a indivíduos com 55 ou mais anos.

A composição do agregado familiar e a escolaridade
apresentam igualmente contribuições relevantes.
A variável `IDADE_MINIMA`, construída durante a
engenharia de atributos, representa aproximadamente
2,5% da importância total.

Estes resultados demonstram que a capacidade
preditiva depende tanto das características dos
indivíduos como da estrutura do questionário.
Os valores SHAP quantificam a importância dos
atributos para o modelo, não devendo ser interpretados
como medidas de causalidade.

== Análise por faixa etária

Para analisar como os fatores de discriminação se alteram ao longo da escala etária, foram explicadas cinco fronteiras binárias da formulação ordinal.

#figure(
  table(
    columns: (0.9fr, 2.8fr),
    align: left,
    table.header([*Fronteira*], [*Principais fatores de distinção*]),
    [20 anos], [Situação profissional, estado civil, existência de companheiro e escolaridade.],
    [35 anos], [Estado civil, autonomia e idade mínima estimada.],
    [55 anos], [Aplicabilidade e respostas às questões de autonomia e cuidados pessoais.],
    [65 anos], [Composição do agregado (`HH_ACT`, `HH_INACT`) e situação profissional.],
    [80 anos], [Situação profissional, viuvez, dificuldades nas atividades diárias e utilização de cuidados de saúde.],
  ),
  caption: [Fatores com maior importância SHAP em fronteiras etárias selecionadas.],
) <tab-fronteiras>

A importância das características varia com a fronteira em análise. Aos 55 anos é particularmente relevante a aplicabilidade do bloco de autonomia. Aos 65 anos, `HH_ACT` (número de indivíduos entre os 16-64 anos empregados) e `HH_INACT` (número de indivíduos entre os 16-64 desempregados ou inativos) representam conjuntamente 31% da importância deste classificador binário.
Esta importância é consistente com a distribuição
destas variáveis: dos 3 204 indivíduos para os quais a soma de `HH_ACT` e `HH_INACT` é igual a zero, 3 202 pertencem a faixas etárias de 65 ou mais anos.
Esta relação resulta da própria construção das variáveis, que contabilizam os membros do agregado
entre os 16 e os 64 anos, incluindo o inquirido. Assim, estas variáveis fornecem informação indireta sobre a idade (assemelha-se às regras de
aplicação do bloco de autonomia aos 55 anos).

== Caracterização dos perfis

Para completar a análise do modelo, calcularam-se 18 indicadores descritivos por faixa etária, abrangendo demografia, família, escolaridade, trabalho, saúde e hábitos de vida. Esta caracterização foi realizada a partir das faixas declaradas, permitindo interpretar os perfis sem depender exclusivamente das previsões.

#figure(
  table(
    columns: (0.65fr, 0.5fr, 0.65fr, 0.6fr, 0.65fr, 0.65fr, 0.65fr, 0.6fr, 0.6fr, 0.55fr),
    align: (left, center, center, center, center, center, center, center, center, center),
    table.header(
      [*Faixa*], [*n*], [*Mulh. %*], [*Sup. %*], [*Estud. %*], [*Empreg. %*],
      [*Reform. %*], [*Saúde boa %*], [*Doenças*], [*F1*],
    ),
    [15–17], [207], [53,6], [0,0], [98,6], [0,5], [0,0], [91,3], [0,65], [0,864],
    [18–19], [172], [47,1], [1,2], [75,6], [10,5], [0,0], [89,0], [0,48], [0,466],
    [20–24], [399], [51,1], [21,3], [38,8], [46,1], [0,0], [83,2], [0,71], [0,628],
    [25–29], [377], [54,1], [31,6], [6,4], [75,3], [0,3], [84,6], [0,75], [0,432],
    [30–34], [449], [59,5], [29,2], [1,1], [82,0], [0,0], [80,2], [0,88], [0,344],
    [35–39], [647], [56,6], [28,7], [0,5], [86,7], [0,0], [75,4], [1,03], [0,383],
    [40–44], [859], [55,3], [31,4], [0,0], [85,0], [0,5], [68,5], [1,28], [0,400],
    [45–49], [862], [54,8], [23,9], [0,1], [82,6], [0,8], [55,2], [1,60], [0,418],
    [50–54], [905], [57,3], [18,5], [0,2], [76,7], [2,1], [47,5], [2,20], [0,652],
    [55–59], [1 014], [52,8], [13,3], [0,3], [67,9], [6,8], [42,1], [2,44], [0,682],
    [60–64], [1 062], [58,6], [11,7], [0,1], [40,6], [31,4], [32,7], [3,19], [0,685],
    [65–69], [1 040], [54,3], [11,6], [0,0], [13,8], [72,2], [29,2], [3,43], [0,547],
    [70–74], [1 000], [58,8], [7,4], [0,0], [2,3], [90,4], [19,1], [3,80], [0,380],
    [75–79], [823], [63,4], [6,3], [0,1], [1,2], [88,7], [12,6], [4,28], [0,355],
    [80–84], [650], [62,8], [3,7], [0,0], [0,2], [90,6], [13,4], [4,45], [0,408],
    [85+], [496], [63,5], [5,0], [0,2], [0,4], [89,9], [12,5], [4,26], [0,480],
  ),
  caption: [Caracterização das 16 faixas por indicadores da amostra e F1 na previsão OOF.],
) <tab-perfis-etarios>

A saúde autoavaliada como boa ou muito boa diminui de 91% nos 15–17 anos para 12% nos 85 ou mais anos, enquanto o número médio de doenças crónicas declaradas aumenta de 0,7 para 4,3. Nas classes em que as perguntas de autonomia se aplicam, as dificuldades tornam-se mais frequentes com a idade. A transição estudo–trabalho–reforma e a composição familiar ajudam a explicar as diferenças sociais identificadas.

#figure(
  image("Imagens/perfil_faixas.png", width: 78%),
  caption: [Caracterização das faixas etárias através
    de indicadores sociodemográficos, de saúde
    e de hábitos de vida.],
) <fig-perfis-etarios>

No conjunto analisado, a escolaridade superior é mais frequente entre os 25 e os 44 anos do que nas idades mais avançadas. Este padrão pode refletir diferenças geracionais e de acesso à educação, não apenas efeitos do envelhecimento. De igual modo, os indicadores descrevem a amostra e não devem ser interpretados como estimativas ponderadas de toda a população portuguesa.

== Análise de agrupamentos
Investigou-se se seria possível recuperar as faixas etárias diretamente a partir da estrutura dos atributos, sem recorrer aos rótulos durante o ajuste. Inicialmente, aplicou-se KMeans com diferentes números de grupos à base de 339 atributos. Para 16 grupos obteve-se um Adjusted Rand Index (ARI) de 0,108 e um coeficiente de silhueta de 0,015, indicando baixa concordância com as faixas reais e pouca separação entre os grupos obtidos.

Para aprofundar esta análise, compararam-se KMeans, KMedoids e DBSCAN na base final de 339 atributos, ajustando o pré-processamento e os modelos com os dados de treino de cada parte da validação. KMeans e KMedoids foram configurados com 16 grupos. Devido ao custo computacional, o KMedoids recorreu a uma amostra de 2 000 registos e a 30 componentes de SVD. O DBSCAN utilizou min_samples=5 e um raio definido pelo quantil de 90% das distâncias ao quinto vizinho no conjunto de treino.

#figure(
  table(
    columns: (1.3fr, 1.3fr, 0.8fr, 0.8fr, 0.8fr),
    align: (left, center, center, center, center),

    table.header(
      [*Método*], [*ARI*], [*Pureza*],
      [*Grupos*], [*Ruído*],
    ),

    [KMeans], [0,095 ± 0,004], [23,4%], [16], [—],
    [KMedoids], [0,075 ± 0,010], [21,3%], [16], [—],
    [DBSCAN], [0,000], [9,9%], [\~1], [6,9%],
  ),
  caption: [Comparação dos métodos de agrupamento
    em validação cruzada com os 339 atributos finais.],
) <tab-clustering>

O DBSCAN formou essencialmente um único grupo e classificou cerca de 6,9% dos registos como ruído. O ARI e a pureza foram calculados excluindo os registos classificados como ruído. Nenhum dos métodos, nas configurações experimentadas, recuperou satisfatoriamente as faixas etárias reais. Com k = 2, o KMeans separa quase exatamente o corte dos 55 anos (98,1% vs 13,8% de pessoas com 55+); com k = 16, só as pontas (15–17 e 85+) formam grupos próprios e a faixa mais comum de um grupo nunca chega a 48%.

Estes resultados são consistentes com os obtidos anteriormente na base alternativa de 311 atributos, reforçando a conclusão de que as faixas etárias não correspondem a grupos naturais claramente separados no espaço dos atributos.

O código desta experiência encontra-se no ficheiro
`experiencias/scripts/exp_clustering.py`.

= Identificação de Anomalias

== Metodologia de deteção
A deteção de anomalias foi realizada através de três
abordagens complementares.

A primeira abordagem, desenvolvida no Notebook 4, utilizou as previsões fora da amostra do modelo ordinal combinado com um regressor, correspondente à submissão 6.
Foram aplicadas regras de coerência e uma medida de
compatibilidade probabilística, definida como a soma
das probabilidades atribuídas à faixa etária declarada
e às respetivas faixas adjacentes.
Foram sinalizados pelo modelo os indivíduos cuja
medida de compatibilidade era inferior a 0,05. A esta soma chamou-se `P_DECLARADA`.

A segunda abordagem utilizou as previsões do ensemble
ordinal final, correspondente à submissão 14, considerando
como candidatos a perfis anómalos os indivíduos com
uma discrepância de pelo menos três faixas etárias
entre o valor declarado e o previsto.

A terceira abordagem procurou reduzir a dependência dos modelos relativamente às regras de aplicação do questionário. Para tal, foram treinados modelos ordinais com conjuntos reduzidos de atributos, excluindo variáveis cuja aplicabilidade ou construção fornece informação direta ou indireta sobre a idade registada (bloco dos 55 anos, módulo de saúde da mulher, `HH_ACT`/`HH_INACT`). Pretendeu-se, desta forma, identificar discrepâncias entre os perfis dos indivíduos e as respetivas faixas declaradas que poderiam permanecer ocultas no modelo original.

== Identificação e classificação das anomalias
A análise probabilística identificou 37 indivíduos, dos quais 21 foram previstos como mais novos e 16 como mais velhos. As regras de coerência identificaram 17 indivíduos, três casos comuns aos dois critérios.
Os 51 casos resultantes (0,47% do treino) foram classificados automaticamente nas categorias apresentadas na @tab-anomalias.

#figure(
  table(
    columns: (1.7fr, 0.5fr, 1fr, 2.8fr),
    align: (left, center, center, left),

    table.header(
      [*Categoria*],
      [*N.º*],
      [*% sinalizados*],
      [*Interpretação*],
    ),

    [Perfis excecionais], [41], [80,4%],
    [Combinações pouco habituais, mas potencialmente plausíveis.],

    [Prováveis erros de registo], [6], [11,8%],
    [Incoerência com a idade mínima ou sinalização
    simultânea pelas regras e pelo modelo.],

    [Artefactos do modelo], [4], [7,8%],
    [Erros associados à interpretação de respostas
    em falta nas perguntas de autonomia.],

    [*Total*], [*51*], [*100%*],
    [*0,47% do conjunto de treino.*],
  ),
  caption: [Distribuição dos indivíduos sinalizados
  pelas três categorias de anomalias.],
) <tab-anomalias>

A análise da distância
ordinal entre a faixa etária declarada e a prevista
pelo ensemble ordinal final, identificou discrepâncias expressivas, independentemente
da sua probabilidade estimada ou das regras de coerência.

#figure(
  table(
    columns: (2.5fr, 1fr, 1fr),
    align: (left, center, center),

    table.header(
      [*Discrepância*],
      [*Indivíduos*],
      [*% do treino*],
    ),

    [Previsão inferior em três ou mais faixas],
    [145], [1,32%],

    [Previsão superior em três ou mais faixas],
    [81], [0,74%],

    [*Total*], [*226*], [*2,06%*],
  ),
  caption: [Grandes discrepâncias entre as faixas
  declaradas e as previstas pelo ensemble ordinal final.],
) <tab-discrepancias>

Dos 226 indivíduos identificados, 64,2% foram previstos numa faixa inferior à declarada e 35,8% numa faixa superior. Esta discrepância não implica necessariamente a existência de um erro de registo, podendo resultar de um perfil
excecional ou de uma limitação do modelo.

== Análise de casos individuais
As Tabelas 19 e 20 apresentam os seis indivíduos classificados pelo Notebook 4 como prováveis erros de registo e exemplos de perfis excecionais, respetivamente. 

#figure(
  table(
    columns: (0.7fr, 0.9fr, 0.9fr, 0.8fr, 3fr),
    align: (center, center, center, center, left),

    table.header(
      [*PID*],
      [*Declarada*],
      [*Prevista*],
      [*$P_"decl."$*],
      [*Motivo de sinalização*],
    ),

    [1293], [85+], [65–69], [0,001],
    [Atividade profissional e reduzida
    compatibilidade com a faixa declarada.],

    [13301], [85+], [55–59], [0,001],
    [Atividade profissional e perfil associado
    a uma faixa etária inferior.],

    [874], [20–24], [50–54], [0,003],
    [Menopausa declarada e baixa compatibilidade
    com a faixa etária.],

    [554], [15–17], [30–34], [0,242],
    [Última gravidez declarada há 16 anos.],

    [8743], [20–24], [25–29], [0,553],
    [Última gravidez declarada há 12 anos
    e menopausa declarada.],

    [9151], [45–49], [65–69], [0,994],
    [Última gravidez declarada há 50 anos.],
  ),
  caption: [Casos originalmente classificados
    como prováveis erros de registo no Notebook 4.],
) <tab-erros-registo>


#figure(
  table(
    columns: (0.7fr, 0.9fr, 0.9fr, 1.3fr, 2.5fr),
    align: (center, center, center, left, left),

    table.header(
      [*PID*],
      [*Declarada*],
      [*Prevista*],
      [*Categoria*],
      [*Justificação*],
    ),

    [7191], [50–54], [25–29],
    [Perfil excecional],
    [Estudante com mestrado, cujo perfil académico
    é associado a indivíduos mais jovens.],

    [13435], [75–79], [50–54],
    [Artefacto do modelo],
    [Interpretação incorreta da categoria
    "Sem resposta" nas perguntas de autonomia.],
  ),
  caption: [Exemplos de anomalias que não
    implicam necessariamente erros de registo.],
) <tab-exemplos-anomalias>

=== Interpretabilidade individual
De forma a compreender os fatores associados às discrepâncias identificadas, foram analisados
os valores SHAP individuais de dois casos selecionados no Notebook 4.
As explicações foram obtidas através do modelo XGBoost multiclasse, treinado sem incluir
o indivíduo analisado, considerando a pontuação da faixa prevista pelo modelo correspondente
à submissão 6.

#figure(
  image("Imagens/shap13301.png", width: 58%),
  caption: [Análise SHAP individual do PID 13301
    para a faixa dos 55–59 anos.],
) <fig-shap-13301>

No PID 13301 (pertence à faixa dos 85 ou mais anos, previsto como 55–59), a composição familiar, a situação profissional e a ausência de dificuldades de autonomia favoreceram a previsão de uma faixa inferior. Apesar da sinalização automática como provável erro de registo, o perfil é plausível.

#figure(
  image("Imagens/shap874.png", width: 58%),
  caption: [Análise SHAP individual do PID 874
    para a faixa dos 50–54 anos.],
) <fig-shap-874>

No PID 874 (pertence à faixa dos 20-24 anos, previsto como 50-54), a menopausa declarada apresenta a maior contribuição positiva (SHAP = 1,26) para a pontuação da faixa analisada. O estado civil e a escolaridade contribuem igualmente para a associação do perfil a
uma faixa etária superior.
Estas características justificam a sinalização do indivíduo para análise adicional, sem
permitir confirmar a existência de um erro de registo.

== Limitações da abordagem
=== Sensibilidade ao limiar de deteção
Avaliou-se a sensibilidade da deteção a diferentes limiares de compatibilidade, mantendo os restantes parâmetros constantes.

#figure(
  table(
    columns: (1fr, 1fr, 1fr, 1.5fr),
    align: center,

    table.header(
      [*Limiar*],
      [*Indivíduos*],
      [*% do treino*],
      [*Erro ≥ 3 faixas*],
    ),

    [1%], [10], [0,09%], [8],
    [2,5%], [14], [0,13%], [10],
    [*5%*], [*37*], [*0,34%*], [*26*],
    [10%], [75], [0,68%], [53],
  ),
  caption: [Sensibilidade da deteção probabilística
    a diferentes limiares de compatibilidade
    na submissão 6.],
) <tab-sensibilidade>

Selecionamos o limiar de 5%, por permitir um volume de casos adequado à análise individual.
A ausência de anomalias previamente validadas impede determinar o limiar de maior precisão.

=== Caracterização dos indivíduos com grandes discrepâncias
Os indicadores de saúde e socioeconómicos dos 226 indivíduos  cuja previsão se afastou 3 ou mais faixas etárias da declarada foram comparados com as médias do treino por faixa etária, ponderadas pela composição etária de cada grupo.

#figure(
  table(
    columns: (2fr, 1.4fr, 1.4fr),
    align: (left, center, center),

    table.header(
      [*Indicador*],
      [*Previstos mais novos (145)* \
        Observado / Esperado],
      [*Previstos mais velhos (81)* \
        Observado / Esperado],
    ),

    [Número médio de doenças crónicas],
    [1,27 / 2,57], [2,58 / 2,06],

    [Saúde boa ou muito boa],
    [57% / 42%], [37% / 56%],

    [Ensino superior],
    [19% / 18%], [11% / 18%],

    [Rendimento no 4.º ou 5.º quintil],
    [40% / 36%], [23% / 35%],

    [Vive sozinho],
    [30% / 31%], [43% / 22%],
  ),
  caption: [Caracterização dos indivíduos com
    grandes discrepâncias face aos valores esperados
    para as respetivas faixas etárias.],
) <tab-caracterizacao-anomalias>

Os indivíduos previstos como mais novos apresentam
menos doenças crónicas e uma perceção mais favorável
do estado de saúde relativamente às suas idades. Por outro lado, os previstos como mais velhos apresentam mais doenças crónicas, pior estado de saúde, menores
níveis de escolaridade e rendimento e maior frequência de agregados unipessoais.

Como estes atributos também são utilizados pelo
modelo, a comparação constitui uma caracterização
descritiva dos perfis, não uma validação independente
da idade biológica.

=== Influência da correção pela idade mínima
Avaliou-se o impacto da correção pela idade mínima no desempenho do ensemble final e na identificação de grandes discrepâncias.

#figure(
  table(
    columns: (1.7fr, 1fr, 1fr, 1.2fr),
    align: (left, center, center, center),

    table.header(
      [*Configuração*],
      [*Macro F1*],
      [*Acerto exato*],
      [*Erros ≥ 3 faixas*],
    ),

    [Sem correção], [0,5070], [50,03%], [225],
    [Com correção], [0,5077], [50,08%], [226],
  ),
  caption: [Impacto da correção pela idade mínima
    no desempenho do modelo final.],
) <tab-correcao-idade>

A  correção alterou nove das 10 962 previsões, tornando seis corretas.
Apesar do ganho de desempenho reduzido (+0,0007), manteve-se a restrição por favorecer a  coerência das previsões.

=== Dependência da estrutura do questionário
A remoção do bloco de autonomia reduziu o Macro F1 do Gradient Boosting de 0,469 para 0,436 e aumentou de 5 para 621 as previsões que atravessam a fronteira dos 55 anos. Este resultado demonstrou que parte da capacidade preditiva depende das regras de aplicação do inquérito e essa dependência pode ocultar perfis anómalos.

Para avaliar este efeito, repetiu-se a deteção probabilística com três configurações do modelo ordinal:
- Todos os atributos (339 atributos): configuração original.
- Sem bloco dos 55 anos (320 atributos): exclusão das 17 perguntas de autonomia e dos dois atributos agregados associados.
- Perfil reduzido (297 atributos): exclusão adicional do módulo de saúde da mulher e das variáveis HH_ACT e HH_INACT.

Mantiveram-se as cinco partes da validação cruzada, cinco sementes e o limiar de compatibilidade de 5%. Utilizou-se a classe mais provável para uma confiança igual ou superior a 0,35 e a mediana nos restantes casos.

#figure(
  table(
    columns: (2.6fr, 1fr, 1fr, 1fr),
    align: (left, center, center, center),

    table.header(
      [*Indicador*],
      [*Todos os atributos*],
      [*Sem bloco dos 55*],
      [*Perfil reduzido*],
    ),

    [N.º de atributos], [339], [320], [297],

    [Macro F1], [0,502], [0,475], [0,421],

    [Previsões que cruzam os 55 anos],
    [4], [548], [868],

    [*Anomalias sinalizadas*], [*37*], [*47*], [*68*],

    [Já sinalizadas na abordagem inicial],
    [37], [26], [22],

    [Anomalias que cruzam os 55 anos],
    [4], [19], [35],

    [Anomalias com erro ≥ 4 faixas],
    [17], [27], [50],

    [Distância média das anomalias (faixas)],
    [3,5], [3,9], [4,5],
  ),
  caption: [Impacto da remoção de atributos
    condicionados pela idade na deteção
    probabilística de anomalias.],
) <tab-anomalias-perfil>

O perfil reduzido identificou 46 novos casos entre os 68 sinalizados. Em 22 destes, o modelo original atribuía uma compatibilidade igual ou superior a 50%. A remoção dos atributos permitiu identificar 35 discrepâncias que atravessam a fronteira dos 55 anos.

A redução do Macro F1 para 0,421 sugere que parte das novas sinalizações poderá resultar de erros de classificação. Assim, esta abordagem foi utilizada como complemento à lista principal de 51 indivíduos, mantendo-se a submissão 14 como modelo final.

= Reprodutibilidade
O projeto foi organizado numa sequência de etapas
documentadas nos Notebooks 1 a 4, abrangendo a
análise e preparação dos dados, engenharia de
atributos, modelação, interpretabilidade e
identificação de anomalias.

O ambiente computacional de referência utilizou
Python 3.10.22, encontrando-se as versões das
bibliotecas documentadas no ficheiro
`requirements.txt`. Foram fixadas sementes
aleatórias no treino e na validação cruzada.

A reprodução do trabalho requer a colocação dos
dados originais na pasta `data/`, a instalação
das dependências e a execução sequencial dos
notebooks.

```bash
pip install -r requirements.txt
cd notebooks
jupyter nbconvert --to notebook --execute Notebook_01.ipynb --inplace
jupyter nbconvert --to notebook --execute Notebook_02.ipynb --inplace
jupyter nbconvert --to notebook --execute Notebook_03.ipynb --inplace
jupyter nbconvert --to notebook --execute Notebook_04.ipynb --inplace
```

A preservação das previsões fora da amostra em cache permite recuperar os resultados de referência,
distinguindo-se da reprodução integral do treino. As caches principais (`oof_ordinal_lgbm_hgb.csv`,
`previsoes_oof_nb04.csv`, `previsoes_oof_perfil.csv`) permitem recuperar esses resultados; apagá-las
obriga a recalcular e, com versões diferentes das bibliotecas, os valores podem variar ligeiramente.

As experiências complementares podem ser executadas a partir da raiz do projeto:

```bash
python experiencias/scripts/testes_relatorio.py
python experiencias/scripts/exp_selecao_correlacao.py
```

Para preservar a legibilidade dos notebooks principais, as experiências exploratórias complementares foram organizadas separadamente. Os ficheiros registo_experiencias.md e experiencias_rui.md documentam as configurações avaliadas, os resultados obtidos e as decisões metodológicas. Os scripts disponíveis encontram-se na pasta experiencias/scripts/. Algumas experiências exploratórias não incorporadas na solução final encontram-se exclusivamente documentadas nos registos experimentais.

Para a análise complementar de anomalias com conjuntos reduzidos de atributos, foi preservado o ficheiro previsoes_oof_perfil.csv, que contém as probabilidades fora da amostra das duas configurações reduzidas. A execução da secção 4.5 do Notebook 4 permite reproduzir os resultados e gerar a lista de indivíduos sinalizados no ficheiro anomalias_perfil_nb04.csv. O PDF é gerado com `typst compile report/main.typ report/main.pdf`.

= Conclusões e Recomendações
O trabalho desenvolvido permitiu explorar a relação entre características de saúde, hábitos de vida e condições socioeconómicas dos indivíduos e a respetiva faixa etária. A análise dos dados evidenciou a importância das etapas da vida, da composição do agregado familiar, das doenças crónicas, da autonomia e das regras de aplicação do questionário.

A engenharia de atributos e os métodos baseados em conjuntos de árvores permitiram superar os modelos de referência. A formulação ordinal apresentou a melhoria mais expressiva entre os modelos principais, ao admitir explicitamente a relação de ordem entre as classes. O ensemble de XGBoost, LightGBM e HistGradientBoosting, combinado com a regra da mediana, alcançou um Macro F1 observado de 0,5077 e uma pontuação pública no Kaggle de 0,51.

Embora as experiências adicionais com TabPFN tenham demonstrado potencial de complementaridade, o ganho observado na validação não se confirmou na pontuação pública. A análise sistemática das alternativas que não produziram melhoria, incluindo estratégias de seleção automática, modelos neuronais e reetiquetagem, permitiu fundamentar a opção pelo modelo final.

A análise de interpretabilidade e a caracterização dos perfis permitiram identificar os fatores mais associados às transições etárias. A baixa correspondência entre os agrupamentos obtidos por aprendizagem não supervisionada e as classes reais, assim como o predomínio de confusões entre faixas adjacentes, evidenciam a dificuldade de prever intervalos etários estreitos a partir de perfis heterogéneos.

As experiências de seleção por correlação demonstraram
que a remoção de atributos com baixa associação
monotónica ao alvo não melhorou o desempenho preditivo,
justificando a manutenção dos 339 atributos.

As metodologias de deteção identificaram 51 indivíduos através da conjugação de regras de coerência e compatibilidade probabilística, dos quais seis foram classificados como prováveis erros de registo, 41 como perfis excecionais e quatro como artefactos do modelo.

A análise das previsões do ensemble ordinal final identificou ainda 226 indivíduos com discrepâncias de pelo menos três faixas etárias. A sua caracterização evidenciou diferenças nos indicadores de saúde e condições socioeconómicas relativamente aos restantes indivíduos das respetivas faixas etárias.

A remoção de atributos condicionados pela idade permitiu
sinalizar 68 indivíduos, dos quais 46 não tinham sido
identificados pela abordagem probabilística inicial,
embora o Macro F1 do modelo ordinal tenha diminuído
de 0,502 para 0,421. Estes resultados complementam
a deteção inicial de anomalias, evidenciando a
influência das regras de aplicação do questionário
na capacidade preditiva dos modelos. Os indivíduos
sinalizados constituem candidatos a revisão e não
anomalias confirmadas.

Em síntese, os resultados indicam que a aprendizagem automática pode contribuir para a caracterização e sinalização de perfis etários, mas que a sua utilização individual deve ser acompanhada de uma análise crítica das previsões, dos dados e das limitações da metodologia.

Num contexto de saúde pública, a metodologia
desenvolvida poderá auxiliar a revisão da
qualidade dos dados de inquéritos, permitindo
priorizar registos com potenciais incoerências
para análise especializada.

== Recomendações

- *Uso responsável:* usar as previsões apenas para triagem e caracterização
  agregada, nunca como diagnóstico individual, exigindo revisão humana dos
  casos sinalizados e garantindo o uso ético dos microdados.
- *Monitorização:* acompanhar o desempenho por faixa e subgrupos e documentar
  as limitações do modelo.

== Trabalho futuro

- *Validação das anomalias:* confirmar os 51 + 68 casos candidatos nos
  registos originais do INE e medir a taxa de confirmação.
- *Recolha de dados:* reduzir a dependência das regras de routing do
  questionário e recolher idade exata/ano de nascimento ou medidas biológicas
  mais próximas da idade, para tentar superar o teto de ~0,51.
- *Modelação:* validação externa em dados de outra edição do INS (ou de um
  estudo com variáveis compatíveis), calibração e incerteza, e modelos menos
  dependentes das variáveis de routing.

= Referências bibliográficas

- INE (2020). _Inquérito Nacional de Saúde 2019_. Lisboa: Instituto Nacional
  de Estatística.
- Universidade do Minho (2026). _Dados e Aprendizagem Automática: conteúdos da
  unidade curricular_. Braga: Departamento de Informática.
- Frank, E. e Hall, M. (2001). _A Simple Approach to Ordinal Classification_.
  European Conference on Machine Learning, LNCS 2167.
- Chen, T. e Guestrin, C. (2016). _XGBoost: A Scalable Tree Boosting System_.
  KDD 2016.
- Ke, G. et al. (2017). _LightGBM: A Highly Efficient Gradient Boosting
  Decision Tree_. NeurIPS 2017.
- Pedregosa, F. et al. (2011). _Scikit-learn: Machine Learning in Python_.
  JMLR 12.
- Lundberg, S. e Lee, S.-I. (2017). _A Unified Approach to Interpreting Model
  Predictions_. NeurIPS 2017.