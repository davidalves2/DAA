# Índice de `docs/` — mapa dos relatórios e notas (18 documentos)

> Registo criado 2026-11-23 na reorganização. `docs/*.md` é versionado; figuras
> (`fig_*.png`), PDFs, textos extraídos e CSVs ficam locais (`.gitignore`).
> Em caso de dúvida sobre decisões, o plano congelado manda: `plano_modelacao.md`.

## Decisões e estado (ler por esta ordem)
| Doc | O que é |
|---|---|
| `contexto.md` | Ponto de entrada: tarefa, dados, estado dos notebooks, regras de trabalho |
| `plano_modelacao.md` | **Fonte de verdade** das decisões congeladas (D1–D5) + log de experiências |
| `plano_acima05.md` | Plano para partir o teto 0.50: diagnóstico §0, tracks, **log §6 (a morada de todas as experiências)** |
| `runbook.md` | Ordem de execução dos notebooks e o que cada um regenera |

## Checkpoint e melhorias (nov 2026)
| Doc | O que é |
|---|---|
| `checkpoint_walkthrough.md` | Guião de 20 min para quatro oradores, com tempos, o que mostrar no ecrã e 10 perguntas respondidas |
| `plano_melhorias.md` | Plano de melhorias com protocolo fold-safe, lista de tentativas e §8 com o log de execução |
| `auditoria_eficiencia_checkpoint.md` | Auditoria verificada: sincronização com `main`, tratamento de dados, riscos e correções |
| `contributos_ramo_rui-1.md` | O que o ramo acrescenta ao `main`, que números citar e quais não citar |

## Resultados e experiências
| Doc | O que é |
|---|---|
| `registo_experiencias.md` | (na raiz, versionado) registo do colega — submissões 1–7 e secções 1–21 |
| `diagnostico_erros.md` | Estrutura de erros honesta: 72% off-by-one, bolsos por classe |
| `pesquisa_ganhos.md` | Pesquisa externa: ganhos além de 0.51 (losses ordinais, etc.) |
| `pesquisa_quebra_platamar.md` | Pesquisa externa (10 nov): 9 threads contra fontes primárias + shortlist executada; §10 "não incomodar" |
| `mapa_pl.md` | Mapa PL1–PL8 (58/58 ficheiros do curso prático) com tags de aplicação |
| `mapa_t.md` | Mapa da pasta de teoria T (9 PDFs / 231 pp) com tags de aplicação |
| `mapa_aplicavel.md` | **Síntese dos dois mapas**: itens priorizados com specs fold-safe + ordem de execução |

## Notebooks (`notebooks/` — raiz = pipeline+prova; `arquivo/` = fechados)
| Onde | O quê |
|---|---|
| raiz | 01 EDA → 02 encoding 311 → 03 modelo final · 04 interpretabilidade · 06 anomalias · 16 prova do leak · 18 bancada ativa · 20 RL (bandits A/B, §10 do plano) |
| `arquivo/` | 05, 07–15, 17, 19 congelados (rejeitados/retraídos/parked; ver README lá) |
| `exp/` | scripts fold-safe das experiências (GA/PSO, SA/DE, T/M/O, HSPSO-FS) + README com o veredicto de cada uma |

## Referência
| Doc | O que é |
|---|---|
| `info_kaggle.md` | Regras da competição (3 submissões/dia, formato, 30/70) |
| `relatorio.md` | Draft do relatório (24 nov): números, tabelas, figuras e reprodutibilidade; falta revisão e PDF |
| `mapa_routing.md` | Gates de routing do questionário (questão × idade × sexo) |

## Não versionados (locais)
- Figuras `fig_nb14_*.png`, `fig_sub6_*.png`, `fig_sub7_*.png`, `fig_retrato_faixas.png`,
  `fig_km_idade.png`, `fig_routing.png` · `INS2019_questionario_CAPI.pdf` +
  `.txt` (extraído) · `dicionario_variaveis.csv`, `mapa_routing.csv` (dados).
