# Projeto: TGB — Home Credit (Credit Risk Model Stability)

<!-- Equivalente ao ~/.claude/local/empresa.md da skill setup-empresa, mas versionado com o projeto:
o "contexto da empresa" aqui é a base pública do Kaggle e o workspace do TCC. Curto de propósito. -->

## Área e domínio
- Trabalho de graduação em Estatística (UFSCar): PD comportamental de crédito ao consumo.
- Target: `target` (1 = inadimplente), um por caso (`case_id`). Taxa de maus da base: 3,14% (47.994 de 1.526.659).
- Métricas usuais: AUC/Gini, KS, PSI, calibração e a métrica de estabilidade da competição
  (média do Gini semanal + 88 · min(0, inclinação) − 0,5 · dp dos resíduos).

## Warehouse e extração
- Engine: **Databricks Free Edition**, catálogo único `workspace`, SQL warehouse "Serverless Starter Warehouse".
- CLI só dentro da extensão do VS Code (`~/.vscode/extensions/databricks.databricks-*/bin/databricks.exe`), perfil `DEFAULT`.
- Extração para o notebook: `from v3.lib.extracao import extrai` (SQL Statements API, resultado em Arrow → Polars).
  Só `SELECT` + filtro; a lógica fica em Polars.
- **Cota do Free Edition:** quando estoura, o Databricks devolve "Triggering new runs … is currently disabled temporarily"
  e o warehouse não liga ("Cannot create the resource"). Não é erro de código: esperar a liberação.

## Tabelas centrais (produzidas pela V2)
| tabela | grão | partição | observação |
|---|---|---|---|
| `workspace.tcc_silver.spine` | 1 linha por `case_id` | `particao` (DES/OOS/OOT), `periodo` (DEV/OOT_A/OOT_B), `MONTH`, `WEEK_NUM` | população e target; partição por `xxhash64(case_id)` |
| `workspace.tcc_gold.base_features` | 1 linha por `case_id` | idem | 1.232 colunas de feature: 1.217 point-in-time de 15 conjuntos (prefixos `st__`, `pe__`, `ba__`, `ap__`, `fac__`…) + 15 flags `tem__<conjunto>` |
| `workspace.tcc_gold.dados_com_score` | 1 linha por `case_id` | idem | PD dos 6 modelos da V2 (`pd_*`), `score_scorecard`, `faixa_scorecard` |
| `workspace.tcc_ml.funil_selecao` | 1 linha por feature | — | etapa e motivo de saída no funil da V2 |
| `workspace.tcc_ml.binning_regras` | 1 linha por feature binada | — | bins, WoE, contagens, IV, PSI (250 variáveis) |

Partição (`particao`): DES = 70% de 2019, OOS = 30% de 2019, OOT = 2020 inteiro. O OOT se divide em dois blocos pela
coluna `periodo`: OOT_A = jan–mar/2020 e OOT_B = abr–out/2020 (em 2019 `periodo` = DEV).

## Sentinelas e armadilhas conhecidas
- `a55475b1` = categoria "desconhecido"; datas 1900-01-01 e 2098 são sentinela.
- Datas de consulta (`recorddate_4527225D`, `responsedate_*`, `assignmentdate_4527235D`) ficam 0 a +14 dias depois de
  `date_decision`: metadado, não evento (a V2 já as excluiu).
- `credit_bureau_a_1` mistura contrato ativo e encerrado; o dicionário do Kaggle descreve 181D/739D ao contrário.
- Valores em cirílico em `credit_bureau_b_1.periodicityofpmts_997L`.
- Fontes fiscais mudam no tempo: `fiscal_ac` despenca no OOT_B (CSI 2,78).
- OOT_A é o período mais arriscado (4,41% de maus) e OOT_B o mais benigno (2,19%): a ordenação se mantém, o nível não.
- Leituras para o driver sempre ordenadas por `case_id`; amostras por hash do `case_id`, nunca `sample(seed)`
  (o particionamento do serverless muda entre execuções).

## Código e convenções
- Repositório: `juli4n03/tgb-risco-credito` (privado). V2 em `v2/` (bundle Databricks), V3 em `v3/`.
- Notebooks da V3: `v3/notebooks/AAAAMMDD_nome.ipynb`, kernel `data-science`, template da skill `estilo-analise`,
  entregues sem output e aprovados no `check_nb`.
- Documentação de cada fase: relatório HTML, grafo HTML e `.excalidraw`, depois merge na `main`.

## Proibições específicas
- Nada de escrita nos schemas da V2 (`tcc_bronze` … `tcc_relatorios`): a V3 escreve só em `workspace.tcc_v3`.
- Dados nunca entram no git (`v3/dados/` está no `.gitignore`).
