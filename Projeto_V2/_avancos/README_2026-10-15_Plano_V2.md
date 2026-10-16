# Sessão de 15/10/2026 — Diagnóstico da V2 e plano até a entrega

Complementa [`README.md`](README.md) (refatoração da etapa 01) e
[`README_2026-09-09.md`](README_2026-09-09.md) (execução da etapa 01). Este documento cruza o que
já existe no workspace com o catálogo de 72 problemas de
[`TCC_Recomendacoes_Melhorias.md`](https://github.com/juli4n03/tcc-risco-credito/blob/main/TCC_Recomendacoes_Melhorias.md)
(IDs `ENG-xx` / `DS-xx`) e define o caminho até a entrega.

Tudo o que está marcado como **medido** foi consultado no workspace nesta sessão (SQL warehouse
`Serverless Starter Warehouse`, somente leitura). Nada foi gravado nem sobrescrito.

---

## 1. Onde o projeto está

### 1.1 Etapa 01 concluída: 16/16 tabelas com SUCCESS

As duas execuções que ficaram pendentes em 09/09 terminaram bem:

| Run | Resultado | Tempo | Linhas = `case_id` distintos (medido) |
|---|---|---|---|
| `etapa01-credit_bureau_a_1` | SUCCESS | 154,5 min | 1.386.273 = 1.386.273 |
| `etapa01-credit_bureau_a_2` | SUCCESS | 7,1 min | 1.385.288 = 1.385.288 |

Com isso, `train_processed/` tem as 16 tabelas no grão certo (uma linha por `case_id`).

### 1.2 Vazamento temporal: ainda presente na V2 (DS-02)

Na lib, **só as janelas** filtram `data_ancora <= date_decision` (`00_Lib_Agregacoes.py:392-396`).
As agregações de "histórico completo" (`construir_expressoes`, linhas 377-385) e as colunas `_current`
(linhas 527-535) usam **todos** os registros, inclusive os posteriores à decisão.

Percentual de registros com data do evento **posterior** à `date_decision` (medido):

| Fonte | Âncora | Registros | % pós-decisão | % âncora nula |
|---|---|---|---|---|
| `tax_registry_a` | `recorddate_4527225D` | 3.275.770 | **100,00** | 0,00 |
| `tax_registry_c` | `processingdate_168D` | 3.343.800 | **21,72** | 0,00 |
| `tax_registry_b` | `deductiondate_4917603D` | 1.107.933 | **7,28** | 0,00 |
| `applprev_1` | `creationdate_885D` | 6.525.979 | 2,15 | 0,00 |
| `credit_bureau_b_1` | `contractdate_551D` | 85.791 | 0,86 | 4,54 |
| `credit_bureau_b_2` | `pmts_date_1107D` | 1.286.755 | 0,65 | 0,00 |
| `credit_bureau_a_1` | `dateofcredstart_181D` | 15.940.537 | 0,02 | **57,64** |
| `deposit_1` | `openingdate_313D` | 145.086 | 0,00 | 0,00 |
| `debitcard_1` | `openingdate_857D` | 157.302 | 0,00 | 8,08 |

**`tax_registry_a` merece atenção à parte:** `recorddate` cai sempre de **3 a 14 dias depois** da
decisão (percentis 0/1/50/99/100% = 3/12/14/14/14 dias). Ela não marca um evento: é a data do registro
da consulta, um artefato do deslocamento de datas da base (dúvida 13 do documento de recomendações).
Consequências:

- As **24 colunas de janela** de `Tax_Registry_A_agg` estão vazias em todos os casos
  (`total_registros_6M > 0` em 0 casos). Para comparação, `tax_registry_c` tem janela preenchida em
  403.018 casos.
- A âncora da `tax_registry_a` deve ser **`None`** (sem janelas), ou então a regra point-in-time deve
  aceitar uma tolerância explícita. O que **não** pode é usá-la como data de evento.

`credit_bureau_a_1` tem 57,6% de âncora nula (`dateofcredstart_181D`): são os contratos encerrados,
que usam outras colunas de data. Esses registros nunca entram nas janelas. Vale testar uma âncora
coalescida (por exemplo, `coalesce(dateofcredstart_181D, <data do contrato encerrado>)`) depois de
conferir no `feature_definitions.csv` (dúvida 17).

**Correção proposta na lib:** filtrar uma vez, antes do `groupBy`, para que histórico, janelas e
`_current` vejam só o passado:

```python
# em agregar_nivel_1 / agregar_nivel_2, logo depois do join com a base
if tem_referencia:
    df = df.filter(F.col(data_ancora).isNull() | (F.col(data_ancora) < F.col("date_decision")))
```

`<` ou `<=` (evento no próprio dia da decisão) é decisão metodológica: registre-a no texto.

### 1.3 Etapas 02–06_01: revisão do código

| Etapa | Situação | Problemas principais |
|---|---|---|
| 02 Left Join | Completa (grava `tab_join_1..12`) | Os pares `_1`/`_2` são juntados **entre si** antes da base, então a tabela da esquerda vira a espinha: perde as features `_2` de quem só está na `_2`. `CB_A_2 ⟕ CB_A_1` está invertido (linhas 141, 174, 208, 242). Não há assert de contagem nem de unicidade. 12 joins com escrita e releitura (ENG-20). |
| 03 Engineer Analyst | Só perfil, não grava nada | `variavel_eleita` é calculada e não aplicada. O perfil roda na base inteira. O critério CV > 0,1 falha com média negativa. |
| 04 Tabela Final | Completa (grava `Data_Train_Final`) | `class_weight` é calculado na base inteira, OOT incluído. Nenhuma coluna é filtrada. `orderBy(rand())` na base toda. `select` gigante com `percentile_approx` × milhares de colunas. |
| 06_01 Reg. Logística | **Quebrada e incompleta** | Sem split: binning ajustado em amostra da base inteira (DS-03). `WEEK_NUM` vira feature categórica (a regex casa o "M" final). A regex não reconhece `diff_*`, `total_registros*` nem `*_amplitude_max_hist` da nova lib. `import optbinning` vem antes do `pip install`. NameError na linha 507. Sem WoE, IV ou modelo. |
| Todas | — | `SparkSession.builder` com configs locais (`driver.host`, `driver.port`, memória). No serverless basta usar o `spark` já existente (ENG-10). |

### 1.4 Ambiente

- **Workspace**: catálogo único `workspace`, schema `00_dados`, Volume `v2_projeto`,
  `Serverless Starter Warehouse`. O perfil é de **Free Edition**: não dá para criar catálogo novo, então
  os schemas recebem prefixo (seção 5.2 do documento de recomendações).
- **Autenticação**: perfil `DEFAULT` válido.
- **`.venv` quebrado**: aponta para `AppData/Roaming/uv/python/cpython-3.12-…`, que **não existe mais**.
  Só há Python 3.13 instalado (`py -0p`). O `databricks-connect~=18.0` com serverless v5 pede
  **Python 3.12**. Correção: instalar o Python 3.12 do python.org (instalador assinado, não deve ser
  barrado pelo WDAC) e recriar o venv com
  `py -3.12 -m venv .venv` + `uv pip install --python .venv/Scripts/python.exe -r requirements.lock.txt`.
- **CLI no Git Bash**: use `MSYS_NO_PATHCONV=1` antes de `databricks api ...`. Sem isso, o Git Bash
  converte `/api/2.0/...` em caminho do Windows e o CLI responde `Not Found`.
- A pasta `Databricks/` **não é repositório git**. O código da V2 só existe aqui e no workspace.

---

## 2. Decisões a tomar antes de seguir

| # | Decisão | Recomendação |
|---|---|---|
| 1 | Desenho de validação | **Desenho A**: desenvolvimento 2019-01..12 (DES/OOS 70/30 por hash de `case_id`, estratificado por MONTH × target); OOT 2020-01..10, reportado em dois blocos (2020-01..03 e 2020-04..10). |
| 2 | Evento no dia da decisão | `<` estrito (conservador). |
| 3 | Features `num_letras` | A V1 tirou delas o maior IV, mas o comprimento de um código categórico não tem interpretação (DS-12). Sugestão: **mantê-las só no XGBoost** e excluí-las do scorecard, deixando a decisão escrita no texto. |
| 4 | Organização do código | Transformar a pasta em repositório git (ou trazer a V2 para dentro do `tcc-risco-credito`, na pasta `v2/`) e usar **Git folders** no workspace. Hoje a sincronização local ↔ workspace é manual. |
| 5 | Nomes no Unity Catalog | `workspace.tcc_bronze`, `workspace.tcc_silver`, `workspace.tcc_gold`, `workspace.tcc_ml`, `workspace.tcc_relatorios`, como **tabelas gerenciadas**, e não Delta por caminho no Volume. |

### 2.1 Decisões já tomadas (15/10/2026)

**Forma de trabalho: local (VS Code + extensão do Databricks + Claude Code).**

| Onde | O quê |
|---|---|
| Local, versionado em git | Lib, notebooks em formato fonte (`.py`), `databricks.yml` + `resources/*.job.yml`, testes |
| Databricks Connect (serverless) | Desenvolvimento e testes rápidos com **amostra por hash** |
| Jobs serverless (`databricks bundle deploy` / `bundle run`) | Etapas pesadas: ingestão, features, binning, treino |
| Interface do workspace | Acompanhar runs, MLflow, dashboard, exploração livre; Git folder com o mesmo repositório |
| Claude Code | Edita o código, valida tabelas via CLI (`databricks api post /api/2.0/sql/statements`, perfil `DEFAULT`) e dispara os Jobs |

- Com o Databricks Connect, **só as operações de DataFrame Spark rodam no Databricks**. pandas,
  Polars, optbinning e XGBoost rodam **na máquina local**. Por isso, tudo o que traz dados para o
  driver (seção abaixo) roda como Job, e não pelo Connect.
- Pré-requisito: o `.venv` com **Python 3.12** (seção 1.4). `databricks-connect~=18.0` não funciona
  com o 3.13 instalado hoje.
- O MCP SQL gerenciado do workspace também responde (`/api/2.0/mcp/sql`, testado), mas é
  **opcional** nesta opção: o CLI já cobre as consultas.

**`toPandas()` → Polars.**

- Polars **não** muda o fato de que os dados vão para o driver. Muda só o custo depois que chegam
  (memória colunar, sem cópia via Arrow, operações mais rápidas). A regra continua sendo **reduzir no
  Spark antes**: selecionar colunas, filtrar DES, amostrar por hash e agregar.
- Padrão de conversão (PySpark 4, serverless):
  `pl.from_arrow(sdf.select(colunas).toArrow())`. **Não** usar `pl.from_pandas(sdf.toPandas())`:
  isso passa pelo pandas e perde o ganho.
- optbinning, statsmodels e XGBoost recebem **numpy**: `df_pl[col].to_numpy()` faz a ponte.
- Instalar com `%pip install polars==<versão>` no topo do notebook (ou nas dependências do ambiente do
  Job), com a versão fixada.
- Onde se aplica hoje: só os 3 `toPandas()` do `06_01` (linhas 430, 477, 507), que será reescrito
  na Fase 3. Os `collect()[0]` da lib e do `04` trazem uma linha agregada e ficam como estão.

---

## 3. Arquitetura-alvo da V2 (adaptada ao workspace)

```
Volume 00_dados.v2_projeto (parquet do Kaggle)
  └─► tcc_bronze.<fonte>                tabelas gerenciadas, datas como DATE, comentários do feature_definitions.csv
        └─► tcc_silver.spine            1 linha por case_id: date_decision, MONTH, WEEK_NUM, target, particao
        └─► tcc_silver.features_<fonte> lib 00_Lib_Agregacoes, point-in-time, 1 linha por case_id
              └─► tcc_gold.base_features    join único LEFT a partir da spine, assert = 1.526.659
                    └─► tcc_ml.regras_binning   fit SÓ em DES (optbinning, auto_asc_desc)
                    └─► tcc_gold.base_woe       um select aplica as regras
                          └─► MLflow + UC:  pd_scorecard @champion  |  pd_xgboost @challenger
                                └─► tcc_gold.dados_com_score ─► tcc_relatorios.* ─► Dashboard AI/BI
Orquestração: um Lakeflow Job definido em bundle (databricks.yml + resources/*.job.yml)
```

---

## 4. Roteiro com checklist

A coluna "Databricks" indica o recurso da plataforma que cada fase exercita.

### Fase 1 — Fundação (bronze + spine)

| ✓ | Tarefa | IDs | Databricks |
|---|---|---|---|
| [~] | Corrigir o `.venv` (Python 3.12) e pôr a pasta em git — **git feito**; `.venv` pendente | ENG-09 | Databricks Connect, Git folders |
| [x] | Criar os schemas `tcc_*` | — | Unity Catalog |
| [x] | Ingestão: Volume → `tcc_bronze.*`, datas DATE, `CLUSTER BY (case_id)` nas grandes, contagens validadas | ENG-12, 13, 24 | Delta, liquid clustering, comentários de coluna |
| [x] | Spine + partição por `xxhash64` (desenho A), volumetria por partição × safra em `tcc_relatorios` | DS-04, 05, ENG-30 | Delta, SQL |
| [x] | Bundle com o Job `preparar` → `ingestao` (for_each) → `validar_bronze` → `spine` | ENG-01 | DABs, Lakeflow Jobs |

**Fase 1 executada em 15/10/2026** (`Projeto_V2/pipeline/`, Job `tcc_v2_fase1`, 13 min de ponta a ponta,
serverless):

- 17 tabelas em `workspace.tcc_bronze`, todas com linhas = origem e 0 datas perdidas no cast. A maior,
  `credit_bureau_a_2`, tem 188.298.452 linhas. A etapa de ingestão (17 fontes, 4 em paralelo) levou
  11,7 min.
- Conferência gravada em `tcc_relatorios.inventario_bronze`.
- `tcc_silver.spine`: 1.526.659 casos, 47.994 maus.

| Partição | Período | Casos | Maus | Taxa |
|---|---|---|---|---|
| DES | 2019 | 749.528 | 23.130 | 3,09% |
| OOS | 2019 | 321.234 | 9.918 | 3,09% |
| OOT | OOT_A 2020-01..03 | 222.681 | 9.829 | 4,41% |
| OOT | OOT_B 2020-04..10 | 233.216 | 5.117 | 2,19% |

### Fase 2 — Features point-in-time (aproveita a etapa 01)

| ✓ | Tarefa | IDs | Databricks |
|---|---|---|---|
| [ ] | Lib: ler de `tcc_bronze` e da spine (`date_decision`), gravar em `tcc_silver.features_<fonte>` | ENG-10 | UC |
| [ ] | Lib: **filtro point-in-time antes do `groupBy`** (seção 1.2); `tax_registry_a` sem âncora; revisar a âncora de `credit_bureau_a_1` | DS-02, 13, 14 | — |
| [ ] | Lib: `max_by` no lugar de `F.mode` com empate (determinismo); `current` = registro mais recente **antes** da decisão | DS-17 | — |
| [ ] | Lib: `credit_bureau_a_2` com âncora `pmts_year/month` (dúvida 17), para ganhar janelas | DS-18 | — |
| [ ] | Teste point-in-time: nenhuma feature usa evento com data ≥ `date_decision` | ENG-07 | Job de validação |
| [ ] | `for_each_task` no Job: uma iteração por fonte, em paralelo | ENG-15 | Lakeflow Jobs |
| [ ] | `03_base`: join único LEFT a partir da spine, um por tabela (corrige os pares `_1`/`_2` da etapa 02), assert de 1.526.659 linhas únicas | ENG-03, DS-01, 15 | — |
| [ ] | Cobertura por safra (% não nulo por MONTH) em `tcc_relatorios.cobertura_safra` | DS-06 | AI/BI dashboard |

### Fase 3 — Modelagem (substitui 03/04/06_01)

| ✓ | Tarefa | IDs | Databricks |
|---|---|---|---|
| [ ] | Filtros não supervisionados **em DES**: cobertura, variância, cobertura estável entre safras | DS-03, 20 | — |
| [ ] | Classificar as colunas por **dtype**, não por regex; excluir `WEEK_NUM`, `MONTH`, `target`, `particao` | ENG-22 | — |
| [ ] | Binning **só em DES** com `monotonic_trend="auto_asc_desc"`, regras em JSON/Delta, `base_woe` via `select` | DS-07, 22, 35, ENG-21 | `applyInPandas` para paralelizar o optbinning |
| [ ] | Funil: IV → PSI DES×OOT → correlação entre WoE → stepwise/VIF, cada passo gravado | DS-08, 09, 11, 25 | — |
| [ ] | Logística sobre WoE (`statsmodels`), registrada como `@champion` | DS-10, 30, ENG-26 | **MLflow + UC Model Registry** |
| [ ] | XGBoost desafiante: mesmas partições, early stopping na OOS, Optuna | DS-28, 29 | MLflow autolog, `@challenger` |
| [ ] | Avaliação: AUC/Gini/KS por partição, MONTH e WEEK_NUM; métrica de estabilidade da competição; PSI/CSI; IC por bootstrap | DS-04, 26 | MLflow, `tcc_relatorios` |
| [ ] | Calibração e escala de score com faixas definidas em DES | DS-27 | — |

### Fase 4 — Entrega

| ✓ | Tarefa | Databricks |
|---|---|---|
| [ ] | Task `relatorios` gerando as tabelas e figuras do TCC | Jobs |
| [ ] | Dashboard de estabilidade (Gini por semana, PSI) | AI/BI dashboard |
| [ ] | README da V2 a partir do DAG do Job; comparação V1 × V2 | — |

**Referência de sucesso:** a V1 registrou AUC de treino 0,624 e KS de teste 17,83%, mas com grão
errado e vazamento, então **não é comparável**. Espere métricas mais baixas depois de remover o vazamento
e mais altas com a entrada das fontes de bureau. O que vale para a banca é a OOT.

---

## 5. Próximo passo concreto

1. Instalar o Python 3.12 e recriar o `.venv` (seção 1.4).
2. `git init` na pasta (ou mover para o repositório do TCC).
3. Fase 1: notebooks `00_ingestao` e `01_spine` + bundle com o Job de duas tasks.
4. Depois, aplicar o filtro point-in-time na lib e reprocessar a etapa 01 já lendo de `tcc_bronze`.
   A `credit_bureau_a_1` (154 min) fica por último.
