# Pipeline da V2

Código da V2 organizado como um **Job do Databricks definido em bundle**
([`databricks.yml`](../../databricks.yml) + [`resources/`](../../resources)). Substitui, fase a fase,
os notebooks numerados de `Projeto_V2/01_…` a `06_01_…`, que ficam como referência.

## Fase 1: bronze e spine

```
00_preparar ──► ingestao (for_each, 4 em paralelo) ──► 02_validar_bronze ──► 03_spine ──► 04_perfil_bronze
                └─ 01_ingestao_fonte × 17 fontes
```

Documentação da fase em [`../documentacao/fase_1/`](../documentacao/fase_1): relatório descritivo
(`fase1_relatorio.html`), grafo interativo (`fase1_grafo.html`) e o mesmo grafo para o Excalidraw
(`fase1_grafo.excalidraw`).

| Notebook | Lê | Grava |
|---|---|---|
| `00_preparar` | `tcc_config.FONTES` | schemas `workspace.tcc_{bronze,silver,gold,ml,relatorios}`; task value `fontes` |
| `01_ingestao_fonte` | Volume `00_dados/v2_projeto/parquet_files/train` | `tcc_bronze.<fonte>` (datas `DATE`, comentários de coluna, `CLUSTER BY case_id` nas grandes) |
| `02_validar_bronze` | parquet de origem + `tcc_bronze.*` | `tcc_relatorios.inventario_bronze` |
| `03_spine` | `tcc_bronze.train_base` | `tcc_silver.spine`, `tcc_relatorios.volumetria_particao` |
| `04_perfil_bronze` | `tcc_bronze.*`, `tcc_silver.spine` | `tcc_relatorios.perfil_{fontes,colunas,categorias,datas_decisao}`, `cobertura_fonte_safra` |

`tcc_config.py` é Python puro: fontes, nomes no Unity Catalog, regra de tipos e períodos da
partição ficam só nele. Os testes em [`tests/`](../../tests) rodam sem Spark.

## Fase 2: features point-in-time

```
05_contrato_features ──► pipeline tcc_v2_fase2_features ──► 06_validar_features ──► 07_perfil_features
                          (fase2_pipeline/features.py + features_lib.py)
```

| Arquivo | Papel |
|---|---|
| `05_contrato_features` | decisão por coluna da bronze, calculada só em DES → `tcc_ml.contrato_colunas` |
| `fase2_pipeline/features.py` | pipeline declarativo: 15 materialized views `tcc_silver.features_*`, `tcc_gold.base_features`, `tcc_ml.dicionario_features` |
| `features_lib.py` | motor: limpeza (sentinelas, datas de consulta), âncora e corte temporal, agregações e janelas de 3/6/12 meses |
| `06_validar_features` | grão, corte temporal (`dias_desde` ≥ 1), janelas encaixadas → `tcc_relatorios.validacao_features` |
| `07_perfil_features` | perfil de todas as features e cobertura por período → `perfil_features`, `resumo_conjuntos` |

## Fase 3: modelagem e avaliação

```
08_binning_selecao ──► 09_modelos ──► 11_modelos_adicionais (for_each) ──► 12_juntar_adicionais ──► 10_avaliacao
```

| Notebook | Papel |
|---|---|
| `08_binning_selecao` | funil em DES (cobertura, estabilidade 2019-S1×S2, IV por decis, optbinning, PSI) → `tcc_ml.binning_regras`, `funil_selecao`, `tcc_gold.base_woe` |
| `09_modelos` | correlação de WoE, logística com eliminação para trás, XGBoost com e sem monotonicidade + Optuna, MLflow + Unity Catalog (`pd_scorecard@champion`, `pd_xgboost_mono@challenger`, `pd_xgboost@sem_restricao`) → `tcc_gold.dados_com_score` |
| `11_modelos_adicionais` | uma iteração do `for_each` por modelo (widget `modelo`): LightGBM monotônico (Optuna), CatBoost (categóricas cruas, parâmetros fixos), EBM (sem interações); `@candidato` → `tcc_gold.pd_adicional_*` |
| `12_juntar_adicionais` | junta as PDs dos adicionais em `dados_com_score` e consolida a importância (`run_if: ALL_DONE`) |
| `10_avaliacao` | AUC/Gini/KS com IC, estabilidade da competição, PSI/CSI, calibração, escala e faixas A–J, checagens → `tcc_relatorios.*` |
| `tcc_metricas.py` | métricas com as definições do `credit-analytics` (testadas contra o sklearn em `tests/test_tcc_metricas.py`) |

## Fase 4: entrega

`tcc_v2_ponta_a_ponta` encadeia os três Jobs (`run_job_task`); o dashboard AI/BI
([`../dashboard/`](../dashboard)) lê `tcc_relatorios`; o relatório final está em
[`../documentacao/fase_4/`](../documentacao/fase_4).

## Como rodar

Na raiz da pasta `Databricks/` (o CLI vem com a extensão do VS Code):

```powershell
databricks bundle validate --strict -t dev -p DEFAULT
databricks bundle deploy -t dev -p DEFAULT
databricks bundle run tcc_v2_fase1 -t dev -p DEFAULT                                  # todas as fontes
databricks bundle run tcc_v2_fase1 -t dev -p DEFAULT --params fontes=deposit_1,other_1 # só algumas
```

No Git Bash, prefixe com `MSYS_NO_PATHCONV=1` os comandos que recebem caminhos `/api/...`
ou `/Volumes/...`.

O modo `development` prefixa o nome do Job com `[dev <usuário>]` e publica os arquivos em
`/Workspace/Users/<usuário>/.bundle/Projetos/dev/files`.

Testes locais:

```powershell
py -3.12 tests/test_tcc_config.py
py -3.12 tests/test_tcc_metricas.py
```
