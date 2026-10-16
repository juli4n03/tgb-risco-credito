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
```
