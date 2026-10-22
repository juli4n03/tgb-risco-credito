# V3 — as skills de data science aplicadas ao TCC

A V3 parte da base de modelagem da V2 (`workspace.tcc_gold.base_features`: 1.526.659 casos, 1.217 features point-in-time + 15 flags de presença,
partição DES/OOS/OOT por hash, com o OOT de 2020 dividido em OOT_A e OOT_B pela coluna `periodo`) e aplica, uma a uma, as skills do kit
[`claude-agents`](https://github.com/juli4n03/claude-agents). A pergunta é a mesma da V2 (qual modelo de PD e com que
evidência), mais uma que a V2 não respondeu: **qual corte de política o modelo sustenta e quanto ele vale em dinheiro**.

## Skills e onde cada uma entra

| Skill / agente do kit | Fase | Papel na V3 |
|---|---|---|
| `setup-empresa` | 3.0 | Contexto do projeto em [`contexto/`](contexto): fontes, sentinelas, grão, premissas econômicas |
| `estilo-analise` | todas | Notebooks com o template de 5 células, Polars lazy, joins com `validate=`, asserts, entregues sem output |
| agente `dados` | 3.1 | Perfil de grão, escala e sentinelas da base antes da triagem |
| `data-profiler` | 3.1 | Triagem na base inteira (Spark no Databricks): perfil, IV/KS/PSI por safra, suspeita de vazamento, redundância, VIF |
| `data-science` (Yggdrasil) | 3.2 | Seleção, scorecard WoE e boostings monotônicos com tuning por safra, ratings, backtest, calibração, motivos, exportação em SQL/PySpark |
| `analise-credito` + `credit_analytics` | 3.3 | Perda esperada em valor, margem por contrato em NPV, corte por rating e swap entre políticas (V2 × V3) |
| agente `revisor` + `check_nb` | 3.4 | Revisão de correção com contexto limpo e checklist de notebook antes da entrega |

## Contrato das amostras (o mesmo da V2, para comparar)

| Amostra da skill | Partição da V2 | Papel |
|---|---|---|
| `DES` | DES (70% de 2019) | treino e cortes de binning |
| `OOT` (validação) | OOS (30% de 2019) | tuning, fusão de ratings |
| `HOLDOUT` | OOT (2020: OOT_A + OOT_B) | teste final, fora do `ModelSegmenter` |

A validação da skill se chama "OOT", mas aqui ela é do mesmo período do treino: a V2 reservou 2020 inteiro como
holdout, e usar parte dele para tuning quebraria a comparação. A consequência fica declarada nos relatórios.

## Fases

Cada fase termina com relatório descritivo, grafo HTML e `.excalidraw` em `documentacao/fase_3_N/`, e merge na `main`.

| Fase | Conteúdo | Estado |
|---|---|---|
| 3.0 | Contexto, ambiente e plano | concluída: [`documentacao/fase_3_0/fase_3_0_relatorio.html`](documentacao/fase_3_0/fase_3_0_relatorio.html) |
| 3.1 | Triagem com o `data-profiler` | código pronto (`pipeline/31_triagem.py`, Job `tgb_v3_31_triagem`); aguardando a cota do Free Edition |
| 3.2 | Modelagem com o Yggdrasil | — |
| 3.3 | Economia de crédito e política | — |
| 3.4 | Revisão e relatório final V1 × V2 × V3 | — |

## Estrutura

| Pasta | Conteúdo |
|---|---|
| [`contexto/`](contexto) | `empresa.md` e `credito.md`: o contexto que as skills leem (fontes, sentinelas, premissas) |
| [`lib/`](lib) | `extracao.py` (`extrai()`: SQL do Databricks → Polars via Arrow) e `kit.py` (clone e versões do kit) |
| [`pipeline/`](pipeline) + [`resources/`](resources) | notebooks e Jobs do Databricks (bundle `tgb_v3` em [`databricks.yml`](databricks.yml)) |
| `notebooks/` | notebooks locais no padrão da `estilo-analise` (a partir da 3.1) |
| [`documentacao/`](documentacao) | relatório, grafo e `.excalidraw` de cada fase, e os geradores em `_gerador/` |
| `dados/` | extrações e amostras locais (fora do git) |

## Como rodar

```bash
# ambiente: venv da skill data-science (Yggdrasil 0.0.22, data_profiler, credit_analytics, kernel "data-science")
~/.claude-local/venvs/data-science/Scripts/python -c "import sys; sys.path.insert(0, '.'); from v3.lib import kit; print(kit.confere())"

# Databricks (a partir de v3/)
cd v3 && databricks bundle deploy -t dev -p DEFAULT && databricks bundle run tgb_v3_triagem -t dev -p DEFAULT

# documentação da fase 3.0
~/.claude-local/venvs/data-science/Scripts/python v3/documentacao/_gerador/exportar_fase_3_0.py
~/.claude-local/venvs/data-science/Scripts/python v3/documentacao/_gerador/ensaio_profiler_3_0.py
py -3.13 v3/documentacao/_gerador/gerar_fase_3_0.py
```
