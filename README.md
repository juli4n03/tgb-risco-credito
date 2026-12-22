# TGB — Behaviour Scoring em Big Data (risco de crédito)

Trabalho de graduação em Estatística (UFSCar): *"Análise Comportamental de Clientes usando Big Data: Aplicação de
Modelos de Regressão Logística"*, sobre a base pública **Home Credit – Credit Risk Model Stability** (Kaggle).
Este repositório reúne as três versões do projeto, cada uma numa pasta, com o histórico de commits preservado.

| Versão | Pasta | Onde roda | O que é | Estado |
|---|---|---|---|---|
| **V1** | [`v1/`](v1) | PySpark local (Windows) | Pipeline original do TCC: engenharia, amostra, features, binning, logística | Congelada. Diagnóstico de 72 problemas em [`v1/TCC_Recomendacoes_Melhorias.md`](v1/TCC_Recomendacoes_Melhorias.md) |
| **V2** | [`v2/`](v2) | Databricks (bundle, Jobs serverless, Unity Catalog, MLflow) | Reconstrução sem vazamento: spine por caso, features point-in-time, funil em DES, seis modelos avaliados no holdout de 2020 | Concluída. Comece por [`v2/Projeto_V2/documentacao/fase_4/fase4_relatorio_final.html`](v2/Projeto_V2/documentacao/fase_4/fase4_relatorio_final.html) |
| **V3** | [`v3/`](v3) | local (Polars/pandas) sobre a base da V2 | As skills de data science do kit [`claude-agents`](https://github.com/juli4n03/claude-agents) aplicadas sobre a base da V2: triagem, scorecard de comitê, política em dinheiro | Concluída. Comece por [`v3/documentacao/fase_3_4/v3_relatorio_final.html`](v3/documentacao/fase_3_4/v3_relatorio_final.html) |

## Resultado (holdout fora do tempo, safras de 2020)

| Modelo | Gini | KS |
|---|---|---|
| **V3 · scorecard de comitê (44 variáveis, Yggdrasil)** | **0,623** | **0,477** |
| XGBoost sem restrição | 0,627 | 0,477 |
| LightGBM monotônico | 0,617 | 0,468 |
| XGBoost monotônico (`@challenger`) | 0,617 | 0,469 |
| Scorecard WoE, 25 variáveis (`@champion`) | 0,603 | 0,457 |
| CatBoost | 0,598 | 0,453 |
| EBM | 0,589 | 0,449 |

A V1 reportava AUC de treino 0,624 e KS de teste 0,178, com grão errado e vazamento: não é comparável.

## Como cada pasta roda

- **V1:** `v1/README.md`. Os dados ficam fora do git (`TGB_DATA_DIR` no `.env`, hoje em
  `G:/Meu Drive/Projetos/TCC_Risco_Credito/dados`).
- **V2:** a raiz do bundle é `v2/`. Rode os comandos de lá:
  `cd v2 && databricks bundle deploy -t dev -p DEFAULT && databricks bundle run tcc_v2_ponta_a_ponta -t dev -p DEFAULT`.
  O estado do bundle fica no workspace, então o deploy a partir daqui atualiza os mesmos Jobs.
- **V3:** `v3/README.md`.

## Origem

V1 e V2 foram importadas com `git subtree` a partir de `juli4n03/tcc-risco-credito` e `juli4n03/tcc-risco-credito-v2`,
que continuam existindo sem alteração. O relatório corporativo de terceiro que a V1 usava como modelo de formato foi
removido de todo o histórico (22/12/2026); o diagnóstico ENG-31 da V1 registra o motivo.
