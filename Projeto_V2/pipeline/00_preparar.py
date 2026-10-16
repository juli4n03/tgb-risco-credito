# Databricks notebook source
# MAGIC %md
# MAGIC # 00 — Preparar
# MAGIC
# MAGIC Primeira task do Job da Fase 1.
# MAGIC
# MAGIC 1. Cria os schemas das camadas (`workspace.tcc_bronze`, `tcc_silver`, `tcc_gold`, `tcc_ml`,
# MAGIC    `tcc_relatorios`). Na Free Edition não dá para criar catálogo, então a camada vira prefixo
# MAGIC    de schema.
# MAGIC 2. Resolve o parâmetro `fontes` e publica a lista como *task value*. A task `ingestao`
# MAGIC    (um `for_each`) lê essa lista e roda uma iteração por fonte, em paralelo.
# MAGIC
# MAGIC Assim a lista de fontes tem uma única fonte da verdade: `tcc_config.FONTES`.

# COMMAND ----------

import tcc_config as cfg

dbutils.widgets.text("catalogo", cfg.CATALOGO)
dbutils.widgets.text("prefixo_schema", cfg.PREFIXO_SCHEMA)
dbutils.widgets.text("fontes", "todas")

catalogo = dbutils.widgets.get("catalogo")
prefixo = dbutils.widgets.get("prefixo_schema")
fontes = cfg.resolver_fontes(dbutils.widgets.get("fontes"))

# COMMAND ----------

DESCRICOES = {
    "bronze": "TCC V2 - fontes do Kaggle Home Credit, uma tabela por fonte, datas como DATE",
    "silver": "TCC V2 - spine (1 linha por case_id) e features point-in-time por fonte",
    "gold": "TCC V2 - base de modelagem, WoE e escores",
    "ml": "TCC V2 - regras de binning, contrato de features e modelos",
    "relatorios": "TCC V2 - tabelas que alimentam o texto do TCC e o dashboard",
}

for camada in cfg.CAMADAS:
    nome = cfg.schema(camada, catalogo, prefixo)
    spark.sql(f"CREATE SCHEMA IF NOT EXISTS {nome} COMMENT '{DESCRICOES[camada]}'")
    print(f"schema ok: {nome}")

# COMMAND ----------

# A lista vai como lista (não como texto JSON): o for_each recebe o valor serializado
# como array em `{{tasks.preparar.values.fontes}}`.
print(f"{len(fontes)} fontes: {fontes}")
dbutils.jobs.taskValues.set(key="fontes", value=fontes)
