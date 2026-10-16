# Databricks notebook source
# MAGIC %md
# MAGIC # 01 — Ingestão de uma fonte (Volume → bronze)
# MAGIC
# MAGIC Roda uma vez por fonte, dentro do `for_each` do Job (parâmetro `fonte`).
# MAGIC
# MAGIC | Antes (V1 / etapa 01 da V2) | Agora |
# MAGIC |---|---|
# MAGIC | Cada notebook lia o parquet cru do Volume | Uma tabela **gerenciada** no Unity Catalog por fonte |
# MAGIC | Datas como `string` (cast implícito, "funcionava por acidente") | Colunas `*D` e `date_decision` convertidas para `DATE` uma vez, aqui |
# MAGIC | Significado das colunas só no CSV do Kaggle | Descrição do `feature_definitions.csv` gravada como **comentário de coluna** |
# MAGIC | — | `CLUSTER BY (case_id)` (liquid clustering) nas tabelas grandes |
# MAGIC
# MAGIC Nenhum filtro, agregação ou renomeação: a bronze é a fonte do Kaggle com tipos corretos.
# MAGIC A conferência (contagens e datas não convertidas) fica na task `validar_bronze`.

# COMMAND ----------

from pyspark.sql import functions as F

import tcc_config as cfg

dbutils.widgets.text("catalogo", cfg.CATALOGO)
dbutils.widgets.text("prefixo_schema", cfg.PREFIXO_SCHEMA)
dbutils.widgets.text("fonte", "deposit_1")

catalogo = dbutils.widgets.get("catalogo")
prefixo = dbutils.widgets.get("prefixo_schema")
fonte = dbutils.widgets.get("fonte")

if fonte not in cfg.FONTES:
    raise ValueError(f"Fonte desconhecida: {fonte}")

origem = cfg.origem(fonte)
destino = cfg.tabela("bronze", fonte, catalogo, prefixo)
print(f"{origem}  ->  {destino}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Tipos e comentários
# MAGIC
# MAGIC `try_cast` em vez de `to_date`: com ANSI ligado (padrão no serverless), `to_date` derruba o
# MAGIC job na primeira string inválida. Com `try_cast`, a string inválida vira nulo e a
# MAGIC `validar_bronze` conta quantas foram perdidas (o esperado é zero).
# MAGIC
# MAGIC O comentário vai como metadado da coluna no próprio `select`: o Delta grava o metadado
# MAGIC `comment` no schema e o Unity Catalog o mostra como comentário, sem um `ALTER` por coluna.

# COMMAND ----------

df = spark.read.parquet(origem)
dicionario = cfg.carregar_dicionario()

colunas = []
convertidas, comentadas = [], 0
for nome, tipo in df.dtypes:
    alvo = cfg.tipo_alvo(nome, tipo)
    coluna = F.col(f"`{nome}`") if alvo is None else F.expr(f"try_cast(`{nome}` AS {alvo})")
    if alvo is not None:
        convertidas.append(nome)

    descricao = dicionario.get(nome)
    if descricao:
        comentadas += 1
        colunas.append(coluna.alias(nome, metadata={"comment": descricao}))
    else:
        colunas.append(coluna.alias(nome))

bronze = df.select(*colunas)

print(f"colunas: {len(df.columns)} | convertidas para date: {len(convertidas)} | com comentário: {comentadas}")
if convertidas:
    print("  ", convertidas)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Gravação
# MAGIC
# MAGIC `overwrite` + `overwriteSchema`: a task é idempotente, pode ser reexecutada sem apagar nada à mão.
# MAGIC O histórico fica no Delta (`DESCRIBE HISTORY`), então uma versão anterior é recuperável com
# MAGIC `RESTORE TABLE ... TO VERSION AS OF n`.

# COMMAND ----------

escrita = bronze.write.format("delta").mode("overwrite").option("overwriteSchema", "true")
if cfg.FONTES[fonte]["cluster"]:
    escrita = escrita.clusterBy("case_id")
escrita.saveAsTable(destino)

spark.sql(
    f"COMMENT ON TABLE {destino} IS "
    f"'Bronze TCC V2: {fonte} do Kaggle Home Credit (arquivos {cfg.FONTES[fonte]['arquivos']}), "
    f"colunas de data convertidas para DATE'"
)

# COMMAND ----------

linhas = spark.table(destino).count()
print(f"gravado: {destino} ({linhas:,} linhas)")
dbutils.jobs.taskValues.set(key="linhas", value=linhas)
