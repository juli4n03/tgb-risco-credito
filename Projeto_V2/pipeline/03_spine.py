# Databricks notebook source
# MAGIC %md
# MAGIC # 03 — Spine e partição DES / OOS / OOT
# MAGIC
# MAGIC A spine é a **população do TCC**: uma linha por `case_id`, com a data da decisão, a safra e o
# MAGIC target. Toda feature (Fase 2) e toda base de modelagem (Fase 3) começa com um LEFT JOIN a
# MAGIC partir dela, o que garante o grão por construção (DS-01, ENG-03).
# MAGIC
# MAGIC A partição é definida **aqui, antes de qualquer etapa que olhe o target** (DS-03, DS-04, DS-05):
# MAGIC
# MAGIC | Partição | Regra | Uso |
# MAGIC |---|---|---|
# MAGIC | `DES` | safras 2019, 70% por hash de `case_id` dentro de MONTH × target | ajuste de binning, seleção, modelo |
# MAGIC | `OOS` | safras 2019, os 30% restantes | overfitting (mesmo período) |
# MAGIC | `OOT` | safras 2020 (`periodo` = `OOT_A` 2020-01..03, `OOT_B` 2020-04..10) | estabilidade fora do tempo |
# MAGIC
# MAGIC Determinística: o hash `xxhash64(case_id, semente)` não depende de partições do Spark nem de
# MAGIC `rand()`, então a mesma execução gera sempre a mesma partição (ENG-30). A V1 usava
# MAGIC `randomSplit` por linha e descartava a marcação DES/OOS da etapa 02.

# COMMAND ----------

from pyspark.sql import Window
from pyspark.sql import functions as F

import tcc_config as cfg

dbutils.widgets.text("catalogo", cfg.CATALOGO)
dbutils.widgets.text("prefixo_schema", cfg.PREFIXO_SCHEMA)

catalogo = dbutils.widgets.get("catalogo")
prefixo = dbutils.widgets.get("prefixo_schema")

origem = cfg.tabela("bronze", "train_base", catalogo, prefixo)
destino = cfg.tabela("silver", "spine", catalogo, prefixo)

# COMMAND ----------

base = spark.table(origem).select(
    F.col("case_id"),
    F.col("date_decision"),
    F.col("MONTH").cast("int").alias("MONTH"),
    F.col("WEEK_NUM").cast("int").alias("WEEK_NUM"),
    F.col("target").cast("int").alias("target"),
)

# Posição de cada caso, entre 0 e 1, na ordem do hash, dentro do seu estrato MONTH x target.
estrato = Window.partitionBy("MONTH", "target").orderBy(
    F.xxhash64(F.col("case_id"), F.lit(cfg.SEMENTE_PARTICAO)), F.col("case_id")
)

spine = (
    base
    .withColumn("_pos", F.percent_rank().over(estrato))
    .withColumn(
        "periodo",
        F.when(F.col("MONTH") >= cfg.MES_INICIO_OOT_B, "OOT_B")
         .when(F.col("MONTH") >= cfg.MES_INICIO_OOT, "OOT_A")
         .otherwise("DEV"),
    )
    .withColumn(
        "particao",
        F.when(F.col("MONTH") >= cfg.MES_INICIO_OOT, "OOT")
         .when(F.col("_pos") < cfg.PROPORCAO_DES, "DES")
         .otherwise("OOS"),
    )
    .drop("_pos")
)

COMENTARIOS = {
    "case_id": "Identificador do caso (pedido de crédito); chave de todas as tabelas",
    "date_decision": "Data da decisão de crédito; referência point-in-time das features",
    "MONTH": "Safra (AAAAMM) da decisão",
    "WEEK_NUM": "Semana da decisão (índice da competição); usada só na avaliação de estabilidade",
    "target": "1 = inadimplente (mau), 0 = adimplente",
    "periodo": "DEV (2019), OOT_A (2020-01..03) ou OOT_B (2020-04..10)",
    "particao": "DES (70% de 2019), OOS (30% de 2019) ou OOT (2020); estratificada por MONTH x target",
}
spine = spine.select(*[F.col(c).alias(c, metadata={"comment": COMENTARIOS[c]}) for c in spine.columns])

# COMMAND ----------

(spine.write.format("delta").mode("overwrite").option("overwriteSchema", "true")
      .clusterBy("case_id").saveAsTable(destino))
spark.sql(
    f"COMMENT ON TABLE {destino} IS 'TCC V2 - população: 1 linha por case_id com a partição "
    f"DES/OOS/OOT (desenho A, semente {cfg.SEMENTE_PARTICAO})'"
)
spine = spark.table(destino)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Checagens

# COMMAND ----------

resumo = spine.agg(
    F.count(F.lit(1)).alias("linhas"),
    F.countDistinct("case_id").alias("casos"),
    F.sum("target").alias("maus"),
    F.sum(F.when(F.col("date_decision").isNull(), 1).otherwise(0)).alias("sem_data"),
    F.sum(F.when((F.col("particao") == "OOT") != (F.col("MONTH") >= cfg.MES_INICIO_OOT), 1).otherwise(0)).alias("oot_fora_do_periodo"),
).first()
print(resumo)

assert resumo["linhas"] == resumo["casos"] == cfg.CASOS_TRAIN_BASE, "spine fora do grão (1 linha por case_id)"
assert resumo["maus"] == cfg.MAUS_TRAIN_BASE, "total de maus diferente da train_base"
assert resumo["sem_data"] == 0, "casos sem date_decision"
assert resumo["oot_fora_do_periodo"] == 0, "OOT deve ser exatamente as safras >= 2020-01"

# Estratificação: em cada MONTH x target de 2019, a fração DES deve ficar em ~70%.
estratos = (
    spine.filter(F.col("particao") != "OOT")
    .groupBy("MONTH", "target")
    .agg(F.count(F.lit(1)).alias("n"), F.avg(F.when(F.col("particao") == "DES", 1).otherwise(0)).alias("frac_des"))
)
desvio = estratos.filter(F.col("n") >= 100).agg(F.max(F.abs(F.col("frac_des") - cfg.PROPORCAO_DES))).first()[0]
print(f"maior desvio da fração DES nos estratos: {desvio:.4f}")
assert desvio < 0.01, "estratificação DES/OOS fora da tolerância"

# COMMAND ----------

# MAGIC %md
# MAGIC ## Volumetria por partição e safra
# MAGIC
# MAGIC Vai para `tcc_relatorios.volumetria_particao`: é a tabela de desenho amostral do TCC.

# COMMAND ----------

volumetria = (
    spine.groupBy("particao", "periodo", "MONTH")
    .agg(F.count(F.lit(1)).alias("casos"), F.sum("target").alias("maus"))
    .withColumn("taxa_maus", F.round(F.col("maus") / F.col("casos"), 5))
    .orderBy("MONTH", "particao")
)
(volumetria.write.format("delta").mode("overwrite").option("overwriteSchema", "true")
           .saveAsTable(cfg.tabela("relatorios", "volumetria_particao", catalogo, prefixo)))

display(
    spine.groupBy("particao", "periodo")
    .agg(F.count(F.lit(1)).alias("casos"), F.sum("target").alias("maus"))
    .withColumn("taxa_maus", F.round(F.col("maus") / F.col("casos"), 5))
    .orderBy("periodo", "particao")
)
