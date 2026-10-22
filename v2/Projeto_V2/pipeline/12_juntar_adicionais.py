# Databricks notebook source
# MAGIC %md
# MAGIC # 12 — Juntar os modelos adicionais
# MAGIC
# MAGIC Leva as PDs de cada iteração do `11_modelos_adicionais` (`tcc_gold.pd_adicional_<modelo>`) para
# MAGIC `tcc_gold.dados_com_score`, acrescenta os registros em `tcc_ml.modelos_registrados` e consolida as importâncias em
# MAGIC `tcc_relatorios.importancia_modelos_adicionais`. Só entra o que existe: um modelo que falhou fica de fora sem
# MAGIC derrubar os demais.

# COMMAND ----------

from pyspark.sql import functions as F

import tcc_config as cfg

dbutils.widgets.text("catalogo", cfg.CATALOGO)
dbutils.widgets.text("prefixo_schema", cfg.PREFIXO_SCHEMA)
catalogo = dbutils.widgets.get("catalogo")
prefixo = dbutils.widgets.get("prefixo_schema")
T = lambda camada, nome: cfg.tabela(camada, nome, catalogo, prefixo)  # noqa: E731

MODELOS = ["lightgbm_mono", "catboost", "ebm"]
presentes = [m for m in MODELOS if spark.catalog.tableExists(T("gold", f"pd_adicional_{m}"))
             and spark.catalog.tableExists(T("ml", f"registro_adicional_{m}"))]
print("modelos adicionais presentes:", presentes)
assert presentes, "nenhum modelo adicional concluído"

# COMMAND ----------

alvo = T("gold", "dados_com_score")
atual = spark.table(alvo)
fora = [c for c in [f"pd_{m}" for m in MODELOS] + ["gerado_em"] if c in atual.columns]
novos = atual.select(*[c for c in atual.columns if c not in fora])
for m in presentes:
    novos = novos.join(spark.table(T("gold", f"pd_adicional_{m}")).withColumnRenamed("pd", f"pd_{m}"), "case_id", "left")
novos = novos.withColumn("gerado_em", F.current_timestamp())
novos.write.format("delta").mode("overwrite").option("overwriteSchema", "true").saveAsTable(alvo + "_novo")
spark.sql(f"CREATE OR REPLACE TABLE {alvo} CLUSTER BY (case_id) AS SELECT * FROM {alvo}_novo")
spark.sql(f"DROP TABLE {alvo}_novo")
conta = spark.table(alvo).agg(F.count(F.lit(1)).alias("n"), *[F.count(f"pd_{m}").alias(m) for m in presentes]).first()
assert conta["n"] == cfg.CASOS_TRAIN_BASE and all(conta[m] == cfg.CASOS_TRAIN_BASE for m in presentes), conta

# COMMAND ----------

reg = spark.table(T("ml", "modelos_registrados"))
adicionais = None
for m in presentes:
    r = spark.table(T("ml", f"registro_adicional_{m}")).select(*[c for c in reg.columns if c != "gerado_em"])
    adicionais = r if adicionais is None else adicionais.unionByName(r)
(reg.where(~F.col("modelo").isin(MODELOS)).drop("gerado_em").unionByName(adicionais)
 .withColumn("gerado_em", F.current_timestamp())
 .write.format("delta").mode("overwrite").saveAsTable(T("ml", "modelos_registrados") + "_novo"))
spark.sql(f"CREATE OR REPLACE TABLE {T('ml', 'modelos_registrados')} AS SELECT * FROM {T('ml', 'modelos_registrados')}_novo")
spark.sql(f"DROP TABLE {T('ml', 'modelos_registrados')}_novo")

imp = None
for m in presentes:
    t = spark.table(T("relatorios", f"importancia_adicional_{m}"))
    imp = t if imp is None else imp.unionByName(t)
(imp.withColumn("gerado_em", F.current_timestamp()).write.format("delta").mode("overwrite").option("overwriteSchema", "true")
 .saveAsTable(T("relatorios", "importancia_modelos_adicionais")))

display(spark.table(T("ml", "modelos_registrados")))
