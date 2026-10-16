# Databricks notebook source
# MAGIC %md
# MAGIC # 02 — Validar a bronze
# MAGIC
# MAGIC Confere cada tabela bronze contra o parquet de origem e grava o resultado em
# MAGIC `tcc_relatorios.inventario_bronze` (uma linha por fonte; reexecuções atualizam via `MERGE`).
# MAGIC
# MAGIC | Checagem | Regra |
# MAGIC |---|---|
# MAGIC | Linhas | bronze = origem |
# MAGIC | Datas | toda string de data não nula virou `DATE` não nula (`datas_invalidas = 0`) |
# MAGIC | Tipos | colunas de data com tipo `date` na bronze |
# MAGIC | `train_base` | 1.526.659 linhas, `case_id` único, 47.994 maus |
# MAGIC
# MAGIC O inventário é gravado **antes** de a task falhar: se algo der errado, o problema fica
# MAGIC registrado na tabela e não só no log.

# COMMAND ----------

from datetime import datetime, timezone

from pyspark.sql import functions as F

import tcc_config as cfg

dbutils.widgets.text("catalogo", cfg.CATALOGO)
dbutils.widgets.text("prefixo_schema", cfg.PREFIXO_SCHEMA)
dbutils.widgets.text("fontes", "todas")

catalogo = dbutils.widgets.get("catalogo")
prefixo = dbutils.widgets.get("prefixo_schema")
fontes = cfg.resolver_fontes(dbutils.widgets.get("fontes"))

# COMMAND ----------

def contar_nao_nulos(df, colunas):
    """Uma passada: total de linhas e não nulos por coluna (leitura colunar, só as colunas pedidas)."""
    linha = df.agg(
        F.count(F.lit(1)).alias("__linhas"),
        *[F.count(F.col(f"`{c}`")).alias(c) for c in colunas],
    ).first()
    return linha["__linhas"], {c: linha[c] for c in colunas}


def validar_fonte(fonte):
    origem = spark.read.parquet(cfg.origem(fonte))
    destino = cfg.tabela("bronze", fonte, catalogo, prefixo)
    bronze = spark.table(destino)

    colunas_data = [c for c, t in origem.dtypes if cfg.tipo_alvo(c, t) == "date"]
    linhas_origem, nao_nulos_origem = contar_nao_nulos(origem, colunas_data)
    linhas_bronze, nao_nulos_bronze = contar_nao_nulos(bronze, colunas_data)

    tipos_bronze = dict(bronze.dtypes)
    datas_invalidas = sum(nao_nulos_origem[c] - nao_nulos_bronze[c] for c in colunas_data)
    detalhe_datas = {
        c: nao_nulos_origem[c] - nao_nulos_bronze[c]
        for c in colunas_data
        if nao_nulos_origem[c] != nao_nulos_bronze[c]
    }

    clustering = spark.sql(f"DESCRIBE DETAIL {destino}").select("clusteringColumns").first()[0]
    comentadas = sum(1 for campo in bronze.schema.fields if campo.metadata.get("comment"))

    problemas = []
    if linhas_origem != linhas_bronze:
        problemas.append(f"linhas: origem {linhas_origem:,} != bronze {linhas_bronze:,}")
    if datas_invalidas:
        problemas.append(f"datas não convertidas: {detalhe_datas}")
    tipos_errados = [c for c in colunas_data if tipos_bronze[c] != "date"]
    if tipos_errados:
        problemas.append(f"colunas de data sem tipo date: {tipos_errados}")

    linha = {
        "fonte": fonte,
        "tabela": destino,
        "arquivos": cfg.FONTES[fonte]["arquivos"],
        "linhas_origem": linhas_origem,
        "linhas_bronze": linhas_bronze,
        "colunas": len(bronze.columns),
        "colunas_data": len(colunas_data),
        "datas_invalidas": datas_invalidas,
        "colunas_comentadas": comentadas,
        "clustering": ",".join(clustering or []),
        "problemas": "; ".join(problemas),
    }
    return linha, problemas

# COMMAND ----------

resultados, falhas = [], {}
for fonte in fontes:
    linha, problemas = validar_fonte(fonte)
    resultados.append(linha)
    status = "OK" if not problemas else "FALHA: " + "; ".join(problemas)
    print(f"{fonte:<20} {linha['linhas_bronze']:>13,} linhas  {linha['colunas']:>4} col  "
          f"{linha['colunas_data']:>3} datas  {linha['colunas_comentadas']:>4} coment.  {status}")
    if problemas:
        falhas[fonte] = problemas

# COMMAND ----------

# MAGIC %md
# MAGIC ## `train_base`: a população do TCC

# COMMAND ----------

if "train_base" in fontes:
    base = spark.table(cfg.tabela("bronze", "train_base", catalogo, prefixo))
    resumo = base.agg(
        F.count(F.lit(1)).alias("linhas"),
        F.countDistinct("case_id").alias("casos"),
        F.sum("target").alias("maus"),
        F.sum(F.when(F.col("date_decision").isNull(), 1).otherwise(0)).alias("sem_data"),
    ).first()
    print(resumo)

    esperado = (cfg.CASOS_TRAIN_BASE, cfg.CASOS_TRAIN_BASE, cfg.MAUS_TRAIN_BASE, 0)
    obtido = (resumo["linhas"], resumo["casos"], resumo["maus"], resumo["sem_data"])
    if obtido != esperado:
        falhas["train_base_populacao"] = [f"esperado (linhas, casos, maus, sem_data) = {esperado}, obtido {obtido}"]

# COMMAND ----------

# MAGIC %md
# MAGIC ## Inventário

# COMMAND ----------

inventario = cfg.tabela("relatorios", "inventario_bronze", catalogo, prefixo)
spark.sql(f"""
    CREATE TABLE IF NOT EXISTS {inventario} (
        fonte STRING, tabela STRING, arquivos STRING,
        linhas_origem BIGINT, linhas_bronze BIGINT,
        colunas INT, colunas_data INT, datas_invalidas BIGINT, colunas_comentadas INT,
        clustering STRING, problemas STRING, validado_em TIMESTAMP
    )
    COMMENT 'TCC V2 - conferência de cada tabela bronze contra o parquet de origem'
""")

agora = datetime.now(timezone.utc)
esquema = spark.table(inventario).schema
novos = spark.createDataFrame(
    [tuple({**linha, "validado_em": agora}[campo.name] for campo in esquema.fields) for linha in resultados],
    schema=esquema,
)
novos.createOrReplaceTempView("inventario_novo")
spark.sql(f"""
    MERGE INTO {inventario} AS alvo
    USING inventario_novo AS novo
    ON alvo.fonte = novo.fonte
    WHEN MATCHED THEN UPDATE SET *
    WHEN NOT MATCHED THEN INSERT *
""")

display(spark.table(inventario).orderBy("fonte"))

# COMMAND ----------

if falhas:
    raise AssertionError(f"Bronze com problemas: {falhas}")
print(f"Bronze validada: {len(fontes)} fontes sem problemas.")
