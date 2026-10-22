# Databricks notebook source
# MAGIC %md
# MAGIC # 05 — Contrato de features (calculado só em DES)
# MAGIC
# MAGIC Primeira task da Fase 2. Decide, **coluna a coluna da bronze**, como ela entra nas features e grava
# MAGIC a decisão em `tcc_ml.contrato_colunas`. O pipeline de features lê esse contrato para montar as
# MAGIC expressões, então toda regra fica registrada numa tabela, e não espalhada pelo código.
# MAGIC
# MAGIC | Regra | Ação |
# MAGIC |---|---|
# MAGIC | Data de consulta/atualização (`tcc_config.COLUNAS_METADADO`) | descartar (`metadado`) |
# MAGIC | Um único valor distinto em DES | descartar (`constante_des`) |
# MAGIC | Categórica com mais de 200 distintos em DES | só contagem de distintos (`alta_cardinalidade`) |
# MAGIC | Demais | manter |
# MAGIC
# MAGIC As categorias usadas nas contagens (`top_valores`) são as 5 mais frequentes **em DES**, já sem o
# MAGIC código de desconhecido (`a55475b1`). Nada aqui olha o target, nem OOS ou OOT.

# COMMAND ----------

from datetime import datetime, timezone

from pyspark.sql import Window
from pyspark.sql import functions as F

import tcc_config as cfg

dbutils.widgets.text("catalogo", cfg.CATALOGO)
dbutils.widgets.text("prefixo_schema", cfg.PREFIXO_SCHEMA)
catalogo = dbutils.widgets.get("catalogo")
prefixo = dbutils.widgets.get("prefixo_schema")

des = (spark.table(cfg.tabela("silver", "spine", catalogo, prefixo))
       .where(F.col("particao") == "DES").select("case_id"))
CHAVES = {"case_id", "num_group1", "num_group2"}
TIPOS_NUMERICOS = {"double", "float", "bigint", "int", "smallint", "tinyint"}
fontes = sorted({f for c in cfg.CONJUNTOS_FEATURES for f in cfg.fontes_do_conjunto(c)})
print(fontes)

# COMMAND ----------

def papel(fonte, coluna, tipo):
    if coluna in CHAVES:
        return "chave"
    if coluna in cfg.COLUNAS_METADADO.get(fonte, []):
        return "metadado"
    if tipo == "date":
        return "data_planejada" if coluna in cfg.DATAS_PLANEJADAS.get(fonte, []) else "data"
    if tipo == "boolean":
        return "booleana"
    if tipo == "string":
        return "categorica"
    if tipo in TIPOS_NUMERICOS or tipo.startswith("decimal"):
        return "numerica"
    return "outra"


def limpar(df):
    """Mesma limpeza do pipeline: código de desconhecido e datas sentinela viram nulo."""
    cols = []
    for c, t in df.dtypes:
        col = F.col(f"`{c}`")
        if t == "string":
            col = F.when(col == cfg.DESCONHECIDO, F.lit(None)).otherwise(col)
        elif t == "date":
            fora = (col < F.lit(cfg.DATA_MIN_VALIDA).cast("date")) | (col > F.lit(cfg.DATA_MAX_VALIDA).cast("date"))
            col = F.when(fora, F.lit(None)).otherwise(col)
        cols.append(col.alias(c))
    return df.select(*cols)


def contrato_fonte(fonte):
    bruto = spark.table(cfg.tabela("bronze", fonte, catalogo, prefixo))
    df = limpar(bruto).join(des, "case_id", "left_semi")
    tipos = [(c, t, papel(fonte, c, t)) for c, t in df.dtypes]
    avaliar = [(c, t, p) for c, t, p in tipos if p not in ("chave",)]

    r = df.agg(
        F.count(F.lit(1)).alias("__linhas"),
        *[F.approx_count_distinct(F.col(f"`{c}`")).alias(f"{c}__dist") for c, _, _ in avaliar],
        *[F.count(F.col(f"`{c}`")).alias(f"{c}__nn") for c, _, _ in avaliar],
    ).first().asDict()

    cats = [c for c, _, p in avaliar if p in ("categorica", "booleana")]
    tops = {}
    if cats:
        pares = F.explode(F.array(*[
            F.struct(F.lit(c).alias("coluna"), F.col(f"`{c}`").cast("string").alias("valor")) for c in cats
        ])).alias("par")
        cont = (df.select(pares).select("par.coluna", "par.valor").where(F.col("valor").isNotNull())
                .groupBy("coluna", "valor").agg(F.count(F.lit(1)).alias("n")))
        w = Window.partitionBy("coluna").orderBy(F.desc("n"), F.asc("valor"))
        for linha in cont.withColumn("rk", F.row_number().over(w)).where(F.col("rk") <= cfg.TOP_CATEGORIAS).collect():
            tops.setdefault(linha["coluna"], []).append((linha["rk"], linha["valor"]))

    saida = []
    for c, t, p in avaliar:
        dist, nn = r[f"{c}__dist"], r[f"{c}__nn"]
        if p == "metadado":
            acao, motivo = "descartar", "metadado"
        elif dist <= 1:
            acao, motivo = "descartar", "constante_des"
        elif p == "categorica" and dist > cfg.LIMITE_ALTA_CARDINALIDADE:
            acao, motivo = "manter", "alta_cardinalidade"
        else:
            acao, motivo = "manter", None
        saida.append((
            fonte, c, t, p, dist, 1 - nn / r["__linhas"] if r["__linhas"] else None,
            [v for _, v in sorted(tops.get(c, []))] if p in ("categorica", "booleana") and motivo != "alta_cardinalidade" else [],
            acao, motivo,
        ))
    return saida

# COMMAND ----------

linhas = []
for fonte in fontes:
    resultado = contrato_fonte(fonte)
    descartadas = sum(1 for l in resultado if l[7] == "descartar")
    print(f"{fonte:<20} {len(resultado):>4} colunas  {descartadas:>3} descartadas")
    linhas += resultado

esquema = ("fonte STRING, coluna STRING, tipo STRING, papel STRING, n_distintos_des BIGINT, "
           "pct_nulos_des DOUBLE, top_valores ARRAY<STRING>, acao STRING, motivo STRING")
contrato = (spark.createDataFrame(linhas, esquema)
            .withColumn("gerado_em", F.lit(datetime.now(timezone.utc))))
destino = cfg.tabela("ml", "contrato_colunas", catalogo, prefixo)
(contrato.write.format("delta").mode("overwrite").option("overwriteSchema", "true").saveAsTable(destino))
spark.sql(f"COMMENT ON TABLE {destino} IS 'TCC V2 - decisão por coluna da bronze para as features (calculada só em DES)'")

display(spark.table(destino).groupBy("fonte", "acao", "motivo").count().orderBy("fonte", "acao"))
