# Databricks notebook source
# MAGIC %md
# MAGIC # 07 — Perfil descritivo das features
# MAGIC
# MAGIC Descreve cada feature de `tcc_gold.base_features` e grava em `tcc_relatorios`:
# MAGIC
# MAGIC | Tabela | Grão | Conteúdo |
# MAGIC |---|---|---|
# MAGIC | `perfil_features` | feature | tipo, % nulos (total e por período DEV / OOT_A / OOT_B), distintos, quantis, média, desvio, % zeros |
# MAGIC | `perfil_features_categorias` | feature × valor | 5 valores mais frequentes das features categóricas |
# MAGIC | `resumo_conjuntos` | conjunto | nº de features, cobertura (total e por período), taxa de maus em DES com/sem registro |
# MAGIC
# MAGIC A cobertura por período mostra quais features mudam de disponibilidade entre o desenvolvimento e o
# MAGIC OOT (o problema "o nulo codifica a safra"). O target só aparece na taxa de maus por presença, em DES.

# COMMAND ----------

from datetime import datetime, timezone

from pyspark.sql import Window
from pyspark.sql import functions as F

import tcc_config as cfg

dbutils.widgets.text("catalogo", cfg.CATALOGO)
dbutils.widgets.text("prefixo_schema", cfg.PREFIXO_SCHEMA)
catalogo = dbutils.widgets.get("catalogo")
prefixo = dbutils.widgets.get("prefixo_schema")

base = spark.table(cfg.tabela("gold", "base_features", catalogo, prefixo))
dic = {r["feature"]: r["conjunto"] for r in spark.table(cfg.tabela("ml", "dicionario_features", catalogo, prefixo)).collect()}
SPINE = {"case_id", "date_decision", "MONTH", "WEEK_NUM", "target", "periodo", "particao"}
tipos = [(c, t) for c, t in base.dtypes if c not in SPINE]
PERIODOS = ["DEV", "OOT_A", "OOT_B"]
QUANTIS = [0.01, 0.25, 0.50, 0.75, 0.99]
agora = datetime.now(timezone.utc)
print(f"{len(tipos)} features")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Estatísticas por feature (em lotes de colunas)

# COMMAND ----------

por_periodo = base.groupBy("periodo").agg(F.count(F.lit(1)).alias("__n")).collect()
n_periodo = {r["periodo"]: r["__n"] for r in por_periodo}
n_total = sum(n_periodo.values())

linhas = []
LOTE = 120
for i in range(0, len(tipos), LOTE):
    lote = tipos[i:i + LOTE]
    nn = {r["periodo"]: r.asDict() for r in
          base.groupBy("periodo").agg(*[F.count(F.col(f"`{c}`")).alias(c) for c, _ in lote]).collect()}
    exprs = []
    for c, t in lote:
        col = F.col(f"`{c}`")
        exprs.append(F.approx_count_distinct(col).alias(f"{c}__dist"))
        if t != "string":
            x = col.cast("double")
            exprs += [F.min(x).alias(f"{c}__min"), F.max(x).alias(f"{c}__max"), F.avg(x).alias(f"{c}__media"),
                      F.stddev(x).alias(f"{c}__desvio"), F.percentile_approx(x, QUANTIS, 10000).alias(f"{c}__q"),
                      F.sum(F.when(x == 0, 1).otherwise(0)).alias(f"{c}__zeros")]
    r = base.agg(*exprs).first().asDict()
    for c, t in lote:
        total_nn = sum(nn[p][c] for p in nn)
        linha = {
            "feature": c, "conjunto": dic.get(c), "tipo": t,
            "pct_nulos": 1 - total_nn / n_total,
            **{f"pct_nulos_{p.lower()}": (1 - nn[p][c] / n_periodo[p]) if p in nn else None for p in PERIODOS},
            "distintos_aprox": r[f"{c}__dist"],
        }
        if t != "string":
            q = r[f"{c}__q"] or [None] * len(QUANTIS)
            linha.update({"minimo": r[f"{c}__min"], "p01": q[0], "p25": q[1], "p50": q[2], "p75": q[3], "p99": q[4],
                          "maximo": r[f"{c}__max"], "media": r[f"{c}__media"], "desvio": r[f"{c}__desvio"],
                          "pct_zeros": (r[f"{c}__zeros"] / total_nn) if total_nn else None})
        linhas.append(linha)
    print(f"  lote {i // LOTE + 1}: {len(lote)} features")

campos = ["feature", "conjunto", "tipo", "pct_nulos", "pct_nulos_dev", "pct_nulos_oot_a", "pct_nulos_oot_b",
          "distintos_aprox", "minimo", "p01", "p25", "p50", "p75", "p99", "maximo", "media", "desvio", "pct_zeros"]
esquema = ("feature STRING, conjunto STRING, tipo STRING, pct_nulos DOUBLE, pct_nulos_dev DOUBLE, pct_nulos_oot_a DOUBLE, "
           "pct_nulos_oot_b DOUBLE, distintos_aprox BIGINT, minimo DOUBLE, p01 DOUBLE, p25 DOUBLE, p50 DOUBLE, p75 DOUBLE, "
           "p99 DOUBLE, maximo DOUBLE, media DOUBLE, desvio DOUBLE, pct_zeros DOUBLE")


def _f(v):
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else v


perfil = spark.createDataFrame(
    [tuple(_f(l.get(c)) if c not in ("distintos_aprox",) else l.get(c) for c in campos) for l in linhas], esquema
).withColumn("gerado_em", F.lit(agora))
(perfil.write.format("delta").mode("overwrite").option("overwriteSchema", "true")
       .saveAsTable(cfg.tabela("relatorios", "perfil_features", catalogo, prefixo)))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Categorias mais frequentes

# COMMAND ----------

cats = [c for c, t in tipos if t == "string"]
if cats:
    pares = F.explode(F.array(*[F.struct(F.lit(c).alias("feature"), F.col(f"`{c}`").alias("valor")) for c in cats])).alias("p")
    cont = (base.select(pares).select("p.feature", "p.valor").where(F.col("valor").isNotNull())
            .groupBy("feature", "valor").agg(F.count(F.lit(1)).alias("frequencia")))
    w = Window.partitionBy("feature").orderBy(F.desc("frequencia"), F.asc("valor"))
    (cont.withColumn("pct", F.col("frequencia") / F.sum("frequencia").over(Window.partitionBy("feature")))
         .withColumn("rank", F.row_number().over(w)).where(F.col("rank") <= 5)
         .withColumn("gerado_em", F.lit(agora))
         .write.format("delta").mode("overwrite").option("overwriteSchema", "true")
         .saveAsTable(cfg.tabela("relatorios", "perfil_features_categorias", catalogo, prefixo)))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Resumo por conjunto

# COMMAND ----------

exprs = []
for nome in cfg.CONJUNTOS_FEATURES:
    flag = F.col(f"tem__{nome}")
    exprs += [
        F.avg(flag).alias(f"{nome}__cob"),
        *[F.avg(F.when(F.col("periodo") == p, flag)).alias(f"{nome}__cob_{p}") for p in PERIODOS],
        F.avg(F.when((F.col("particao") == "DES") & (flag == 1), F.col("target"))).alias(f"{nome}__maus_com"),
        F.avg(F.when((F.col("particao") == "DES") & (flag == 0), F.col("target"))).alias(f"{nome}__maus_sem"),
    ]
r = base.agg(*exprs).first().asDict()
resumo = []
for nome, conj in cfg.CONJUNTOS_FEATURES.items():
    n_feat = sum(1 for c in dic if dic[c] == nome and not c.startswith("tem__"))
    resumo.append((nome, conj["tipo"], ", ".join(cfg.fontes_do_conjunto(nome)), n_feat,
                   r[f"{nome}__cob"], r[f"{nome}__cob_DEV"], r[f"{nome}__cob_OOT_A"], r[f"{nome}__cob_OOT_B"],
                   r[f"{nome}__maus_com"], r[f"{nome}__maus_sem"], agora))
(spark.createDataFrame(resumo, "conjunto STRING, tipo STRING, fontes STRING, n_features INT, cobertura DOUBLE, "
                               "cobertura_dev DOUBLE, cobertura_oot_a DOUBLE, cobertura_oot_b DOUBLE, "
                               "taxa_maus_des_com DOUBLE, taxa_maus_des_sem DOUBLE, gerado_em TIMESTAMP")
 .write.format("delta").mode("overwrite").option("overwriteSchema", "true")
 .saveAsTable(cfg.tabela("relatorios", "resumo_conjuntos", catalogo, prefixo)))

display(spark.table(cfg.tabela("relatorios", "resumo_conjuntos", catalogo, prefixo)))
