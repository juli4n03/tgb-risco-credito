# Databricks notebook source
# MAGIC %md
# MAGIC # 06 — Validar as features
# MAGIC
# MAGIC Roda depois do pipeline. Grava `tcc_relatorios.validacao_features` e falha se alguma checagem não
# MAGIC passar (depois de gravar, para o problema ficar registrado).
# MAGIC
# MAGIC | Checagem | Regra |
# MAGIC |---|---|
# MAGIC | Grão dos conjuntos | cada `tcc_silver.features_<conjunto>`: linhas = `case_id` distintos |
# MAGIC | Grão da base | `tcc_gold.base_features`: 1.526.659 linhas e casos, 47.994 maus |
# MAGIC | Corte temporal | toda feature `*dias_desde*` ≥ 1: nenhum evento no dia da decisão ou depois |
# MAGIC | Janelas encaixadas | `n_registros__3m` ≤ `__6m` ≤ `__12m` ≤ `n_registros` |
# MAGIC | Features vazias | features 100% nulas são listadas (aviso, não falha) |

# COMMAND ----------

from datetime import datetime, timezone

from pyspark.sql import functions as F

import tcc_config as cfg

dbutils.widgets.text("catalogo", cfg.CATALOGO)
dbutils.widgets.text("prefixo_schema", cfg.PREFIXO_SCHEMA)
catalogo = dbutils.widgets.get("catalogo")
prefixo = dbutils.widgets.get("prefixo_schema")

base = spark.table(cfg.tabela("gold", "base_features", catalogo, prefixo))
SPINE = ["case_id", "date_decision", "MONTH", "WEEK_NUM", "target", "periodo", "particao"]
resultados = []   # (checagem, conjunto, ok, detalhe)

# COMMAND ----------

for nome in cfg.CONJUNTOS_FEATURES:
    t = spark.table(cfg.tabela("silver", f"features_{nome}", catalogo, prefixo))
    r = t.agg(F.count(F.lit(1)).alias("n"), F.countDistinct("case_id").alias("casos")).first()
    resultados.append(("grao_conjunto", nome, r["n"] == r["casos"],
                       f"{r['n']} linhas, {r['casos']} casos, {len(t.columns) - 1} features"))

r = base.agg(F.count(F.lit(1)).alias("n"), F.countDistinct("case_id").alias("casos"), F.sum("target").alias("maus")).first()
resultados.append(("grao_base", "base_features",
                   (r["n"], r["casos"], r["maus"]) == (cfg.CASOS_TRAIN_BASE, cfg.CASOS_TRAIN_BASE, cfg.MAUS_TRAIN_BASE),
                   f"{r['n']} linhas, {r['casos']} casos, {r['maus']} maus, {len(base.columns)} colunas"))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Corte temporal e janelas

# COMMAND ----------

dias_desde = [c for c in base.columns if "dias_desde" in c]
minimos = base.agg(*[F.min(c).alias(c) for c in dias_desde]).first().asDict() if dias_desde else {}
violacoes = {c: v for c, v in minimos.items() if v is not None and v < 1}
resultados.append(("corte_temporal", "todas", not violacoes,
                   f"{len(dias_desde)} features dias_desde; mínimo geral = {min((v for v in minimos.values() if v is not None), default=None)}; "
                   f"violações: {violacoes}"))

for nome, conj in cfg.CONJUNTOS_FEATURES.items():
    p = conj["prefixo"]
    total = cfg.nome_feature(p, "n_registros")
    js = [cfg.nome_feature(p, "n_registros", f"{n}m") for n in cfg.JANELAS_MESES]
    if not all(c in base.columns for c in [total] + js):
        continue
    cadeia = js + [total]
    cond = None
    for a, b in zip(cadeia, cadeia[1:]):
        c = F.col(a) > F.col(b)
        cond = c if cond is None else (cond | c)
    quebras = base.where(F.col(total).isNotNull() & cond).count()
    resultados.append(("janelas_encaixadas", nome, quebras == 0, f"{quebras} casos com janela maior que a seguinte"))

# COMMAND ----------

features = [c for c in base.columns if c not in SPINE]
nao_nulos = {}
for i in range(0, len(features), 200):
    lote = features[i:i + 200]
    nao_nulos.update(base.agg(*[F.count(F.col(f"`{c}`")).alias(c) for c in lote]).first().asDict())
vazias = sorted(c for c, n in nao_nulos.items() if n == 0)
resultados.append(("features_vazias", "todas", True, f"{len(vazias)} features 100% nulas: {vazias[:50]}"))

# COMMAND ----------

destino = cfg.tabela("relatorios", "validacao_features", catalogo, prefixo)
agora = datetime.now(timezone.utc)
(spark.createDataFrame([(a, b, c, d, agora) for a, b, c, d in resultados],
                       "checagem STRING, conjunto STRING, ok BOOLEAN, detalhe STRING, validado_em TIMESTAMP")
 .write.format("delta").mode("overwrite").option("overwriteSchema", "true").saveAsTable(destino))
display(spark.table(destino))

falhas = [r for r in resultados if not r[2]]
if falhas:
    raise AssertionError(f"Validação das features falhou: {falhas}")
print(f"{len(resultados)} checagens OK")
