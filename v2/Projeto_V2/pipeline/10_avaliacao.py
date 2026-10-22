# Databricks notebook source
# MAGIC %md
# MAGIC # 10 — Avaliação: discriminação, estabilidade, calibração e escala de score
# MAGIC
# MAGIC Avalia o scorecard (`@champion`) e o XGBoost (`@challenger`) com as métricas de `tcc_metricas`
# MAGIC (mesmas definições do pacote `credit-analytics`). Papel das amostras, no contrato da skill `data-science`:
# MAGIC
# MAGIC | Partição | Papel |
# MAGIC |---|---|
# MAGIC | DES (2019, 70%) | ajuste do binning, da seleção e dos modelos |
# MAGIC | OOS (2019, 30%) | validação no mesmo período; *early stopping* e tuning do XGBoost |
# MAGIC | OOT_A (jan–mar/2020) e OOT_B (abr–out/2020) | **holdout**: nunca visto; é o número que vai para o TCC |
# MAGIC
# MAGIC Direção: **PD maior = mais risco**; **score maior = menor risco** (600 pontos = odds 50:1, PDO 20).
# MAGIC
# MAGIC Checagens da skill `data-science` registradas em `tcc_relatorios.checagens_modelo`: AUC > 0,5; gap de
# MAGIC Gini OOS − OOT < 0,05; calibração (slope ≈ 1, intercept ≈ 0; Hosmer-Lemeshow); mínimo de 100 casos por
# MAGIC faixa; faixas monotônicas na taxa de maus.

# COMMAND ----------

# MAGIC %pip install "statsmodels>=0.14.5" polars==1.9.0 --quiet

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

import json
from datetime import datetime, timezone

import mlflow
import numpy as np
import pandas as pd
import polars as pl
from pyspark.sql import functions as F

import tcc_config as cfg
import tcc_metricas as tm

dbutils.widgets.text("catalogo", cfg.CATALOGO)
dbutils.widgets.text("prefixo_schema", cfg.PREFIXO_SCHEMA)
catalogo = dbutils.widgets.get("catalogo")
prefixo = dbutils.widgets.get("prefixo_schema")
T = lambda camada, nome: cfg.tabela(camada, nome, catalogo, prefixo)  # noqa: E731
agora = datetime.now(timezone.utc)
# Todos os modelos com coluna de PD em dados_com_score (09 e 11), com o scorecard (champion) primeiro.
_pds = [c for c in spark.table(T("gold", "dados_com_score")).columns if c.startswith("pd_")]
MODELOS = {c[3:]: c for c in sorted(_pds, key=lambda c: (c != "pd_scorecard", c))}
print("modelos avaliados:", list(MODELOS))
RECORTES = ["DES", "OOS", "OOT_A", "OOT_B", "OOT"]

d = pl.from_arrow(spark.table(T("gold", "dados_com_score"))
                  .select("case_id", "MONTH", "WEEK_NUM", "target", "periodo", "particao", *MODELOS.values())
                  .toArrow())
d = d.with_columns(pl.when(pl.col("particao") == "OOT").then(pl.col("periodo")).otherwise(pl.col("particao")).alias("recorte"))
assert d.height == cfg.CASOS_TRAIN_BASE


def recorte(nome):
    return d.filter(pl.col("particao") == "OOT") if nome == "OOT" else d.filter(pl.col("recorte") == nome)


def gravar(df: pl.DataFrame, nome: str, comentario: str):
    # pl.len() devolve UInt32, tipo do Arrow que o Spark não aceita: inteiros sem sinal viram Int64
    sem_sinal = (pl.UInt8, pl.UInt16, pl.UInt32, pl.UInt64)
    df = df.with_columns([pl.col(c).cast(pl.Int64) for c, t in df.schema.items() if t in sem_sinal])
    (spark.createDataFrame(df.to_pandas()).withColumn("gerado_em", F.lit(agora))
     .write.format("delta").mode("overwrite").option("overwriteSchema", "true").saveAsTable(T("relatorios", nome)))
    spark.sql(f"COMMENT ON TABLE {T('relatorios', nome)} IS '{comentario}'")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Discriminação por partição, com IC por bootstrap

# COMMAND ----------

linhas = []
for modelo, col in MODELOS.items():
    for r in RECORTES:
        sub = recorte(r)
        m = tm.discrimination(sub, col)
        ci = tm.bootstrap_ci(sub, col, n=200, seed=7) if r != "DES" else {}
        linhas.append({"modelo": modelo, "recorte": r, **m, **ci})
metricas = pl.DataFrame(linhas)
gravar(metricas, "metricas_particao", "TCC V2 - AUC, Gini, KS por partição (PD maior = mais risco), IC 95% bootstrap")
print(metricas.select("modelo", "recorte", "n", "auc", "gini", "ks"))

# Comparação pareada com o champion: diferença de Gini e IC por bootstrap nos mesmos casos.
comparacao = []
for modelo, col in MODELOS.items():
    if modelo == "scorecard":
        continue
    for r in ["OOS", "OOT_A", "OOT_B", "OOT"]:
        comparacao.append({"modelo": modelo, "recorte": r, **tm.bootstrap_diferenca(recorte(r), "pd_scorecard", col, n=200, seed=7)})
gravar(pl.DataFrame(comparacao), "comparacao_modelos",
       "TCC V2 - diferença de Gini de cada modelo contra o scorecard (champion), IC 95% por bootstrap pareado")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Por safra e por semana; métrica de estabilidade da competição

# COMMAND ----------

def por_grupo(chave, dados, rotulo):
    """Métricas por safra/semana DENTRO de um recorte: semanas e safras de 2019 misturam DES e OOS,
    e a semana da virada do ano mistura 2019 e 2020."""
    out = []
    for modelo, col in MODELOS.items():
        for (g,), sub in dados.group_by([chave]):
            if sub["target"].sum() < 30 or sub["target"].sum() == sub.height:
                continue
            out.append({"modelo": modelo, chave: g, "recorte": rotulo, **tm.discrimination(sub, col)})
    return out


safras = pl.DataFrame([x for r in ["DES", "OOS", "OOT_A", "OOT_B"] for x in por_grupo("MONTH", recorte(r), r)]).sort("modelo", "recorte", "MONTH")
semanas = pl.DataFrame([x for r in ["DES", "OOS", "OOT"] for x in por_grupo("WEEK_NUM", recorte(r), r)]).sort("modelo", "recorte", "WEEK_NUM")
gravar(safras, "metricas_safra", "TCC V2 - AUC, Gini, KS por safra (MONTH) dentro de cada recorte")
gravar(semanas, "metricas_semana", "TCC V2 - AUC, Gini, KS por semana (WEEK_NUM) dentro de cada recorte (OOT = só casos de 2020)")

estab = []
for modelo in MODELOS:
    for nome, r in (("OOT (holdout)", "OOT"), ("OOS (2019)", "OOS")):
        sub = semanas.filter((pl.col("modelo") == modelo) & (pl.col("recorte") == r))
        estab.append({"modelo": modelo, "recorte": nome, **tm.estabilidade_competicao(sub)})
estabilidade = pl.DataFrame(estab)
gravar(estabilidade, "estabilidade_competicao", "TCC V2 - métrica de estabilidade da competição (Gini semanal)")
print(estabilidade)

# COMMAND ----------

# MAGIC %md
# MAGIC ## PSI do score (referência: DES)

# COMMAND ----------

psis, psi_bins = [], []
for modelo, col in MODELOS.items():
    ref = recorte("DES")
    for r in ["OOS", "OOT_A", "OOT_B"]:
        res = tm.psi(ref, recorte(r), col)
        psis.append({"modelo": modelo, "recorte": r, "psi": res["psi"]})
        psi_bins.append(res["by_bin"].with_columns(pl.lit(modelo).alias("modelo"), pl.lit(r).alias("recorte")))
gravar(pl.DataFrame(psis), "psi_score", "TCC V2 - PSI do score contra DES (decis da referência)")
gravar(pl.concat(psi_bins), "psi_score_decis", "TCC V2 - PSI do score por decil")

# CSI das variáveis do scorecard: distribuição dos bins (WoE) em DES x OOT_A/OOT_B.
coef = spark.table(T("ml", "coeficientes")).select("feature").toPandas()["feature"].tolist()
woe = pl.from_arrow(spark.table(T("gold", "base_woe")).select("periodo", "particao", *[f"woe__{f}" for f in coef]).toArrow())
csi = []
for f in coef:
    c = f"woe__{f}"
    des = woe.filter(pl.col("particao") == "DES")[c].value_counts().rename({"count": "n_des"})
    for r in ["OOT_A", "OOT_B"]:
        alvo = woe.filter(pl.col("periodo") == r)[c].value_counts().rename({"count": "n_alvo"})
        j = des.join(alvo, on=c, how="full", coalesce=True).fill_null(0)
        e = np.clip(j["n_des"].to_numpy() / j["n_des"].sum(), 1e-6, None)
        a = np.clip(j["n_alvo"].to_numpy() / j["n_alvo"].sum(), 1e-6, None)
        csi.append({"feature": f, "recorte": r, "csi": float(((a - e) * np.log(a / e)).sum()), "bins": j.height})
gravar(pl.DataFrame(csi), "csi_variaveis", "TCC V2 - CSI das variáveis do scorecard (bins de WoE) contra DES")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Calibração

# COMMAND ----------

calib, decis = [], []
for modelo, col in MODELOS.items():
    for r in RECORTES:
        sub = recorte(r)
        calib.append({"modelo": modelo, "recorte": r, "pd_media": float(sub[col].mean()), "taxa_maus": float(sub["target"].mean()),
                      **tm.calibration_slope_intercept(sub, col), **tm.hosmer_lemeshow(sub, col)})
        cortes = np.quantile(recorte("DES")[col].to_numpy(), np.linspace(0, 1, 11))[1:-1]
        com_decil = sub.with_columns(pl.Series("decil", np.searchsorted(cortes, sub[col].to_numpy(), side="right") + 1))
        decis.append(tm.calibration_table(com_decil, by="decil", pd_col=col)
                     .with_columns(pl.lit(modelo).alias("modelo"), pl.lit(r).alias("recorte")))
calibracao = pl.DataFrame(calib)
gravar(calibracao, "calibracao", "TCC V2 - calibração por partição: slope/intercept (ideal 1 e 0) e Hosmer-Lemeshow")
gravar(pl.concat(decis), "calibracao_decis", "TCC V2 - PD esperada x taxa observada por decil de PD (decis de DES; decil 10 = mais risco)")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Escala de score e faixas de risco (definidas em DES)
# MAGIC
# MAGIC Score de pontos do scorecard: 600 = odds bons:maus de 50:1, +20 pontos dobram as odds. Dez faixas
# MAGIC (A = menor risco ... J = maior risco) pelos decis do score em DES.

# COMMAND ----------

d = d.with_columns(pl.Series("score", tm.score_pontos(d["pd_scorecard"].to_numpy())).round(0))
cortes_score = np.quantile(d.filter(pl.col("recorte") == "DES")["score"].to_numpy(), np.linspace(0, 1, 11))[1:-1]
letras = list("JIHGFEDCBA")     # score baixo = risco alto = J
d = d.with_columns(pl.Series("faixa", [letras[i] for i in np.searchsorted(cortes_score, d["score"].to_numpy(), side="right")]))

faixas = (d.group_by("faixa", "recorte")
          .agg(pl.len().alias("casos"), pl.col("target").sum().alias("maus"), pl.col("target").mean().alias("taxa_maus"),
               pl.col("pd_scorecard").mean().alias("pd_media"), pl.col("score").min().alias("score_min"),
               pl.col("score").max().alias("score_max"))
          .sort("recorte", "faixa"))
gravar(faixas, "faixas_score", "TCC V2 - faixas de risco do scorecard (A = menor risco; cortes pelos decis do score em DES)")

(spark.createDataFrame(d.select("case_id", "score", "faixa").to_pandas()).createOrReplaceTempView("score_faixa"))
existentes = spark.table(T("gold", "dados_com_score")).columns
fora = ", ".join(c for c in ("gerado_em", "score_scorecard", "faixa_scorecard") if c in existentes)   # idempotente
spark.sql(f"""CREATE OR REPLACE TABLE {T('gold', 'dados_com_score')} CLUSTER BY (case_id) AS
              SELECT s.* EXCEPT ({fora}), f.score AS score_scorecard, f.faixa AS faixa_scorecard,
                     current_timestamp() AS gerado_em
              FROM {T('gold', 'dados_com_score')} s JOIN score_faixa f USING (case_id)""")
spark.sql(f"COMMENT ON TABLE {T('gold', 'dados_com_score')} IS 'TCC V2 - PD do scorecard (champion) e do XGBoost (challenger), score de pontos (maior = menor risco) e faixa A-J'")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Checagens (skill data-science) e registro no MLflow

# COMMAND ----------

def g(modelo, r):
    return metricas.filter((pl.col("modelo") == modelo) & (pl.col("recorte") == r))["gini"][0]


checagens = []
for modelo in MODELOS:
    checagens += [
        {"modelo": modelo, "checagem": "auc_maior_que_0_5", "valor": metricas.filter(pl.col("modelo") == modelo)["auc"].min(),
         "ok": bool(metricas.filter(pl.col("modelo") == modelo)["auc"].min() > 0.5)},
        {"modelo": modelo, "checagem": "gap_gini_oos_menos_oot_menor_0_05", "valor": g(modelo, "OOS") - g(modelo, "OOT"),
         "ok": bool(g(modelo, "OOS") - g(modelo, "OOT") < 0.05)},
        {"modelo": modelo, "checagem": "hosmer_lemeshow_oot_p_maior_0_05",
         "valor": calibracao.filter((pl.col("modelo") == modelo) & (pl.col("recorte") == "OOT"))["p_valor"][0],
         "ok": bool(calibracao.filter((pl.col("modelo") == modelo) & (pl.col("recorte") == "OOT"))["p_valor"][0] > 0.05)},
        {"modelo": modelo, "checagem": "slope_calibracao_oot_entre_0_8_e_1_2",
         "valor": calibracao.filter((pl.col("modelo") == modelo) & (pl.col("recorte") == "OOT"))["slope"][0],
         "ok": bool(0.8 <= calibracao.filter((pl.col("modelo") == modelo) & (pl.col("recorte") == "OOT"))["slope"][0] <= 1.2)},
    ]
f_des = faixas.filter(pl.col("recorte") == "DES").sort("faixa")
checagens += [
    {"modelo": "scorecard", "checagem": "faixas_min_100_casos", "valor": float(faixas["casos"].min()), "ok": bool(faixas["casos"].min() >= 100)},
    {"modelo": "scorecard", "checagem": "faixas_monotonicas_des", "valor": None,
     "ok": bool(np.all(np.diff(f_des["taxa_maus"].to_numpy()) > 0))},
]


def ks(modelo, r):
    return metricas.filter((pl.col("modelo") == modelo) & (pl.col("recorte") == r))["ks"][0]


# Skill data-science: boosting só se o ganho de KS no holdout pagar a perda de interpretabilidade.
for modelo in [m for m in MODELOS if m != "scorecard"]:
    checagens.append({"modelo": modelo, "checagem": "ganho_ks_holdout_vs_scorecard",
                      "valor": ks(modelo, "OOT") - ks("scorecard", "OOT"), "ok": bool(ks(modelo, "OOT") > ks("scorecard", "OOT"))})
gravar(pl.DataFrame(checagens), "checagens_modelo", "TCC V2 - checagens da skill data-science sobre os modelos")
print(pl.DataFrame(checagens))

registrados = spark.table(T("ml", "modelos_registrados")).toPandas()
for _, r in registrados.iterrows():
    with mlflow.start_run(run_id=r["run_id"]):
        for _, m in metricas.filter(pl.col("modelo") == r["modelo"]).to_pandas().iterrows():
            mlflow.log_metrics({f"gini_{m['recorte'].lower()}": m["gini"], f"ks_{m['recorte'].lower()}": m["ks"]})
        e = estabilidade.filter((pl.col("modelo") == r["modelo"]) & (pl.col("recorte") == "OOT (holdout)"))
        mlflow.log_metric("estabilidade_oot", e["metrica"][0])

dbutils.notebook.exit(json.dumps({"metricas": metricas.select("modelo", "recorte", "gini", "ks").to_dicts()}))
