# Databricks notebook source
# MAGIC %md
# MAGIC # 08 — Binning ótimo e funil de seleção (só DES)
# MAGIC
# MAGIC Primeira task da Fase 3. Tudo aqui é ajustado **apenas na partição DES**: nada de OOS ou OOT entra
# MAGIC em nenhuma decisão (DS-03). A estabilidade é medida *dentro* do desenvolvimento, comparando o
# MAGIC 1º e o 2º semestre de 2019.
# MAGIC
# MAGIC | Etapa | Onde roda | Regra |
# MAGIC |---|---|---|
# MAGIC | 1. Cobertura | Spark | não nulo em ≥ 5% dos casos de DES |
# MAGIC | 2. Estabilidade da cobertura | Spark | diferença de cobertura entre 2019-S1 e 2019-S2 ≤ 20 p.p. |
# MAGIC | 3. IV rápido (decis) | Spark | IV ≥ 0,02 com decis de DES; segue o top 250 |
# MAGIC | 4. Binning ótimo | driver (Polars + optbinning) | `monotonic_trend="auto_asc_desc"`, bins ≥ 5% de DES; IV ≥ 0,02 |
# MAGIC | 5. PSI dentro de DES | driver | PSI dos bins entre 2019-S1 e 2019-S2 ≤ 0,10 |
# MAGIC
# MAGIC Saídas: `tcc_ml.binning_regras` (bins e WoE de cada variável), `tcc_ml.funil_selecao` (em que etapa
# MAGIC cada variável saiu e por quê) e `tcc_gold.base_woe` (WoE das variáveis aprovadas, todas as partições).
# MAGIC
# MAGIC **WoE** = ln[(% de bons no bin) / (% de maus no bin)], com suavização de 0,5: WoE alto = risco baixo.

# COMMAND ----------

# MAGIC %pip install optbinning polars==1.9.0 --quiet

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

import json
import math
from datetime import datetime, timezone

import numpy as np
import optbinning
import polars as pl
from optbinning import OptimalBinning
from pyspark.sql import functions as F

import tcc_config as cfg

dbutils.widgets.text("catalogo", cfg.CATALOGO)
dbutils.widgets.text("prefixo_schema", cfg.PREFIXO_SCHEMA)
catalogo = dbutils.widgets.get("catalogo")
prefixo = dbutils.widgets.get("prefixo_schema")
T = lambda camada, nome: cfg.tabela(camada, nome, catalogo, prefixo)  # noqa: E731

COB_MIN, DIF_COB_MAX, IV_MIN, TOP_N, PSI_MAX = 0.05, 0.20, 0.02, 250, 0.10
SEMESTRE_1 = 201906
print("optbinning", optbinning.__version__, "| polars", pl.__version__)

base = spark.table(T("gold", "base_features"))
SPINE = ["case_id", "date_decision", "MONTH", "WEEK_NUM", "target", "periodo", "particao"]
des = base.where(F.col("particao") == "DES")
conjunto_de = {r["feature"]: r["conjunto"] for r in spark.table(T("ml", "dicionario_features")).collect()}
tipos = [(c, t) for c, t in base.dtypes if c not in SPINE]
numericas = [c for c, t in tipos if t != "string"]
categoricas = [c for c, t in tipos if t == "string"]
n_des = des.count()
print(f"DES: {n_des:,} casos | {len(numericas)} numéricas | {len(categoricas)} categóricas")


def iv_de_contagens(n, maus):
    """IV a partir de contagens por bin (listas), com suavização de 0,5."""
    bons = [a - b for a, b in zip(n, maus)]
    tb, tm = sum(bons), sum(maus)
    iv = 0.0
    for b, m in zip(bons, maus):
        if b + m == 0:
            continue
        pb, pm = (b + 0.5) / (tb + 0.5), (m + 0.5) / (tm + 0.5)
        iv += (pb - pm) * math.log(pb / pm)
    return iv

# COMMAND ----------

# MAGIC %md
# MAGIC ## Etapas 1 a 3: cobertura, estabilidade da cobertura e IV por decis (Spark, em lotes)

# COMMAND ----------

triagem = {}
LOTE = 60
h1 = F.col("MONTH") <= SEMESTRE_1
n_h1 = des.where(h1).count()
n_h2 = n_des - n_h1

for i in range(0, len(numericas), LOTE):
    lote = numericas[i:i + LOTE]
    cortes = des.agg(*[F.percentile_approx(F.col(f"`{c}`").cast("double"), [k / 10 for k in range(1, 10)], 1000).alias(c)
                       for c in lote]).first().asDict()
    exprs = []
    for c in lote:
        cs = sorted(set(v for v in (cortes[c] or []) if v is not None))
        x = F.col(f"`{c}`").cast("double")
        b = F.lit(0)
        for v in cs:
            b = b + F.when(x > F.lit(v), 1).otherwise(0)
        bucket = F.when(x.isNull() | F.isnan(x), F.lit(-1)).otherwise(b)
        for k in range(-1, len(cs) + 1):
            exprs += [F.sum(F.when(bucket == k, 1).otherwise(0)).alias(f"{c}__n{k}"),
                      F.sum(F.when(bucket == k, F.col("target")).otherwise(0)).alias(f"{c}__m{k}")]
        exprs += [F.count(F.when(h1, x)).alias(f"{c}__h1"), F.count(F.when(~h1, x)).alias(f"{c}__h2")]
        triagem[c] = {"cortes": len(cs)}
    r = des.agg(*exprs).first().asDict()
    for c in lote:
        k_max = triagem[c]["cortes"]
        n = [r[f"{c}__n{k}"] for k in range(-1, k_max + 1)]
        m = [r[f"{c}__m{k}"] for k in range(-1, k_max + 1)]
        triagem[c].update({"tipo": "numerica", "cobertura": 1 - n[0] / n_des,
                           "dif_cobertura": abs(r[f"{c}__h1"] / n_h1 - r[f"{c}__h2"] / n_h2),
                           "iv_decis": iv_de_contagens(n, m)})
    print(f"  numéricas {i + len(lote)}/{len(numericas)}")

if categoricas:
    pares = F.explode(F.array(*[F.struct(F.lit(c).alias("f"), F.coalesce(F.col(f"`{c}`"), F.lit("__nulo__")).alias("v"))
                                for c in categoricas])).alias("p")
    cont = (des.select(F.col("target"), F.col("MONTH"), pares)
            .groupBy("p.f", "p.v").agg(F.count(F.lit(1)).alias("n"), F.sum("target").alias("m"),
                                       F.sum(F.when(F.col("MONTH") <= SEMESTRE_1, 1).otherwise(0)).alias("n_h1"))
            .collect())
    por_f = {}
    for l in cont:
        por_f.setdefault(l["f"], []).append(l)
    for c in categoricas:
        ls = sorted(por_f.get(c, []), key=lambda l: -l["n"])
        nulo = next((l for l in ls if l["v"] == "__nulo__"), None)
        validos = [l for l in ls if l["v"] != "__nulo__"]
        top, resto = validos[:20], validos[20:]
        n = [l["n"] for l in top] + [sum(l["n"] for l in resto), nulo["n"] if nulo else 0]
        m = [l["m"] for l in top] + [sum(l["m"] for l in resto), nulo["m"] if nulo else 0]
        nn_h1 = sum(l["n_h1"] for l in validos)
        nn = sum(l["n"] for l in validos)
        triagem[c] = {"tipo": "categorica", "cortes": None, "cobertura": nn / n_des,
                      "dif_cobertura": abs(nn_h1 / n_h1 - (nn - nn_h1) / n_h2), "iv_decis": iv_de_contagens(n, m)}

funil = {}
for c, t in triagem.items():
    if t["cobertura"] < COB_MIN:
        etapa, motivo = "1_cobertura", f"cobertura em DES {t['cobertura']:.1%} < {COB_MIN:.0%}"
    elif t["dif_cobertura"] > DIF_COB_MAX:
        etapa, motivo = "2_estabilidade_cobertura", f"cobertura muda {t['dif_cobertura']:.1%} entre 2019-S1 e S2"
    elif t["iv_decis"] < IV_MIN:
        etapa, motivo = "3_iv_decis", f"IV por decis {t['iv_decis']:.4f} < {IV_MIN}"
    else:
        etapa, motivo = None, None
    funil[c] = {"feature": c, "conjunto": conjunto_de.get(c), "tipo": t["tipo"], "cobertura_des": t["cobertura"],
                "dif_cobertura_s1_s2": t["dif_cobertura"], "iv_decis": t["iv_decis"],
                "etapa_saida": etapa, "motivo": motivo}

candidatas = sorted((c for c, f in funil.items() if f["etapa_saida"] is None), key=lambda c: -funil[c]["iv_decis"])
for c in candidatas[TOP_N:]:
    funil[c].update({"etapa_saida": "3_top_iv", "motivo": f"fora do top {TOP_N} por IV de decis"})
candidatas = candidatas[:TOP_N]
print(f"{len(candidatas)} candidatas ao binning ótimo")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Etapas 4 e 5: binning ótimo (optbinning) e PSI dentro de DES
# MAGIC
# MAGIC Os dados vão para o driver em lotes de 40 colunas, via Arrow → Polars (`toArrow()` não passa pelo pandas).

# COMMAND ----------

def woe_de_contagens(bons, maus, tb, tm):
    return math.log(((bons + 0.5) / (tb + 0.5)) / ((maus + 0.5) / (tm + 0.5)))


def psi(a, b):
    a, b = np.asarray(a, float) + 0.5, np.asarray(b, float) + 0.5
    a, b = a / a.sum(), b / b.sum()
    return float(np.sum((a - b) * np.log(a / b)))


def ajustar(c, x, y, tipo):
    kw = dict(name=c, solver="cp", min_bin_size=0.05, max_n_prebins=20)
    if tipo == "categorica":
        kw.update(dtype="categorical", cat_cutoff=0.01)
    else:
        kw.update(dtype="numerical", min_prebin_size=0.02)
    ob = OptimalBinning(monotonic_trend="auto_asc_desc", **kw).fit(x, y)
    tendencia = "auto_asc_desc"
    if ob.status != "OPTIMAL":
        ob = OptimalBinning(monotonic_trend=None, **kw).fit(x, y)
        tendencia = "nenhuma"
    return ob, tendencia


regras = []
for i in range(0, len(candidatas), 40):
    lote = candidatas[i:i + 40]
    # target e safra vêm na MESMA leitura das features: leituras separadas não garantem a ordem das linhas
    dados = pl.from_arrow(des.orderBy("case_id").select("target", "MONTH", *[F.col(f"`{c}`") for c in lote]).toArrow())
    y = dados["target"].to_numpy().astype(int)
    semestre1 = dados["MONTH"].to_numpy() <= SEMESTRE_1
    tb_total, tm_total = int((y == 0).sum()), int(y.sum())
    for c in lote:
        tipo = funil[c]["tipo"]
        serie = dados[c]
        if tipo == "categorica":
            x = np.array(serie.to_list(), dtype=object)
        else:
            x = serie.cast(pl.Float64).to_numpy()
        try:
            ob, tendencia = ajustar(c, x, y, tipo)
        except Exception as erro:  # noqa: BLE001
            funil[c].update({"etapa_saida": "4_binning", "motivo": f"falha no ajuste: {str(erro)[:150]}"})
            continue
        idx = ob.transform(x, metric="indices")         # bins normais 0..k-1; especiais/missing depois
        n_bins = len(ob.splits) + 1 if tipo == "numerica" else len(ob.splits)
        nulos = np.array([v is None for v in x]) if tipo == "categorica" else np.isnan(x)
        idx = np.where(nulos, -1, idx)
        # categorias raras / fora dos bins (grupo "outros" do optbinning): bin -2 com WoE próprio
        idx = np.where(~nulos & ((idx < 0) | (idx >= n_bins)), -2, idx)
        bins = list(range(n_bins)) + [-1, -2]
        cont = {b: (int(((idx == b) & (y == 0)).sum()), int(((idx == b) & (y == 1)).sum())) for b in bins}
        woe = {b: (woe_de_contagens(cont[b][0], cont[b][1], tb_total, tm_total) if sum(cont[b]) > 0 else 0.0) for b in bins}
        iv = sum(((cont[b][0] + 0.5) / (tb_total + 0.5) - (cont[b][1] + 0.5) / (tm_total + 0.5)) * woe[b]
                 for b in bins if sum(cont[b]) > 0)
        psi_s = psi([((idx == b) & semestre1).sum() for b in bins], [((idx == b) & ~semestre1).sum() for b in bins])
        if tipo == "categorica":
            splits = [[str(v) for v in grupo] for grupo in ob.splits]
        else:
            splits = [float(v) for v in ob.splits]
        regra = {
            "feature": c, "tipo": tipo, "status": ob.status, "tendencia": tendencia, "n_bins": n_bins,
            "splits": json.dumps(splits, ensure_ascii=False),
            "woe": json.dumps([woe[b] for b in range(n_bins)]), "woe_nulo": woe[-1], "woe_outros": woe[-2],
            "contagens": json.dumps([[cont[b][0], cont[b][1]] for b in bins]),
            "iv": iv, "psi_s1_s2": psi_s,
        }
        regras.append(regra)
        funil[c].update({"iv": iv, "psi_s1_s2": psi_s, "n_bins": n_bins})
        if iv < IV_MIN:
            funil[c].update({"etapa_saida": "4_binning", "motivo": f"IV do binning ótimo {iv:.4f} < {IV_MIN}"})
        elif psi_s > PSI_MAX:
            funil[c].update({"etapa_saida": "5_psi_des", "motivo": f"PSI 2019-S1 x S2 {psi_s:.3f} > {PSI_MAX}"})
    print(f"  binning {i + len(lote)}/{len(candidatas)}")

aprovadas = [r["feature"] for r in regras if funil[r["feature"]]["etapa_saida"] is None]
print(f"{len(aprovadas)} variáveis aprovadas nas etapas 1 a 5")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Gravação: regras, funil e base em WoE

# COMMAND ----------

agora = datetime.now(timezone.utc)
esq_regras = ("feature STRING, tipo STRING, status STRING, tendencia STRING, n_bins INT, splits STRING, woe STRING, "
              "woe_nulo DOUBLE, woe_outros DOUBLE, contagens STRING, iv DOUBLE, psi_s1_s2 DOUBLE")
campos_r = [p.split()[0] for p in esq_regras.split(", ")]
(spark.createDataFrame([tuple(r[k] for k in campos_r) for r in regras], esq_regras)
 .withColumn("gerado_em", F.lit(agora))
 .write.format("delta").mode("overwrite").option("overwriteSchema", "true").saveAsTable(T("ml", "binning_regras")))

esq_funil = ("feature STRING, conjunto STRING, tipo STRING, cobertura_des DOUBLE, dif_cobertura_s1_s2 DOUBLE, "
             "iv_decis DOUBLE, iv DOUBLE, psi_s1_s2 DOUBLE, n_bins INT, etapa_saida STRING, motivo STRING")
campos_f = [p.split()[0] for p in esq_funil.split(", ")]
(spark.createDataFrame([tuple(f.get(k) for k in campos_f) for f in funil.values()], esq_funil)
 .withColumn("gerado_em", F.lit(agora))
 .write.format("delta").mode("overwrite").option("overwriteSchema", "true").saveAsTable(T("ml", "funil_selecao")))


def expr_woe(r):
    """
    Aplica os bins e o WoE de uma regra em Spark, com a mesma lógica do ajuste e do pyfunc do 09:
    nulo (e NaN) -> woe_nulo; numéricas: primeiro corte s com x < s; categóricas: grupo que contém o
    valor, senão "outros". API de Column (isin), sem montar SQL em texto: valores com aspas ou barra
    invertida casam igual ao ajuste.
    """
    col = F.col(f"`{r['feature']}`")
    splits, woe = json.loads(r["splits"]), json.loads(r["woe"])
    if r["tipo"] == "numerica":
        x = col.cast("double")
        e = F.when(x.isNull() | F.isnan(x), F.lit(r["woe_nulo"]))
        for s, w in zip(splits, woe):
            e = e.when(x < F.lit(float(s)), F.lit(float(w)))
        e = e.otherwise(F.lit(float(woe[-1])))
    else:
        e = F.when(col.isNull(), F.lit(r["woe_nulo"]))
        for grupo, w in zip(splits, woe):
            e = e.when(col.isin(grupo), F.lit(float(w)))
        e = e.otherwise(F.lit(float(r["woe_outros"])))   # categoria rara ou não vista em DES: grupo "outros"
    return e.cast("double").alias(f"woe__{r['feature']}")


por_feature = {r["feature"]: r for r in regras}
base_woe = base.select(*SPINE, *[expr_woe(por_feature[c]) for c in aprovadas])
(base_woe.write.format("delta").mode("overwrite").option("overwriteSchema", "true").clusterBy("case_id")
 .saveAsTable(T("gold", "base_woe")))
spark.sql(f"COMMENT ON TABLE {T('gold', 'base_woe')} IS 'TCC V2 - WoE (ajustado em DES) das variáveis aprovadas no funil, todas as partições'")

resumo = {}
for f in funil.values():
    resumo[f["etapa_saida"] or "aprovada"] = resumo.get(f["etapa_saida"] or "aprovada", 0) + 1
print(json.dumps(resumo, indent=1))
dbutils.notebook.exit(json.dumps({"aprovadas": len(aprovadas), "funil": resumo}))
