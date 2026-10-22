# Databricks notebook source
# MAGIC %md
# MAGIC # 31 — Triagem com o `data_profiler` (skill `data-profiler`), base inteira em Spark
# MAGIC
# MAGIC Entrada: `tcc_gold.base_features` da V2 (1 linha por `case_id`, 1.217 features point-in-time).
# MAGIC
# MAGIC | Passo | Base | Por quê |
# MAGIC |---|---|---|
# MAGIC | `profile` | DES (70% de 2019), safra mensal | tipos, nulos, sentinelas, estabilidade e bad rate por safra |
# MAGIC | `poder_preditivo` | DES como referência, OOS como validação | IV/KS/Gini por binning ótimo, `gap_gini`, `cv_iv`, PSI das faixas, suspeita de vazamento |
# MAGIC | exportação | todas as partições, só as candidatas | correlação/VIF locais (Polars) e modelagem com o Yggdrasil |
# MAGIC
# MAGIC O holdout de 2020 (`particao = 'OOT'`; `periodo` OOT_A e OOT_B) **não entra em nenhuma decisão** daqui: só é exportado
# MAGIC para a avaliação final.
# MAGIC
# MAGIC Ajustes de configuração, todos explícitos:
# MAGIC - `pct_nulos_max_eleita=95`: na base de bureau, nulo é "sem registro na fonte" e carrega risco (`poder_do_nulo`);
# MAGIC   o padrão de 5% elegeria 9 de 210 variáveis no ensaio. 95% = cobertura mínima de 5%, o critério da etapa 1 da V2.
# MAGIC - `persistir=False`: o serverless (Spark Connect) não aceita `cache()`.
# MAGIC - Correlação fica para o passo local: no Spark o V de Cramér faz um `groupBy` por par e o Spearman usa `pyspark.ml`.

# COMMAND ----------

# MAGIC %pip install "data-profiler @ git+https://github.com/juli4n03/claude-agents.git@9e12ba9#subdirectory=claude/skills/data-profiler/pacote" "optbinning==1.0.0" "scikit-learn<1.8" "polars<2" openpyxl plotly --quiet

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Imports

# COMMAND ----------

import json
import time
from pathlib import Path

import data_profiler
import polars as pl
from data_profiler import PoderPreditivoConfig, ProfileConfig, poder_preditivo, profile
from pyspark.sql import functions as F

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Constantes

# COMMAND ----------

dbutils.widgets.text("catalogo", "workspace")
dbutils.widgets.text("schema_v3", "tcc_v3")
CATALOGO = dbutils.widgets.get("catalogo")
SCHEMA_V3 = f"{CATALOGO}.{dbutils.widgets.get('schema_v3')}"
BASE = f"{CATALOGO}.tcc_gold.base_features"
SCORES_V2 = f"{CATALOGO}.tcc_gold.dados_com_score"
VOLUME = f"/Volumes/{CATALOGO}/{dbutils.widgets.get('schema_v3')}/artefatos"
DIR_FASE = f"{VOLUME}/fase_3_1"

METADADOS = ["case_id", "date_decision", "MONTH", "WEEK_NUM", "target", "periodo", "particao"]
SAFRA_REFERENCIA = "2019-01"
# variáveis do contrato atual: entram na exportação mesmo sem poder preditivo (economia da fase 3.3)
ECONOMICAS = ["st__credamount_770A", "st__annuity_780A", "st__pmtnum_254L", "st__eir_270L", "st__credtype_322L",
              "st__disbursedcredamount_1113A", "st__downpmt_116A", "st__price_1097A"]

CFG_PROFILE = ProfileConfig(persistir=False, pct_nulos_max_eleita=95.0, spark_lote_variaveis=12)
CFG_PODER = PoderPreditivoConfig(metodo_binning="otimo", monotonicidade="auto", n_amostra_binning=150_000,
                                 importancia_multivariada=False, seed=20261022)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Funções auxiliares

# COMMAND ----------

def com_safra(sdf):
    """MONTH (inteiro AAAAMM) -> safra 'AAAA-MM', o formato que o data_profiler espera."""
    return sdf.withColumn("safra", F.format_string("%04d-%02d", (F.col("MONTH") / 100).cast("int"), F.col("MONTH") % 100))


def grava_polars(df: pl.DataFrame, nome: str) -> None:
    """Resultado pequeno do data_profiler -> parquet no Volume e tabela Delta em tcc_v3 (inteiros sem sinal viram Int64)."""
    df = df.with_columns(pl.col(c).cast(pl.Int64) for c, t in df.schema.items() if t in (pl.UInt8, pl.UInt16, pl.UInt32, pl.UInt64))
    df = df.with_columns(pl.col(c).cast(pl.String) for c, t in df.schema.items() if isinstance(t, (pl.List, pl.Struct, pl.Object)))
    df.write_parquet(f"{DIR_FASE}/{nome}.parquet")
    spark.createDataFrame(df.to_pandas()).write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(f"{SCHEMA_V3}.triagem_{nome}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Extração e triagem

# COMMAND ----------

spark.sql(f"CREATE SCHEMA IF NOT EXISTS {SCHEMA_V3} COMMENT 'TGB V3: skills de data science aplicadas sobre a base da V2'")
spark.sql(f"CREATE VOLUME IF NOT EXISTS {SCHEMA_V3}.artefatos COMMENT 'Artefatos da V3 (cortes, relatórios, exportações)'")
Path(DIR_FASE).mkdir(parents=True, exist_ok=True)

sdf_base = com_safra(spark.table(BASE))
features = [c for c in sdf_base.columns if c not in METADADOS + ["safra"]]
sdf_des = sdf_base.filter(F.col("particao") == "DES")
sdf_oos = sdf_base.filter(F.col("particao") == "OOS")
contagem = {r["particao"]: (r["casos"], r["maus"]) for r in
            sdf_base.groupBy("particao").agg(F.count("*").alias("casos"), F.sum("target").alias("maus")).collect()}

tempos = {}
t0 = time.time()
prof = profile(sdf_des, coluna_safra="safra", safra_referencia=SAFRA_REFERENCIA, target="target",
               ignorar=[c for c in METADADOS if c != "target"], config=CFG_PROFILE)
tempos["profile_min"] = round((time.time() - t0) / 60, 1)

t0 = time.time()
pp = poder_preditivo(sdf_des, "target", coluna_safra="safra", safra_referencia=SAFRA_REFERENCIA, df_validacao=sdf_oos,
                     profile_result=prof, config=CFG_PODER, profile_config=CFG_PROFILE)
tempos["poder_preditivo_min"] = round((time.time() - t0) / 60, 1)

resumo = pp.resumo
candidatas = resumo.filter(pl.col("recomendacao").is_in(["Selecionar", "Revisar"]))["variavel"].to_list()

# Gravação: tabelas pequenas (perfil e poder preditivo) e os cortes, que reaplicam o WoE em qualquer base
prof.to_parquet(f"{DIR_FASE}/profile")
for nome in ("resumo", "faixas", "por_safra"):
    grava_polars(getattr(pp, nome), f"poder_{nome}")
grava_polars(prof.resumo(), "profile_resumo")
Path(f"{DIR_FASE}/cortes.json").write_text(pp.cortes_json(), encoding="utf-8")
pp.to_excel(f"{DIR_FASE}/poder_preditivo.xlsx")

# Exportação para o trabalho local: metadados + candidatas + variáveis do contrato + PDs da V2, todas as partições
pds_v2 = [c for c in spark.table(SCORES_V2).columns if c.startswith("pd_") or c in ("score_scorecard", "faixa_scorecard")]
colunas_export = METADADOS + ["safra"] + sorted(set(candidatas) | {c for c in ECONOMICAS if c in features})
t0 = time.time()
(sdf_base.select(*colunas_export)
 .join(spark.table(SCORES_V2).select("case_id", *pds_v2), "case_id", "left")
 .orderBy("case_id")
 .write.mode("overwrite").parquet(f"{DIR_FASE}/base_candidatas"))
tempos["exportacao_min"] = round((time.time() - t0) / 60, 1)
n_export = spark.read.parquet(f"{DIR_FASE}/base_candidatas").count()

metadados = {"data_profiler": data_profiler.__version__, "claude_agents": "9e12ba9", "features": len(features),
             "candidatas": len(candidatas), "colunas_exportadas": len(colunas_export) + len(pds_v2),
             "linhas_exportadas": n_export, "contagem_particao": contagem, "tempos": tempos,
             "config_profile": json.loads(CFG_PROFILE.to_json()), "config_poder": {k: str(v) for k, v in vars(CFG_PODER).items()}}
Path(f"{DIR_FASE}/metadados.json").write_text(json.dumps(metadados, ensure_ascii=False, indent=1, default=str), encoding="utf-8")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5. Validações

# COMMAND ----------

assert set(contagem) == {"DES", "OOS", "OOT"}, f"partições inesperadas: {sorted(contagem)}"
assert sum(n for n, _ in contagem.values()) == n_export, "exportação mudou o número de casos"
assert sdf_base.select("case_id").distinct().count() == n_export, "grão quebrado: case_id repetido na base"
assert set(resumo["variavel"]) <= set(features), "resumo com variável que não é feature"
assert resumo.height > 0.9 * len(features), f"poder preditivo avaliou só {resumo.height} de {len(features)} features"
assert resumo["variavel"].is_unique().all(), "variável repetida no resumo"
assert len(candidatas) > 25, "menos candidatas que variáveis do scorecard da V2: conferir a eleição"
assert resumo.filter(pl.col("recomendacao") == "Selecionar").height > 0, "nenhuma variável selecionada"
assert not set(candidatas) & set(METADADOS), "metadado entrou como candidata"
print(json.dumps({k: metadados[k] for k in ("features", "candidatas", "linhas_exportadas", "tempos")}, ensure_ascii=False))
print(resumo.group_by("recomendacao").len().sort("recomendacao"))
print("suspeita de vazamento:", resumo.filter(pl.col("suspeita_vazamento")).height, "variáveis (investigar no passo local)")
dbutils.notebook.exit(json.dumps({k: metadados[k] for k in ("features", "candidatas", "linhas_exportadas", "tempos")}))
