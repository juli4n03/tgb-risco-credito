# Databricks notebook source
# MAGIC %md
# MAGIC # 04 — Perfil descritivo da bronze
# MAGIC
# MAGIC Análise descritiva de **todas as tabelas e variáveis** da bronze, gravada em `tcc_relatorios`.
# MAGIC Alimenta o relatório da Fase 1 (`Projeto_V2/documentacao/fase_1/`) e substitui os perfis em xlsx
# MAGIC da V1 (ENG-11, DS-19, DS-20).
# MAGIC
# MAGIC | Tabela | Grão | Conteúdo |
# MAGIC |---|---|---|
# MAGIC | `perfil_fontes` | fonte | linhas, casos, registros por caso, cobertura da população, taxa de maus em DES com/sem registro |
# MAGIC | `perfil_colunas` | fonte × coluna | tipo, nulos, distintos, posição e dispersão (numéricas), intervalo (datas), moda (categóricas) |
# MAGIC | `perfil_categorias` | fonte × coluna × valor | 10 valores mais frequentes de cada categórica/booleana |
# MAGIC | `perfil_datas_decisao` | fonte × coluna de data | distância (dias) entre a data e a `date_decision`: antes, no dia, depois |
# MAGIC | `cobertura_fonte_safra` | fonte × MONTH | % dos casos da safra com pelo menos um registro na fonte |
# MAGIC
# MAGIC **Uso do target:** só a taxa de maus em `DES` por presença de registro, que é descritiva e
# MAGIC calculada apenas na partição de desenvolvimento. Nenhuma estatística olha OOS ou OOT.
# MAGIC
# MAGIC Percentis com `percentile_approx(..., 10000)`. A V1 usava acurácia 8, o que tornava os
# MAGIC percentis inúteis (DS-19).

# COMMAND ----------

from datetime import datetime, timezone

from pyspark.sql import Window
from pyspark.sql import functions as F

import tcc_config as cfg

dbutils.widgets.text("catalogo", cfg.CATALOGO)
dbutils.widgets.text("prefixo_schema", cfg.PREFIXO_SCHEMA)
dbutils.widgets.text("fontes", "todas")

catalogo = dbutils.widgets.get("catalogo")
prefixo = dbutils.widgets.get("prefixo_schema")
fontes = cfg.resolver_fontes(dbutils.widgets.get("fontes"))

spine = spark.table(cfg.tabela("silver", "spine", catalogo, prefixo)).select(
    "case_id", "date_decision", "MONTH", "particao", "target"
)
dicionario = cfg.carregar_dicionario()
agora = datetime.now(timezone.utc)

CHAVES = {"case_id", "num_group1", "num_group2"}
TIPOS_NUMERICOS = {"double", "float", "bigint", "int", "smallint", "tinyint"}
QUANTIS = [0.01, 0.05, 0.25, 0.50, 0.75, 0.95, 0.99]
ROTULOS_QUANTIS = ["p01", "p05", "p25", "p50", "p75", "p95", "p99"]


def papel(coluna, tipo):
    if coluna in CHAVES:
        return "chave"
    if tipo == "date":
        return "data"
    if tipo == "boolean":
        return "booleana"
    if tipo == "string":
        return "categorica"
    if tipo.startswith("decimal") or tipo in TIPOS_NUMERICOS:
        return "numerica"
    return "outra"

# COMMAND ----------

# MAGIC %md
# MAGIC ## Estatísticas por coluna (uma passada por tabela)

# COMMAND ----------

def perfil_colunas(fonte, df):
    tipos = df.dtypes
    linhas = df.count()
    exprs = []
    for c, t in tipos:
        p = papel(c, t)
        col = F.col(f"`{c}`")
        exprs += [F.count(col).alias(f"{c}__nn"), F.approx_count_distinct(col).alias(f"{c}__dist")]
        if p == "numerica":
            exprs += [
                F.min(col).cast("double").alias(f"{c}__min"),
                F.max(col).cast("double").alias(f"{c}__max"),
                F.avg(col).alias(f"{c}__media"),
                F.stddev(col).alias(f"{c}__desvio"),
                F.percentile_approx(col.cast("double"), QUANTIS, 10000).alias(f"{c}__q"),
                F.sum(F.when(col == 0, 1).otherwise(0)).alias(f"{c}__zeros"),
                F.sum(F.when(col < 0, 1).otherwise(0)).alias(f"{c}__neg"),
            ]
        elif p == "data":
            exprs += [
                F.min(col).cast("string").alias(f"{c}__dmin"),
                F.max(col).cast("string").alias(f"{c}__dmax"),
                F.percentile_approx(F.unix_date(col), [0.5], 10000).alias(f"{c}__dq"),
            ]
    r = df.agg(*exprs).first().asDict()

    # Moda das categóricas/booleanas sai de perfil_categorias (rank 1); aqui só as métricas de linha.
    saida = []
    for ordem, (c, t) in enumerate(tipos, start=1):
        p = papel(c, t)
        nn = r[f"{c}__nn"]
        linha = {
            "fonte": fonte, "coluna": c, "ordem": ordem, "tipo": t, "papel": p,
            "descricao": dicionario.get(c), "linhas": linhas, "nao_nulos": nn,
            "pct_nulos": (1 - nn / linhas) if linhas else None,
            "distintos_aprox": r[f"{c}__dist"],
        }
        if p == "numerica":
            q = r[f"{c}__q"] or [None] * len(QUANTIS)
            linha.update({
                "minimo": r[f"{c}__min"], "maximo": r[f"{c}__max"],
                "media": r[f"{c}__media"], "desvio": r[f"{c}__desvio"],
                "pct_zeros": r[f"{c}__zeros"] / nn if nn else None,
                "pct_negativos": r[f"{c}__neg"] / nn if nn else None,
                **dict(zip(ROTULOS_QUANTIS, [float(v) if v is not None else None for v in q])),
            })
        elif p == "data":
            dq = r[f"{c}__dq"]
            linha.update({
                "data_min": r[f"{c}__dmin"], "data_max": r[f"{c}__dmax"],
                "data_p50": str(datetime.fromordinal(719163 + int(dq[0])).date()) if dq and dq[0] is not None else None,
            })
        saida.append(linha)
    return saida

# COMMAND ----------

# MAGIC %md
# MAGIC ## Valores mais frequentes (categóricas e booleanas)
# MAGIC
# MAGIC Uma única agregação por tabela: as colunas são empilhadas em pares `(coluna, valor)` com
# MAGIC `explode` e contadas num `groupBy`. A V1 fazia um `groupBy().orderBy().limit(1).collect()`
# MAGIC por coluna.

# COMMAND ----------

def perfil_categorias(fonte, df, top=10):
    cats = [c for c, t in df.dtypes if papel(c, t) in ("categorica", "booleana")]
    if not cats:
        return None
    pares = F.explode(F.array(*[
        F.struct(F.lit(c).alias("coluna"), F.col(f"`{c}`").cast("string").alias("valor")) for c in cats
    ])).alias("par")
    contagem = (
        df.select(pares).select("par.coluna", "par.valor")
        .where(F.col("valor").isNotNull())
        .groupBy("coluna", "valor").agg(F.count(F.lit(1)).alias("frequencia"))
    )
    w_rank = Window.partitionBy("coluna").orderBy(F.desc("frequencia"), F.asc("valor"))
    w_total = Window.partitionBy("coluna")
    return (
        contagem
        .withColumn("pct", F.col("frequencia") / F.sum("frequencia").over(w_total))
        .withColumn("rank", F.row_number().over(w_rank))
        .where(F.col("rank") <= top)
        .select(F.lit(fonte).alias("fonte"), "coluna", "rank", "valor", "frequencia", "pct")
    )

# COMMAND ----------

# MAGIC %md
# MAGIC ## Fonte × população: registros por caso, cobertura por safra e datas × decisão

# COMMAND ----------

def perfil_fonte(fonte, df):
    por_caso = df.groupBy("case_id").agg(F.count(F.lit(1)).alias("registros"))
    junto = spine.join(por_caso, "case_id", "left").withColumn("tem", F.col("registros").isNotNull())

    r = junto.agg(
        F.sum(F.col("tem").cast("int")).alias("casos_spine"),
        F.avg("registros").alias("reg_media"),
        F.percentile_approx("registros", [0.5, 0.95], 10000).alias("reg_q"),
        F.max("registros").alias("reg_max"),
        F.avg(F.when((F.col("particao") == "DES") & F.col("tem"), F.col("target"))).alias("maus_des_com"),
        F.avg(F.when((F.col("particao") == "DES") & ~F.col("tem"), F.col("target"))).alias("maus_des_sem"),
    ).first()

    gerais = df.agg(
        F.count(F.lit(1)).alias("linhas"),
        F.countDistinct("case_id").alias("casos"),
        *([F.max("num_group1").alias("max_g1")] if "num_group1" in df.columns else [F.lit(None).alias("max_g1")]),
        *([F.max("num_group2").alias("max_g2")] if "num_group2" in df.columns else [F.lit(None).alias("max_g2")]),
    ).first()

    papeis = [papel(c, t) for c, t in df.dtypes]
    resumo = {
        "fonte": fonte, "linhas": gerais["linhas"], "colunas": len(df.columns), "casos": gerais["casos"],
        "casos_na_spine": r["casos_spine"], "pct_populacao": r["casos_spine"] / cfg.CASOS_TRAIN_BASE,
        "registros_por_caso_media": r["reg_media"],
        "registros_por_caso_p50": float(r["reg_q"][0]) if r["reg_q"] else None,
        "registros_por_caso_p95": float(r["reg_q"][1]) if r["reg_q"] else None,
        "registros_por_caso_max": r["reg_max"],
        "max_num_group1": gerais["max_g1"], "max_num_group2": gerais["max_g2"],
        "n_numericas": papeis.count("numerica"), "n_categoricas": papeis.count("categorica"),
        "n_datas": papeis.count("data"), "n_booleanas": papeis.count("booleana"),
        "taxa_maus_des_com_registro": r["maus_des_com"], "taxa_maus_des_sem_registro": r["maus_des_sem"],
    }

    cobertura = (
        junto.groupBy("MONTH")
        .agg(F.count(F.lit(1)).alias("casos_safra"), F.sum(F.col("tem").cast("int")).alias("casos_com_registro"))
        .withColumn("pct_cobertura", F.col("casos_com_registro") / F.col("casos_safra"))
        .select(F.lit(fonte).alias("fonte"), "MONTH", "casos_safra", "casos_com_registro", "pct_cobertura")
    )
    return resumo, cobertura


def perfil_datas_decisao(fonte, df):
    datas = [c for c, t in df.dtypes if t == "date" and c != "date_decision"]
    if not datas:
        return []
    base = df.select("case_id", *[f"`{c}`" for c in datas]).join(
        spine.select("case_id", F.col("date_decision").alias("__dd")), "case_id", "inner"
    )
    exprs = []
    for c in datas:
        dif = F.datediff(F.col(f"`{c}`"), F.col("__dd"))
        exprs += [
            F.count(dif).alias(f"{c}__nn"),
            F.sum(F.when(dif < 0, 1).otherwise(0)).alias(f"{c}__antes"),
            F.sum(F.when(dif == 0, 1).otherwise(0)).alias(f"{c}__dia"),
            F.sum(F.when(dif > 0, 1).otherwise(0)).alias(f"{c}__depois"),
            F.min(dif).alias(f"{c}__min"), F.max(dif).alias(f"{c}__max"),
            F.percentile_approx(dif, QUANTIS, 10000).alias(f"{c}__q"),
        ]
    r = base.agg(*exprs).first().asDict()
    saida = []
    for c in datas:
        nn = r[f"{c}__nn"]
        q = r[f"{c}__q"] or [None] * len(QUANTIS)
        saida.append({
            "fonte": fonte, "coluna": c, "nao_nulos": nn,
            "pct_antes": r[f"{c}__antes"] / nn if nn else None,
            "pct_mesmo_dia": r[f"{c}__dia"] / nn if nn else None,
            "pct_depois": r[f"{c}__depois"] / nn if nn else None,
            "dias_min": r[f"{c}__min"], "dias_max": r[f"{c}__max"],
            **{f"dias_{k}": (int(v) if v is not None else None) for k, v in zip(ROTULOS_QUANTIS, q)},
        })
    return saida

# COMMAND ----------

# MAGIC %md
# MAGIC ## Execução e gravação
# MAGIC
# MAGIC Cada tabela de perfil é regravada só nas linhas das fontes processadas (`replaceWhere`),
# MAGIC então rodar com `fontes=deposit_1` atualiza só `deposit_1`.

# COMMAND ----------

ESQUEMAS = {
    "perfil_colunas": """fonte STRING, coluna STRING, ordem INT, tipo STRING, papel STRING, descricao STRING,
        linhas BIGINT, nao_nulos BIGINT, pct_nulos DOUBLE, distintos_aprox BIGINT,
        minimo DOUBLE, p01 DOUBLE, p05 DOUBLE, p25 DOUBLE, p50 DOUBLE, p75 DOUBLE, p95 DOUBLE, p99 DOUBLE,
        maximo DOUBLE, media DOUBLE, desvio DOUBLE, pct_zeros DOUBLE, pct_negativos DOUBLE,
        data_min STRING, data_p50 STRING, data_max STRING, gerado_em TIMESTAMP""",
    "perfil_fontes": """fonte STRING, linhas BIGINT, colunas INT, casos BIGINT, casos_na_spine BIGINT,
        pct_populacao DOUBLE, registros_por_caso_media DOUBLE, registros_por_caso_p50 DOUBLE,
        registros_por_caso_p95 DOUBLE, registros_por_caso_max BIGINT, max_num_group1 BIGINT,
        max_num_group2 BIGINT, n_numericas INT, n_categoricas INT, n_datas INT, n_booleanas INT,
        taxa_maus_des_com_registro DOUBLE, taxa_maus_des_sem_registro DOUBLE, gerado_em TIMESTAMP""",
    "perfil_datas_decisao": """fonte STRING, coluna STRING, nao_nulos BIGINT, pct_antes DOUBLE,
        pct_mesmo_dia DOUBLE, pct_depois DOUBLE, dias_min INT, dias_p01 INT, dias_p05 INT, dias_p25 INT,
        dias_p50 INT, dias_p75 INT, dias_p95 INT, dias_p99 INT, dias_max INT, gerado_em TIMESTAMP""",
}


def gravar(nome, linhas_ou_df):
    destino = cfg.tabela("relatorios", nome, catalogo, prefixo)
    if isinstance(linhas_ou_df, list):
        esquema = ESQUEMAS[nome]
        campos = [p.strip().split()[0] for p in esquema.replace("\n", " ").split(",")]
        df = spark.createDataFrame(
            [tuple({**l, "gerado_em": agora}.get(c) for c in campos) for l in linhas_ou_df], esquema
        )
    else:
        df = linhas_ou_df.withColumn("gerado_em", F.lit(agora))
    escrita = df.write.format("delta").mode("overwrite")
    if spark.catalog.tableExists(destino):
        lista = ", ".join(f"'{f}'" for f in fontes)
        escrita = escrita.option("replaceWhere", f"fonte IN ({lista})")
    escrita.saveAsTable(destino)
    print(f"  {destino}: {df.count():,} linhas")


todas_colunas, todas_fontes, todas_datas, categorias, coberturas = [], [], [], [], []
for fonte in fontes:
    df = spark.table(cfg.tabela("bronze", fonte, catalogo, prefixo))
    print(f"perfil: {fonte}")
    todas_colunas += perfil_colunas(fonte, df)
    resumo, cobertura = perfil_fonte(fonte, df)
    todas_fontes.append(resumo)
    coberturas.append(cobertura)
    todas_datas += perfil_datas_decisao(fonte, df)
    cat = perfil_categorias(fonte, df)
    if cat is not None:
        categorias.append(cat)

# COMMAND ----------

def unir(dfs):
    out = dfs[0]
    for d in dfs[1:]:
        out = out.unionByName(d)
    return out


gravar("perfil_colunas", todas_colunas)
gravar("perfil_fontes", todas_fontes)
gravar("perfil_datas_decisao", todas_datas)
gravar("cobertura_fonte_safra", unir(coberturas))
gravar("perfil_categorias", unir(categorias))

# COMMAND ----------

display(spark.table(cfg.tabela("relatorios", "perfil_fontes", catalogo, prefixo)).orderBy(F.desc("linhas")))
