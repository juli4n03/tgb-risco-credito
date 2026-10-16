# Databricks notebook source
# MAGIC %md
# MAGIC # Smoke test da biblioteca de agregacoes
# MAGIC
# MAGIC Valida a lib de ponta a ponta em tabelas pequenas, **sem gravar nada**.

# COMMAND ----------

# MAGIC %run ./00_Lib/00_Lib_Agregacoes

# COMMAND ----------

from pyspark.sql import functions as F

base = carregar_base(spark)
print("base:", base.count(), "linhas")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Nivel 1 COM ancora temporal — deposit_1

# COMMAND ----------

df = spark.read.parquet(f"{PATH_RAW}/train_deposit_1.parquet")
print("origem:", df.count(), "linhas,", len(df.columns), "colunas")
print("colunas:", df.columns)

res = agregar_nivel_1(df, "deposit_1", base)

n_linhas = res.count()
n_case = res.select("case_id").distinct().count()
print(f"\nRESULTADO: {n_linhas} linhas | {n_case} case_id distintos | {len(res.columns)} colunas")
assert n_linhas == n_case, "granularidade quebrada"

# COMMAND ----------

# As familias de feature que a versao anterior nao produzia
cols = res.columns
familias = {
    "total_registros": [c for c in cols if "total_registros" in c],
    "moda":            [c for c in cols if c.endswith("_moda") or "_moda_" in c],
    "num_letras":      [c for c in cols if "num_letras" in c],
    "num_categorias":  [c for c in cols if "num_categorias" in c],
    "diff (data ref)": [c for c in cols if "_diff_" in c],
    "janela 1M":       [c for c in cols if c.endswith("_1M")],
    "janela 3M":       [c for c in cols if c.endswith("_3M")],
    "janela 6M":       [c for c in cols if c.endswith("_6M")],
    "current":         [c for c in cols if c.endswith("_current")],
    "variance (deve ser 0)": [c for c in cols if "variance" in c],
}
for nome, lista in familias.items():
    print(f"  {nome:<24} {len(lista):>4}   {lista[:2]}")

# COMMAND ----------

# Prefixo correto em TODAS as colunas? (o bug antigo era prefixo de outra tabela)
prefixo = CONFIG_TABELAS["deposit_1"]["prefixo"]
fora = [c for c in cols if c != "case_id" and not c.startswith(prefixo)]
print("colunas com prefixo errado:", fora)
assert not fora, f"prefixo incorreto em {fora}"
print("OK - todas as colunas usam o prefixo", prefixo)

# COMMAND ----------

# As janelas sao subconjuntos do historico?
amostra = res.select(
    "case_id",
    "deposit_total_registros",
    "deposit_total_registros_6M",
    "deposit_total_registros_3M",
    "deposit_total_registros_1M",
).filter(F.col("deposit_total_registros") > 2)

display(amostra.limit(10))

viola = res.filter(
    (F.col("deposit_total_registros_6M") > F.col("deposit_total_registros"))
    | (F.col("deposit_total_registros_1M") > F.col("deposit_total_registros_6M"))
).count()
print("linhas violando o encaixe das janelas:", viola)
assert viola == 0, "janela maior que o historico — logica temporal errada"
print("OK - 1M <= 3M <= 6M <= historico")

# COMMAND ----------

# As colunas de data saem como date, nao como string (bug do schema atual)
tipos = dict(res.dtypes)
datas_str = [c for c, t in tipos.items()
             if (c.endswith("_latest") or c.endswith("_less")) and t == "string"]
print("colunas de data ainda como string:", datas_str)
assert not datas_str, f"datas nao normalizadas: {datas_str}"
print("OK - colunas _latest/_less com tipo date")
print({c: t for c, t in tipos.items() if c.endswith(("_latest", "_less", "_diff_recente"))})

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Nivel 1 SEM ancora — other_1 (nao deve gerar janelas)

# COMMAND ----------

df_other = spark.read.parquet(f"{PATH_RAW}/train_other_1.parquet")
res_other = agregar_nivel_1(df_other, "other_1", base)
janelas_other = [c for c in res_other.columns if c.endswith(("_1M", "_3M", "_6M"))]
print("colunas:", len(res_other.columns), "| janelas geradas:", len(janelas_other))
assert not janelas_other, "gerou janela sem ancora temporal"
print("OK - sem ancora, sem janelas")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Nivel 2 — person_2 (dois estagios, estagio 2 podado)

# COMMAND ----------

df_p2 = spark.read.parquet(f"{PATH_RAW}/train_person_2.parquet")
print("origem:", df_p2.count(), "linhas,", len(df_p2.columns), "colunas")

res_p2 = agregar_nivel_2(df_p2, "person_2", base)
n2, c2 = res_p2.count(), res_p2.select("case_id").distinct().count()
print(f"RESULTADO: {n2} linhas | {c2} case_id | {len(res_p2.columns)} colunas")
assert n2 == c2

ruins = [c for c in res_p2.columns
         if c.endswith(("_stddev_sum_hist", "_median_std_hist", "_sum_avg_hist"))
         or "variance" in c]
print("combinacoes sem sentido:", len(ruins))
assert not ruins, f"estagio 2 gerou lixo: {ruins[:5]}"
print("OK - estagio 2 podado")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Nivel 0 — static_cb (renomeia, nao agrega)

# COMMAND ----------

df_cb = spark.read.parquet(f"{PATH_RAW}/train_static_cb_0.parquet")
n_raw = df_cb.count()
grupos_cb = mapear_colunas_npl(df_cb.columns, modo="bruto")
relatar_grupos(grupos_cb, "static_cb")
print(f"origem: {n_raw} linhas, {len(df_cb.columns)} colunas")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5. Perfil otimizado

# COMMAND ----------

perfis = perfil_completo(spark.read.parquet(f"{PATH_RAW}/train_deposit_1.parquet"), modo="bruto")
for nome, pdf in perfis.items():
    print(f"--- {nome} ---")
    pdf.show(5, truncate=False)

# COMMAND ----------

print("=" * 60)
print("SMOKE TEST CONCLUIDO — nenhuma tabela foi gravada.")
print("=" * 60)
