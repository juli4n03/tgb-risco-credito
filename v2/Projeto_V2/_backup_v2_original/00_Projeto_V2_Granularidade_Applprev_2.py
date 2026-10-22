# Databricks notebook source
# MAGIC %md
# MAGIC <h1> Importando pacotes

# COMMAND ----------

# Imports essenciais do PySpark
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.functions import count, col, sum, round, when
from pyspark.sql.functions import expr, array, struct, col, explode, regexp_extract
from pyspark.sql import DataFrame 
from pyspark.sql.window import Window
from datetime import datetime, date
from pyspark.sql.types import (StructType, StructField, StringType, IntegerType, 
                              LongType, FloatType, DoubleType, DecimalType, 
                              DateType, TimestampType, NumericType, BooleanType)

# Imports para manipulação de arquivos e paths
from pathlib import Path
import os
import glob

# Imports para visualização e análise de dados
import pandas as pd
import matplotlib.pyplot as plt

from typing import List, Dict, Optional, Union, Tuple

# Configurações gerais
import logging
import warnings
import re
import sys

from functools import reduce

# COMMAND ----------

# MAGIC %md
# MAGIC <H1>  Iniciando Spark 

# COMMAND ----------

spark = SparkSession.builder \
    .appName("Applprev_2_agg") \
    .config("spark.driver.memory", "8g") \
    .config("spark.executor.memory", "8g") \
    .config("spark.sql.files.maxPartitionBytes", "128MB") \
    .config("spark.sql.shuffle.partitions", "200") \
    .config("spark.driver.maxResultSize", "2g") \
    .config("spark.network.timeout", "800s") \
    .config("spark.executor.heartbeatInterval", "60s") \
    .config("spark.driver.port", "50001") \
    .config("spark.driver.host", "localhost") \
    .config("spark.dynamicAllocation.enabled", "false") \
    .getOrCreate()


# COMMAND ----------

# MAGIC %md
# MAGIC <h1> Funções

# COMMAND ----------

def profile_numeric_columns(df, numeric_cols):
    """
    Realiza o perfilamento de colunas numéricas.
    Retorna: DataFrame com métricas nas linhas e colunas originais no topo.
    """
    # Lista de expressões de agregação para otimizar o processamento em um único scan
    stats_exprs = []
    for c in numeric_cols:
        # Percentis aproximados para performance (precisão de 10000)
        percentiles = F.expr(f"percentile_approx({c}, array(0.25, 0.5, 0.75), 10000)")
        
        stats_exprs.extend([
            F.count(F.col(c)).alias(f"{c}_count"),
            F.mean(F.col(c)).alias(f"{c}_mean"),
            F.stddev(F.col(c)).alias(f"{c}_stddev"),
            F.min(F.col(c)).alias(f"{c}_min"),
            F.max(F.col(c)).alias(f"{c}_max"),
            F.variance(F.col(c)).alias(f"{c}_variance"),
            percentiles.alias(f"{c}_perc"),
            F.sum(F.when(F.col(c).isNull(), 1).otherwise(0)).alias(f"{c}_null_count")
        ])

    summary_df = df.select(stats_exprs).collect()[0]
    total_rows = df.count()

    # Estruturação dos resultados
    final_data = []
    metrics = ["count", "mean", "stddev", "min", "max", "variance", "p25", "p50", "p75", "iqr", "lower_bound", "upper_bound", "null_count", "null_percentage"]

    for c in numeric_cols:
        res = summary_df.asDict()
        p25, p50, p75 = res[f"{c}_perc"]
        iqr = p75 - p25
        lower = p25 - (1.5 * iqr)
        upper = p75 + (1.5 * iqr)
        null_count = res[f"{c}_null_count"]
        
        col_metrics = [
            res[f"{c}_count"], res[f"{c}_mean"], res[f"{c}_stddev"], res[f"{c}_min"], 
            res[f"{c}_max"], res[f"{c}_variance"], p25, p50, p75, iqr, 
            lower, upper, null_count, (null_count / total_rows) * 100
        ]
        final_data.append(col_metrics)

    # Transpondo para o formato solicitado (Métricas nas linhas, Colunas nas colunas)
    spark = SparkSession.builder.getOrCreate()
    # Inversão da lógica para criação do DF transposto
    transposed_data = []
    for i, m in enumerate(metrics):
        row = [m] + [final_data[j][i] for j in range(len(numeric_cols))]
        transposed_data.append(row)

    return spark.createDataFrame(transposed_data, ["metric"] + numeric_cols)

def profile_categorical_columns(df, categorical_cols):
    """
    Realiza o perfilamento de colunas categóricas.
    Retorna: DataFrame com colunas categóricas nas linhas e métricas nas colunas.
    """
    total_rows = df.count()
    results = []

    for c in categorical_cols:
        # Contagens básicas e nulos (incluindo strings vazias)
        basic_stats = df.select(
            F.count(F.col(c)).alias("count"),
            F.countDistinct(F.col(c)).alias("distinct_count"),
            F.min(F.length(F.col(c))).alias("min_length"),
            F.max(F.length(F.col(c))).alias("max_length"),
            F.sum(F.when(F.col(c).isNull() | (F.col(c) == ""), 1).otherwise(0)).alias("null_count")
        ).collect()[0]

        # Categoria mais frequente
        mode_info = df.groupBy(c).count().orderBy(F.desc("count")).limit(1).collect()
        most_freq = mode_info[0][0] if mode_info else None
        freq_val = mode_info[0][1] if mode_info else 0

        results.append((
            c, 
            basic_stats["count"], 
            basic_stats["distinct_count"], 
            str(most_freq), 
            freq_val, 
            basic_stats["min_length"], 
            basic_stats["max_length"], 
            basic_stats["null_count"], 
            (basic_stats["null_count"] / total_rows) * 100
        ))

    schema = ["column", "count", "distinct_count", "most_frequent_category", "frequency_of_most_frequent", "min_length", "max_length", "null_count", "null_percentage"]
    return df.sparkSession.createDataFrame(results, schema)

def profile_date_columns(df, date_cols):
    """
    Realiza o perfilamento de colunas de data.
    Retorna: (Métricas Gerais DF, Séries Temporais DF)
    """
    total_rows = df.count()
    general_results = []
    ts_results = []

    for c in date_cols:
        # Métricas Gerais
        stats = df.select(
            F.count(F.col(c)).alias("count"),
            F.countDistinct(F.col(c)).alias("distinct_count"),
            F.min(F.col(c)).alias("min_date"),
            F.max(F.col(c)).alias("max_date"),
            F.sum(F.when(F.col(c).isNull(), 1).otherwise(0)).alias("null_count")
        ).collect()[0]

        # Cálculo do time span
        if stats["min_date"] and stats["max_date"]:
            span = (stats["max_date"] - stats["min_date"]).days
        else:
            span = None

        general_results.append((
            c, stats["count"], stats["distinct_count"], stats["min_date"], 
            stats["max_date"], span, stats["null_count"], (stats["null_count"] / total_rows) * 100
        ))

        # Estatística adicional: Volumetria por Ano/Mês
        ts_count = df.withColumn("year", F.year(F.col(c))) \
                     .withColumn("month", F.month(F.col(c))) \
                     .groupBy("year", "month") \
                     .agg(F.count("*").alias("count")) \
                     .withColumn("column_source", F.lit(c)) \
                     .orderBy("year", "month")
        
        ts_results.append(ts_count)

    # Union de todos os DataFrames de séries temporais
    final_ts_df = reduce(lambda df1, df2: df1.union(df2), ts_results)

    general_schema = ["column", "count", "distinct_count", "min_date", "max_date", "time_span_days", "null_count", "null_percentage"]
    final_general_df = df.sparkSession.createDataFrame(general_results, general_schema)

    return final_general_df, final_ts_df

# COMMAND ----------

def mapear_colunas(colunas):
    # Dicionário para guardar as listas
    grupos = {"numericas": [], "categoricas": [], "datas": [], "outras": []}
    
    # Regras de sufixo do Home Credit
    regras = {
        'P': 'numericas', 
        'A': 'numericas', 
        'T': 'numericas',
        'D': 'datas',
        'M': 'categoricas', 
        'L': 'categoricas'
    }
    
    for col in colunas:
        sufixo = col[-1].upper() # Pega a última letra (NPL)
        tipo = regras.get(sufixo, "outras")
        grupos[tipo].append(col)
        
    return grupos

def mapear_colunas_agg(colunas):
    grupos = {"numericas": [], "categoricas": [], "datas": [], "outras": []}
    
    regras = {
        'P': 'numericas', 'A': 'numericas', 'T': 'numericas',
        'D': 'datas',
        'M': 'categoricas', 'L': 'categoricas'
    }
    
    for col in colunas:
        # Usamos uma expressão regular para encontrar a letra NPL (letra maiúscula isolada)
        # Ela procura uma letra maiúscula que venha antes de um número ou sublinhado
        match = re.search(r'([PADTML])(_|$)', col)
        
        if match:
            letra_npl = match.group(1)
            tipo = regras.get(letra_npl, "outras")
            grupos[tipo].append(col)
        else:
            grupos["outras"].append(col)
            
    return grupos

# COMMAND ----------

# MAGIC %md
# MAGIC <h1> train_applprev_2

# COMMAND ----------

train_applprev = spark.read.parquet(
    "/Volumes/workspace/00_dados/v2_projeto/parquet_files/train/train_applprev_2.parquet"
)

print(f"Linhas: {train_applprev.count()}, Colunas: {len(train_applprev.columns)}\n")

grupos = mapear_colunas(train_applprev.columns)

print(f"Variáveis Númericas: {len(grupos['numericas'])}\n")
print(f"{grupos['numericas']}\n")

print(f"Variáveis Categóricas: {len(grupos['categoricas'])}\n")
print(f"{grupos['categoricas']}\n")

print(f"Variáveis de Data: {len(grupos['datas'])}\n")
print(f"{grupos['datas']}\n")

print(f"Variáveis Outras: {len(grupos['outras'])}\n")
print(f"{grupos['outras']}\n")

#train_applprev.printSchema()


# COMMAND ----------

# MAGIC %md
# MAGIC <h1> Agregações

# COMMAND ----------

# --- ESTÁGIO 1: Agregar por num_group2 para cada num_group1
expressoes_estagio1 = []
colunas_chave = ['case_id', 'num_group1', 'num_group2']

for col in grupos['numericas']:
    if col not in colunas_chave:
        expressoes_estagio1.append(F.mean(col).alias(f"applprev_{col}_mean"))
        expressoes_estagio1.append(F.max(col).alias(f"applprev_{col}_max"))
        expressoes_estagio1.append(F.min(col).alias(f"applprev_{col}_min"))
        expressoes_estagio1.append(F.stddev(col).alias(f"applprev_{col}_stddev"))
        expressoes_estagio1.append(F.variance(col).alias(f"applprev_{col}_variance"))
        expressoes_estagio1.append(F.sum(col).alias(f"applprev_{col}_sum"))
        expressoes_estagio1.append(F.expr(f"percentile_approx({col}, 0.5)").alias(f"applprev_{col}_median"))

for col in grupos['categoricas']:
    if col not in colunas_chave:
        expressoes_estagio1.append(F.countDistinct(col).alias(f"applprev_{col}_unique_count"))

for col in grupos['datas']:
    if col not in colunas_chave:
        expressoes_estagio1.append(F.max(col).alias(f"applprev_{col}_latest"))
        expressoes_estagio1.append(F.min(col).alias(f"applprev_{col}_less"))
        expressoes_estagio1.append(F.datediff(F.max(col), F.min(col)).alias(f"applprev_{col}_amplitude"))

applprev_nivel_1 = train_applprev.groupBy("case_id", "num_group1").agg(*expressoes_estagio1)

# COMMAND ----------

applprev_nivel_1.printSchema()

# print(f"Linhas: {applprev_nivel_1.count()}, Colunas: {len(applprev_nivel_1.columns)}\n")

# grupos_agg = mapear_colunas_agg(applprev_nivel_1.columns)

# print(f"Variáveis Númericas: {len(grupos_agg['numericas'])}\n")
# print(f"{grupos_agg['numericas']}\n")

# print(f"Variáveis Categóricas: {len(grupos_agg['categoricas'])}\n")
# print(f"{grupos_agg['categoricas']}\n")

# print(f"Variáveis de Data: {len(grupos_agg['datas'])}\n")
# print(f"{grupos_agg['datas']}\n")

# print(f"Variáveis Outras: {len(grupos_agg['outras'])}\n")
# print(f"{grupos_agg['outras']}\n")

# COMMAND ----------

# --- ESTÁGIO 2: Agregar num_group1 para cada (case_id)

expressoes_estagio2 = []
colunas_estagio1 = [col for col in applprev_nivel_1.columns if col not in ['case_id', 'num_group1']]

for col in colunas_estagio1:
    if not col.endswith(('_latest', '_less', '_amplitude')):
        expressoes_estagio2.extend([
            F.mean(col).alias(f"{col}_avg_hist"),
            F.max(col).alias(f"{col}_max_hist"),
            F.min(col).alias(f"{col}_min_hist"),
            F.stddev(col).alias(f"{col}_std_hist"),
            F.sum(col).alias(f"{col}_sum_hist"),
            F.expr(f"percentile_approx({col}, 0.5)").alias(f"{col}_median_hist")
        ])
    
    else:
        expressoes_estagio2.append(F.max(col).alias(f"{col}_final"))
        expressoes_estagio2.append(F.min(col).alias(f"{col}_inicial"))

applprev_nivel_0 = applprev_nivel_1.groupBy("case_id").agg(*expressoes_estagio2)

# COMMAND ----------

applprev_nivel_0.printSchema()

# COMMAND ----------


print(f"Linhas: {applprev_nivel_0.count()}, Colunas: {len(applprev_nivel_0.columns)}\n")

grupos_agg = mapear_colunas_agg(applprev_nivel_0.columns)

print(f"Variáveis Númericas: {len(grupos_agg['numericas'])}\n")
#print(f"{grupos_agg['numericas']}\n")

print(f"Variáveis Categóricas: {len(grupos_agg['categoricas'])}\n")
#print(f"{grupos_agg['categoricas']}\n")

print(f"Variáveis de Data: {len(grupos_agg['datas'])}\n")
#print(f"{grupos_agg['datas']}\n")

print(f"Variáveis Outras: {len(grupos_agg['outras'])}\n")
print(f"{grupos_agg['outras']}\n")



# COMMAND ----------

# MAGIC %md
# MAGIC <h1> Exportando

# COMMAND ----------

caminho_saida = "/Volumes/workspace/00_dados/v2_projeto/parquet_files/train_processed/Applprev_2_agg"

applprev_nivel_0.write \
    .format("delta") \
    .mode("overwrite") \
    .option("overwriteSchema", "true") \
    .save(caminho_saida)

print(f"Arquivo salvo com sucesso em: {caminho_saida}")

# COMMAND ----------

from pyspark.sql.functions import col

train_applprev \
    .filter(col("case_id") == "14") \
    .show(n=15, truncate=False)


# COMMAND ----------

from pyspark.sql.functions import col

applprev_nivel_0 \
    .filter(col("case_id") == "14") \
    .select(
        "case_id",
        "applprev_conts_type_509L_unique_count_avg_hist",
        "applprev_conts_type_509L_unique_count_max_hist",
        "applprev_conts_type_509L_unique_count_min_hist",
        "applprev_conts_type_509L_unique_count_std_hist",
        "applprev_conts_type_509L_unique_count_sum_hist",
        "applprev_conts_type_509L_unique_count_median_hist"
        ) \
        .show(n=15,truncate=False)