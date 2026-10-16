# Databricks notebook source
# MAGIC %md
# MAGIC # Importando pacotes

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
# MAGIC #  Iniciando Spark 

# COMMAND ----------

spark = SparkSession.builder \
    .appName("Tabela_Final") \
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
# MAGIC # Funções

# COMMAND ----------

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import StructType, StructField, StringType, DoubleType

def profile_numeric_columns(df, numeric_cols):
    """
    Realiza o perfilamento estatístico de colunas numéricas.
    Resolve erros de CAST (strings), Unpacking (nulos) e Merge Type (conflito Long/Double).
    """
    
    # 1. Trava de Segurança: Filtrar apenas colunas que o Spark reconhece como números
    # Isso evita o erro de CAST com valores como 'SALARIED_GOVT'
    df_dtypes = dict(df.dtypes)
    tipos_numericos_validos = ('int', 'bigint', 'double', 'float', 'long', 'decimal')
    actual_numeric_cols = [c for c in numeric_cols if df_dtypes.get(c) in tipos_numericos_validos]
    
    if not actual_numeric_cols:
        print("Aviso: Nenhuma coluna numérica válida encontrada.")
        return None

    # 2. Construção das expressões de agregação
    stats_exprs = []
    for c in actual_numeric_cols:
        # Percentis aproximados (precisão de 10000 para performance)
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

    # Execução em um único scan para performance
    summary_dict = df.select(stats_exprs).collect()[0].asDict()
    total_rows = df.count()
    final_data = []

    # 3. Processamento dos resultados coletados
    for c in actual_numeric_cols:
        # Tratamento de segurança para percentis (evita erro de Unpacking se a col for 100% nula)
        perc_val = summary_dict.get(f"{c}_perc")
        if perc_val is not None:
            p25, p50, p75 = perc_val
        else:
            p25, p50, p75 = (None, None, None)
        
        # Cálculos de Outliers com proteção contra Nulos
        iqr = (p75 - p25) if (p25 is not None and p75 is not None) else None
        lower = (p25 - (1.5 * iqr)) if (p25 is not None and iqr is not None) else None
        upper = (p75 + (1.5 * iqr)) if (p75 is not None and iqr is not None) else None
        
        null_count = summary_dict[f"{c}_null_count"]
        
        # Consolidação das métricas
        col_metrics = [
            summary_dict[f"{c}_count"], summary_dict[f"{c}_mean"], summary_dict[f"{c}_stddev"], 
            summary_dict[f"{c}_min"], summary_dict[f"{c}_max"], summary_dict[f"{c}_variance"], 
            p25, p50, p75, iqr, lower, upper, null_count, 
            (null_count / total_rows) * 100 if total_rows > 0 else 0
        ]
        final_data.append(col_metrics)

    # 4. Transposição e Unificação de Tipos (Resolve o erro CANNOT_MERGE_TYPE)
    metrics_names = ["count", "mean", "stddev", "min", "max", "variance", "p25", "p50", 
                     "p75", "iqr", "lower_bound", "upper_bound", "null_count", "null_percentage"]
    
    transposed_rows = []
    for i, m_name in enumerate(metrics_names):
        # Forçamos a conversão para float para que Long e Double coexistam na mesma coluna
        row = [m_name] + [float(final_data[j][i]) if final_data[j][i] is not None else None 
                          for j in range(len(actual_numeric_cols))]
        transposed_rows.append(row)

    # 5. Criação do DataFrame final com Schema explícito
    final_schema = StructType([StructField("metric", StringType(), True)] + 
                             [StructField(c, DoubleType(), True) for c in actual_numeric_cols])

    return spark.createDataFrame(transposed_rows, schema=final_schema)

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
# MAGIC <h1> Dados

# COMMAND ----------

Data_Train_VF = spark.read.format("delta").load(
    "/Volumes/workspace/00_dados/v2_projeto/parquet_files/Tab_Joins/tab_join_12/"
)

Data_Train_VF = Data_Train_VF.withColumn("target", col("target").cast("double"))

print(f"Linhas: {Data_Train_VF.count()}, Colunas: {len(Data_Train_VF.columns)}\n")

grupos_agg = mapear_colunas_agg(Data_Train_VF.columns)

if 'target' not in grupos_agg['numericas']:
    grupos_agg['numericas'].append('target')

if 'target' in grupos_agg['outras']:
    grupos_agg['outras'].remove('target')

print(f"Variáveis Númericas: {len(grupos_agg['numericas'])}\n")
#print(f"{grupos_agg['numericas']}\n")

print(f"Variáveis Categóricas: {len(grupos_agg['categoricas'])}\n")
#print(f"{grupos_agg['categoricas']}\n")

print(f"Variáveis de Data: {len(grupos_agg['datas'])}\n")
#print(f"{grupos_agg['datas']}\n")

print(f"Variáveis Outras: {len(grupos_agg['outras'])}\n")
# print(f"{grupos_agg['outras']}\n")

# COMMAND ----------

# MAGIC %md
# MAGIC <h3> Recalibrando pesos

# COMMAND ----------

from pyspark.sql import functions as F
from pyspark.ml.classification import LogisticRegression

# 1. Calcular as contagens de cada classe
total_count = Data_Train_VF.count()
count_1 = Data_Train_VF.filter(F.col("target") == 1).count()
count_0 = total_count - count_1

# 2. Calcular os pesos
weight_0 = total_count / (2.0 * count_0)
weight_1 = total_count / (2.0 * count_1)

print(f"Peso Classe 0: {weight_0:.4f}")
print(f"Peso Classe 1: {weight_1:.4f}")

# 3. Adicionar a coluna de peso ao DataFrame
Data_Train_VF = Data_Train_VF.withColumn(
    "class_weight", 
    F.when(F.col("target") == 1, weight_1).otherwise(weight_0)
)

# COMMAND ----------

from pyspark.sql.functions import rand

Data_Train_VF.select('case_id', 'target', 'class_weight') \
             .orderBy(rand()) \
             .show(n=10, truncate=False)

# COMMAND ----------

# MAGIC %md
# MAGIC <h1> Data Profile

# COMMAND ----------

# MAGIC %md
# MAGIC <h2> Colunas númericas

# COMMAND ----------

data_profile_num = profile_numeric_columns(Data_Train_VF, grupos_agg['numericas'])

# COMMAND ----------

# MAGIC %md
# MAGIC <h4> Display

# COMMAND ----------

display(data_profile_num)

# COMMAND ----------

# MAGIC %md
# MAGIC <h4> Percentual de nulos por variável

# COMMAND ----------

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# 1. Extrair a linha de percentual de nulos e converter para Pandas
# Filtramos a métrica correta e removemos a coluna 'metric' para ficar apenas com os valores
null_series = data_profile_num.filter(F.col("metric") == "null_percentage") \
                             .toPandas() \
                             .drop("metric", axis=1) \
                             .iloc[0]

# 2. Configurar o histograma
plt.figure(figsize=(10, 6))
plt.hist(null_series, bins=np.arange(0, 110, 10), color='skyblue', edgecolor='black', alpha=0.7)

# 3. Formatação
plt.title('Distribuição do Percentual de Nulos por Variável', fontsize=14)
plt.xlabel('Percentual de Nulos (%)', fontsize=12)
plt.ylabel('Quantidade de Variáveis', fontsize=12)
plt.xticks(np.arange(0, 110, 10))
plt.grid(axis='y', linestyle='--', alpha=0.6)

plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC <h4> Variável Resposta

# COMMAND ----------

perfil_target = data_profile_num.select("metric", "target")
display(perfil_target)

# COMMAND ----------

# MAGIC %md
# MAGIC <h1> Exportando

# COMMAND ----------

caminho_saida = "/Volumes/workspace/00_dados/v2_projeto/parquet_files/Data_Train_Final"

Data_Train_VF.write \
    .format("delta") \
    .mode("overwrite") \
    .option("overwriteSchema", "true") \
    .save(caminho_saida)

print(f"Arquivo salvo com sucesso em: {caminho_saida}")