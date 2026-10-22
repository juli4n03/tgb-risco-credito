# Databricks notebook source
# MAGIC %md
# MAGIC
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

from pyspark.sql import DataFrame
from pyspark.sql import functions as F
from pyspark.sql.types import (StructType, StructField, StringType, DoubleType, 
                                LongType, BooleanType, IntegerType)
from typing import List

# COMMAND ----------

# MAGIC %md
# MAGIC #  Iniciando Spark 

# COMMAND ----------

spark = SparkSession.builder \
    .appName("Tabela_Final_Reg_Logistica") \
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

def perfil_colunas_numericas(df: DataFrame, colunas: List[str], precision: int = 20) -> DataFrame:
    """
    Gera perfil estatístico para colunas numéricas com tratamento de segurança 
    para valores nulos e erros de casting.
    """
    schema = StructType([
        StructField("coluna", StringType(), False),
        StructField("contagem", DoubleType(), True),
        StructField("media", DoubleType(), True),
        StructField("desvio", DoubleType(), True),
        StructField("variancia", DoubleType(), True),
        StructField("min", DoubleType(), True),
        StructField("max", DoubleType(), True),
        StructField("nulls", DoubleType(), True),
        StructField("perc_nulos", DoubleType(), True),
        StructField("p5", DoubleType(), True),
        StructField("p10", DoubleType(), True),
        StructField("q1", DoubleType(), True),
        StructField("median", DoubleType(), True),
        StructField("q3", DoubleType(), True),
        StructField("p90", DoubleType(), True),
        StructField("p95", DoubleType(), True),
        StructField("IQR", DoubleType(), True),
        StructField("lim_inf", DoubleType(), True),
        StructField("lim_sup", DoubleType(), True),
        StructField("qtd_outlier_inf", LongType(), True),
        StructField("qtd_outlier_sup", LongType(), True),
        StructField("variabilidade", BooleanType(), True),
        StructField("flag_perc_nulo", IntegerType(), True),
        StructField("variavel_eleita", StringType(), True)
    ])

    final_result = []
    
    for coluna in colunas:
        # Expressão para percentis
        percentiles_expr = F.expr(f"percentile_approx({coluna}, array(0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95), {precision})")
        
        # Coleta de estatísticas básicas com tratamento de erro
        stats = df.select(
            F.count(coluna).cast("double").alias("contagem"),
            F.count(F.when(F.col(coluna).isNull(), True)).cast("double").alias("nulls"),
            F.mean(coluna).alias("media"),
            F.stddev(coluna).alias("desvio"),
            F.variance(coluna).alias("variancia"),
            F.min(coluna).cast("double").alias("min"),
            F.max(coluna).cast("double").alias("max"),
            percentiles_expr.alias("percentiles")
        ).first()

        # --- Tratamento de Segurança (Evita o erro de NoneType) ---
        # Se stats for None (DF vazio) ou contagem for 0, usamos valores padrão
        if not stats or stats["contagem"] == 0:
            res_percentiles = [0.0] * 7
            contagem = 0.0
            nulls = float(stats["nulls"]) if stats else 0.0
            media, desvio, variancia, v_min, v_max = 0.0, 0.0, 0.0, 0.0, 0.0
        else:
            # Caso a coluna exista mas os percentis falhem (ex: tudo null)
            res_percentiles = stats["percentiles"] if stats["percentiles"] is not None else [0.0] * 7
            contagem = float(stats["contagem"])
            nulls = float(stats["nulls"])
            media = float(stats["media"] or 0.0)
            desvio = float(stats["desvio"] or 0.0)
            variancia = float(stats["variancia"] or 0.0)
            v_min = float(stats["min"] or 0.0)
            v_max = float(stats["max"] or 0.0)

        # Desempacotamento seguro
        p5, p10, q1, median, q3, p90, p95 = res_percentiles

        # Cálculos de métricas derivadas
        total = contagem + nulls
        perc_nulos = (nulls / total * 100) if total > 0 else 0.0
        
        iqr = q3 - q1
        lim_inf = q1 - (1.5 * iqr)
        lim_sup = q3 + (1.5 * iqr)

        # Cálculo de Outliers apenas se houver dados
        if contagem > 0:
            outliers = df.select(
                F.sum(F.when(
                    (F.col(coluna).isNotNull()) & 
                    ((F.col(coluna) < lim_inf) | (F.col(coluna) > lim_sup)), 
                    1
                ).otherwise(0)).alias('total_outliers'),
                F.sum(F.when(
                    (F.col(coluna).isNotNull()) & (F.col(coluna) < lim_inf), 
                    1
                ).otherwise(0)).alias('qtd_outlier_inf')
            ).first()
            
            total_outliers = int(outliers["total_outliers"] or 0)
            qtd_outlier_inf = int(outliers["qtd_outlier_inf"] or 0)
            qtd_outlier_sup = total_outliers - qtd_outlier_inf
        else:
            qtd_outlier_inf, qtd_outlier_sup = 0, 0
        
        # Variabilidade e Flags
        variabilidade = (desvio / media > 0.1) if media != 0 else False
        flag_perc_nulo = 1 if perc_nulos > 5 else 0
        variavel_eleita = "Eleita" if variabilidade and flag_perc_nulo == 0 else "Não Eleita"

        metrics_dict = {
            "coluna": coluna,
            "contagem": contagem,
            "media": media,
            "desvio": desvio,
            "variancia": variancia,
            "min": v_min,
            "max": v_max,
            "nulls": nulls,
            "perc_nulos": perc_nulos,
            "p5": float(p5 or 0.0),
            "p10": float(p10 or 0.0),
            "q1": float(q1 or 0.0),
            "median": float(median or 0.0),
            "q3": float(q3 or 0.0),
            "p90": float(p90 or 0.0),
            "p95": float(p95 or 0.0),
            "IQR": float(iqr),
            "lim_inf": float(lim_inf),
            "lim_sup": float(lim_sup),
            "qtd_outlier_inf": qtd_outlier_inf,
            "qtd_outlier_sup": qtd_outlier_sup,
            "variabilidade": variabilidade,
            "flag_perc_nulo": flag_perc_nulo,
            "variavel_eleita": variavel_eleita
        }
        final_result.append(metrics_dict)

    return df.sparkSession.createDataFrame(final_result, schema=schema)
    
def perfil_colunas_categoricas(df: DataFrame, colunas: List[str]) -> DataFrame:
    """Gera perfil para colunas categóricas incluindo flags de análise."""
    schema = StructType([
        StructField("Coluna", StringType(), False),
        StructField("contagem", LongType(), True),
        StructField("Count_unic", LongType(), True),
        StructField("nulls", LongType(), True),
        StructField("percentual_nulos", DoubleType(), True),
        StructField("vazios", LongType(), True),
        StructField("percentual_vazios", DoubleType(), True),
        StructField("Tamanho_max", LongType(), True),
        StructField("Tamanho_min", LongType(), True),
        StructField("Constante", StringType(), True),
        StructField("Flag_Perc_Nulo", IntegerType(), True),
        StructField("Variavel_Eleita", StringType(), True)
    ])
    
    if not colunas:
        return spark.createDataFrame([], schema=schema)
    
    metricas = []
    
    for coluna in colunas:
        # Cálculos iniciais
        temp_stats = df.select(
            F.count(F.col(coluna)).alias("contagem"),
            F.countDistinct(F.col(coluna)).alias("Count_unic"),
            F.count(F.when(F.col(coluna).isNull(), True)).alias("nulls"),
            F.count(F.when(F.col(coluna) == "", True)).alias("vazios"),
            F.max(F.length(F.col(coluna))).alias("Tamanho_max"),
            F.min(F.length(F.col(coluna))).alias("Tamanho_min")
        )
        
        # Converter para DataFrame com uma linha
        stats = temp_stats.select(
            F.lit(coluna).alias("Coluna"),
            F.col("contagem"),
            F.col("Count_unic"),
            F.col("nulls"),
            F.col("vazios"),
            F.col("Tamanho_max"),
            F.col("Tamanho_min"),
            (F.col("nulls") / (F.col("contagem") + F.col("nulls"))).alias("percentual_nulos"),
            (F.col("vazios") / F.col("contagem")).alias("percentual_vazios"),
            F.when(F.col("Count_unic") == 1, "TRUE").otherwise("FALSE").alias("Constante")
        )
        
        # Adicionar flags
        stats = stats.withColumn(
            "Flag_Perc_Nulo",
            F.when(F.col("percentual_nulos") > 0.05, 1).otherwise(0)
        ).withColumn(
            "Variavel_Eleita",
            F.when(
                (F.col("Flag_Perc_Nulo") == 0) & (F.col("Constante") == "FALSE"),
                "Eleita"
            ).otherwise("Não Eleita")
        )
        
        metricas.append(stats)
    
    # Combinar todos os DataFrames
    if metricas:
        return reduce(DataFrame.unionAll, metricas)
    else:
        return df.sparkSession.createDataFrame([], schema=schema)

def perfil_dados_data(df: DataFrame, colunas: List[str]) -> DataFrame:
    """Gera perfil para colunas de data."""
    schema = StructType([
        StructField("coluna", StringType(), False),
        StructField("safra", StringType(), True),
        StructField("contagem", LongType(), True)
    ])
    
    if not colunas:
        return spark.createDataFrame([], schema=schema)
    
    metricas = []
    for coluna in colunas:
        stats = df.groupBy(F.date_format(coluna, "yyyy-MM").alias("safra")) \
                  .agg(F.count("*").alias("contagem")) \
                  .withColumn("coluna", F.lit(coluna))
        metricas.append(stats)
    
    return reduce(DataFrame.unionAll, metricas)
    

# COMMAND ----------

# MAGIC %md
# MAGIC # Dados

# COMMAND ----------

Data_Train_Final = spark.read.format("delta").load(
    "/Volumes/workspace/00_dados/v2_projeto/parquet_files/Data_Train_Final/"
)

print(f"Linhas: {Data_Train_Final.count()}, Colunas: {len(Data_Train_Final.columns)}\n")

grupos_agg = mapear_colunas_agg(Data_Train_Final.columns)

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
# MAGIC ## Numéricas + Categóricas + Date_amplitude

# COMMAND ----------

colunas_amplitude = [coluna for coluna in Data_Train_Final.columns if coluna.endswith('_amplitude')]

lista_modelagem_lr = grupos_agg['numericas'] + grupos_agg['categoricas'] + colunas_amplitude

# Remover duplicatas acidentais (como o case_id ou target)
lista_modelagem_lr = list(set([c for c in lista_modelagem_lr if c not in ['case_id', 'target', 'class_weight']]))

# print(f"Total de variáveis selecionadas para Optimal Binning: {len(lista_modelagem_lr)}")
# print(lista_modelagem_lr)

# COMMAND ----------

# MAGIC %md
# MAGIC # Optimal Binning

# COMMAND ----------

# MAGIC %md
# MAGIC ### Pré Processamento

# COMMAND ----------

import pyspark.sql.functions as F
from optbinning import OptimalBinning

def filtrar_colunas_validas(df_spark, lista_colunas):
    """
    Remove colunas que são 100% nulas ou constantes usando PySpark.
    """
    print("Filtrando colunas válidas...")
    
    # Criamos a lista de expressões primeiro para evitar confusão de sintaxe
    expressoes = [
        F.count_distinct(F.col(c)).alias(c + "_dist") for c in lista_colunas
    ] + [
        F.count(F.col(c)).alias(c + "_count") for c in lista_colunas
    ]
    
    # Usamos o '*' para passar a lista como argumentos individuais para o select
    estatisticas = df_spark.select(*expressoes).collect()[0]
    
    colunas_validas = []
    for c in lista_colunas:
        # Verifica se tem mais de um valor distinto e se não é totalmente nula
        if estatisticas[c + "_dist"] > 1 and estatisticas[c + "_count"] > 0:
            colunas_validas.append(c)
            
    print(f"Colunas originais: {len(lista_colunas)} | Válidas: {len(colunas_validas)}")
    return colunas_validas


colunas_limpas = filtrar_colunas_validas(Data_Train_Final, lista_modelagem_lr)



# COMMAND ----------

# MAGIC %md
# MAGIC
# MAGIC ### Amostra

# COMMAND ----------

def obter_amostra_para_treino(df_spark, colunas, target, n_rows=200000):
    """
    Gera uma amostra Pandas limitada para o cálculo do Optimal Binning.
    """
    total_rows = df_spark.count()
    fraction = min(1.0, n_rows / total_rows)
    
    print(f"Extraindo amostra de {fraction*100:.2f}% dos dados...")
    return df_spark.select(colunas + [target]).sample(fraction).toPandas()


pdf_amostra = obter_amostra_para_treino(Data_Train_Final, colunas_limpas, "target")



# COMMAND ----------

def calcular_binning_coluna(df_pd, col_name, target_name):
    """
    Calcula os splits para uma única coluna usando optbinning.
    """
    dtype = "categorical" if df_pd[col_name].dtype == 'object' else "numerical"
    
    try:
        optb = OptimalBinning(name=col_name, dtype=dtype, solver="cp")
        optb.fit(df_pd[col_name], df_pd[target_name])
        
        if dtype == "numerical":
            return sorted(list(set([-float("inf")] + optb.splits.tolist() + [float("inf")])))
        else:
            return optb.splits
    except Exception as e:
        print(f"Erro ao calcular binning da coluna {col_name}: {e}")
        return None

# COMMAND ----------

# MAGIC %md
# MAGIC ## Amostragem

# COMMAND ----------

!pip install optbinning

# COMMAND ----------

from pyspark.sql import functions as F
from pyspark.ml.feature import Bucketizer
from optbinning import OptimalBinning
import pandas as pd

target = "target"

# --- ETAPA 1: AMOSTRAGEM ---
# Pegamos uma amostra (ex: 100k linhas ou 10%) para não estourar a memória do Pandas
amostra_pd = Data_Train_Final.select(lista_modelagem_lr + [target]).sample(False, 0.1, seed=42).toPandas()

# COMMAND ----------

# --- ETAPA 2: CÁLCULO DOS SPLITS (FITTING) ---
dict_bins = {}

print("Iniciando o cálculo de Optimal Binning...")
for col in lista_modelagem_lr:
    try:
        # Inicializamos o OptimalBinning para variáveis numéricas
        optb = OptimalBinning(name=col, dtype="numerical", solver="cp")
        
        # O optbinning lida bem com NaNs (nulos) automaticamente
        optb.fit(amostra_pd[col], amostra_pd[target])
        
        # Extraímos os splits e garantimos os limites de infinito
        splits = sorted(list(set([-float("inf")] + optb.splits.tolist() + [float("inf")])))
        
        # Só guardamos se o algoritmo encontrou algum corte útil
        if len(splits) > 2:
            dict_bins[col] = splits
            
    except Exception as e:
        print(f"Não foi possível processar a coluna {col}: {e}")

# COMMAND ----------

# --- ETAPA 1: AMOSTRAGEM ---
# Pegamos uma amostra (ex: 100k linhas ou 10%) para não estourar a memória do Pandas
amostra_pd = df_spark.select(colunas_para_binning + [target]).sample(False, 0.1, seed=42).toPandas()