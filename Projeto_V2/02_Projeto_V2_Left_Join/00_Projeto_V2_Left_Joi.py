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
    .appName("Left_Join_Tabs") \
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

def mapear_colunas_robusto(colunas):
    """
    Identifica o tipo da coluna com base no sufixo NPL (P, A, T, D, M, L)
    mesmo que a coluna já tenha sido processada ou contenha números.
    """
    grupos = {"numericas": [], "categoricas": [], "datas": [], "outras": []}
    regras = {
        'P': 'numericas', 'A': 'numericas', 'T': 'numericas', 
        'D': 'datas', 
        'M': 'categoricas', 'L': 'categoricas'
    }
    
    for col in colunas:
        # Busca a letra NPL antes de um número, sublinhado ou fim da linha
        match = re.search(r'([PADTML])(\d|_|$)', col)
        if match:
            letra_npl = match.group(1)
            tipo = regras.get(letra_npl, "outras")
            grupos[tipo].append(col)
        else:
            grupos["outras"].append(col)
    return grupos

# COMMAND ----------

# MAGIC %md
# MAGIC <H1> Criando Tabela Inicial

# COMMAND ----------

# MAGIC %md
# MAGIC <H3> Tabela Base

# COMMAND ----------

train_base = spark.read.parquet(
    "/Volumes/workspace/00_dados/v2_projeto/parquet_files/train/train_base.parquet"
)

print(f"Linhas: {train_base.count()}, Colunas: {len(train_base.columns)}\n")

train_base.printSchema()
train_base.show(n=5, truncate=False)


# COMMAND ----------

# MAGIC %md
# MAGIC <H3> Tabela Applprev

# COMMAND ----------

Applprev_1_agg = spark.read.format("delta").load(
    "/Volumes/workspace/00_dados/v2_projeto/parquet_files/train_processed/Applprev_1_0_agg/"
)

print(f"Linhas: {Applprev_1_agg.count()}, Colunas: {len(Applprev_1_agg.columns)}\n")

Applprev_1_agg.select('case_id').printSchema()
# display(Applprev_1_agg)

# COMMAND ----------

Applprev_2_agg = spark.read.format("delta").load(
    "/Volumes/workspace/00_dados/v2_projeto/parquet_files/train_processed/Applprev_2_agg/"
)

print(f"Linhas: {Applprev_2_agg.count()}, Colunas: {len(Applprev_2_agg.columns)}\n")

Applprev_2_agg.select('case_id').printSchema()
# display(Applprev_1_agg)

# COMMAND ----------

Applprev_agg = Applprev_1_agg.join(Applprev_2_agg, on="case_id", how="left")

print(f"Linhas: {Applprev_agg.count()}, Colunas: {len(Applprev_agg.columns)}\n")

# COMMAND ----------

# MAGIC %md
# MAGIC <H3> Tabela Credit Bureau A

# COMMAND ----------

Credit_Bureau_A_1_agg = spark.read.format("delta").load(
    "/Volumes/workspace/00_dados/v2_projeto/parquet_files/train_processed/Credit_Bureau_A_1_agg/"
)

print(f"Linhas: {Credit_Bureau_A_1_agg.count()}, Colunas: {len(Credit_Bureau_A_1_agg.columns)}\n")

Credit_Bureau_A_1_agg.select('case_id').printSchema()
# display(Applprev_1_agg)

# COMMAND ----------

Credit_Bureau_A_2_agg = spark.read.format("delta").load(
    "/Volumes/workspace/00_dados/v2_projeto/parquet_files/train_processed/Credit_Bureau_A_2_agg/"
)

print(f"Linhas: {Credit_Bureau_A_2_agg.count()}, Colunas: {len(Credit_Bureau_A_2_agg.columns)}\n")

Credit_Bureau_A_2_agg.select('case_id').printSchema()
# display(Applprev_1_agg)

# COMMAND ----------

Credit_Bureau_A_agg = Credit_Bureau_A_2_agg.join(Credit_Bureau_A_1_agg, on="case_id", how="left")

print(f"Linhas: {Credit_Bureau_A_agg.count()}, Colunas: {len(Credit_Bureau_A_agg.columns)}\n")
#Credit_Bureau_agg.printSchema()

# COMMAND ----------

# MAGIC %md
# MAGIC <H3> Tabela Credit Bureau B

# COMMAND ----------

Credit_Bureau_B_1_agg = spark.read.format("delta").load(
    "/Volumes/workspace/00_dados/v2_projeto/parquet_files/train_processed/Credit_Bureau_B_1_agg/"
)

print(f"Linhas: {Credit_Bureau_B_1_agg.count()}, Colunas: {len(Credit_Bureau_B_1_agg.columns)}\n")

Credit_Bureau_B_1_agg.select('case_id').printSchema()
# display(Applprev_1_agg)

# COMMAND ----------

Credit_Bureau_B_2_agg = spark.read.format("delta").load(
    "/Volumes/workspace/00_dados/v2_projeto/parquet_files/train_processed/Credit_Bureau_B_2_agg/"
)

print(f"Linhas: {Credit_Bureau_B_2_agg.count()}, Colunas: {len(Credit_Bureau_B_2_agg.columns)}\n")

Credit_Bureau_B_2_agg.select('case_id').printSchema()
# display(Applprev_1_agg)

# COMMAND ----------

Credit_Bureau_B_agg = Credit_Bureau_B_1_agg.join(Credit_Bureau_B_2_agg, on="case_id", how="left")

print(f"Linhas: {Credit_Bureau_B_agg.count()}, Colunas: {len(Credit_Bureau_B_agg.columns)}\n")
#Credit_Bureau_B_agg.printSchema()

# COMMAND ----------

# MAGIC %md
# MAGIC <H3> Tabela Person

# COMMAND ----------

Person_1_agg = spark.read.format("delta").load(
    "/Volumes/workspace/00_dados/v2_projeto/parquet_files/train_processed/Person_1_agg/"
)

print(f"Linhas: {Person_1_agg.count()}, Colunas: {len(Person_1_agg.columns)}\n")

Person_1_agg.select('case_id').printSchema()
# display(Applprev_1_agg)

# COMMAND ----------

Person_2_agg = spark.read.format("delta").load(
    "/Volumes/workspace/00_dados/v2_projeto/parquet_files/train_processed/Person_2_agg/"
)

print(f"Linhas: {Person_2_agg.count()}, Colunas: {len(Person_2_agg.columns)}\n")

Person_2_agg.select('case_id').printSchema()
# display(Applprev_1_agg)

# COMMAND ----------

Person_agg = Person_1_agg.join(Person_2_agg, on="case_id", how="left")

print(f"Linhas: {Person_agg.count()}, Colunas: {len(Person_agg.columns)}\n")
#Credit_Bureau_B_agg.printSchema()

# COMMAND ----------

# MAGIC %md
# MAGIC <H3> Tabela Static CB

# COMMAND ----------

Static_CB_agg = spark.read.format("delta").load(
    "/Volumes/workspace/00_dados/v2_projeto/parquet_files/train_processed/Static_CB_agg/"
)

print(f"Linhas: {Static_CB_agg.count()}, Colunas: {len(Static_CB_agg.columns)}\n")

Static_CB_agg.select('case_id').printSchema()
# display(Applprev_1_agg)

# COMMAND ----------

# MAGIC %md
# MAGIC <H3> Tabela Static

# COMMAND ----------

Static_agg = spark.read.format("delta").load(
    "/Volumes/workspace/00_dados/v2_projeto/parquet_files/train_processed/Static_agg/"
)

print(f"Linhas: {Static_agg.count()}, Colunas: {len(Static_agg.columns)}\n")

Static_agg.select('case_id').printSchema()
# display(Applprev_1_agg)

# COMMAND ----------

# MAGIC %md
# MAGIC <H3> Tabela Tax Registry A

# COMMAND ----------

Tax_Registry_A_agg = spark.read.format("delta").load(
    "/Volumes/workspace/00_dados/v2_projeto/parquet_files/train_processed/Tax_Registry_A_agg/"
)

print(f"Linhas: {Tax_Registry_A_agg.count()}, Colunas: {len(Tax_Registry_A_agg.columns)}\n")

Tax_Registry_A_agg.select('case_id').printSchema()
# display(Applprev_1_agg)

# COMMAND ----------

# MAGIC %md
# MAGIC <H3> Tabela Tax Registry B

# COMMAND ----------

Tax_Registry_B_agg = spark.read.format("delta").load(
    "/Volumes/workspace/00_dados/v2_projeto/parquet_files/train_processed/Tax_Registry_B_agg/"
)

print(f"Linhas: {Tax_Registry_B_agg.count()}, Colunas: {len(Tax_Registry_B_agg.columns)}\n")

Tax_Registry_B_agg.select('case_id').printSchema()
# display(Applprev_1_agg)

# COMMAND ----------

# MAGIC %md
# MAGIC <H3> Tabela Tax Registry C

# COMMAND ----------

Tax_Registry_C_agg = spark.read.format("delta").load(
    "/Volumes/workspace/00_dados/v2_projeto/parquet_files/train_processed/Tax_Registry_C_agg/"
)

print(f"Linhas: {Tax_Registry_C_agg.count()}, Colunas: {len(Tax_Registry_C_agg.columns)}\n")

Tax_Registry_C_agg.select('case_id').printSchema()
# display(Applprev_1_agg)

# COMMAND ----------

# MAGIC %md
# MAGIC <H3> Tabela Debitcard

# COMMAND ----------

debitcard_agg = spark.read.format("delta").load(
    "/Volumes/workspace/00_dados/v2_projeto/parquet_files/train_processed/debitcard_agg/"
)

print(f"Linhas: {debitcard_agg.count()}, Colunas: {len(debitcard_agg.columns)}\n")

debitcard_agg.select('case_id').printSchema()
# display(Applprev_1_agg)

# COMMAND ----------

# MAGIC %md
# MAGIC <H3> Tabela Deposit

# COMMAND ----------

deposit_agg = spark.read.format("delta").load(
    "/Volumes/workspace/00_dados/v2_projeto/parquet_files/train_processed/deposit_agg/"
)

print(f"Linhas: {deposit_agg.count()}, Colunas: {len(deposit_agg.columns)}\n")

deposit_agg.select('case_id').printSchema()
# display(Applprev_1_agg)

# COMMAND ----------

# MAGIC %md
# MAGIC <H3> Tabela Other

# COMMAND ----------

other_agg = spark.read.format("delta").load(
    "/Volumes/workspace/00_dados/v2_projeto/parquet_files/train_processed/other_agg/"
)

print(f"Linhas: {other_agg.count()}, Colunas: {len(other_agg.columns)}\n")

other_agg.select('case_id').printSchema()
# display(Applprev_1_agg)

# COMMAND ----------

# MAGIC %md
# MAGIC <H1> Inicio Joins

# COMMAND ----------

tab_join_1 = train_base.join(Applprev_agg, on="case_id", how="left")

print(f"Linhas: {tab_join_1.count()}, Colunas: {len(tab_join_1.columns)}\n")
#Credit_Bureau_B_agg.printSchema()

# COMMAND ----------

# MAGIC %md
# MAGIC <h3> Exportando Tab join 1

# COMMAND ----------

caminho_saida = "/Volumes/workspace/00_dados/v2_projeto/parquet_files/Tab_Joins/tab_join_1"

tab_join_1.write \
    .format("delta") \
    .mode("overwrite") \
    .option("overwriteSchema", "true") \
    .save(caminho_saida)

print(f"Arquivo salvo com sucesso em: {caminho_saida}")

# COMMAND ----------

tab_join_1 = spark.read.format("delta").load(
    "/Volumes/workspace/00_dados/v2_projeto/parquet_files/Tab_Joins/tab_join_1/"
)

tab_join_2 = tab_join_1.join(Credit_Bureau_A_agg, on="case_id", how="left")

print(f"Linhas: {tab_join_2.count()}, Colunas: {len(tab_join_2.columns)}\n")

# COMMAND ----------

# MAGIC %md
# MAGIC <h3> Exportando Tab join 2

# COMMAND ----------

caminho_saida = "/Volumes/workspace/00_dados/v2_projeto/parquet_files/Tab_Joins/tab_join_2"

tab_join_2.write \
    .format("delta") \
    .mode("overwrite") \
    .option("overwriteSchema", "true") \
    .save(caminho_saida)

print(f"Arquivo salvo com sucesso em: {caminho_saida}")

# COMMAND ----------

tab_join_2 = spark.read.format("delta").load(
    "/Volumes/workspace/00_dados/v2_projeto/parquet_files/Tab_Joins/tab_join_2/"
)

tab_join_3 = tab_join_2.join(Credit_Bureau_B_agg, on="case_id", how="left")

print(f"Linhas: {tab_join_3.count()}, Colunas: {len(tab_join_3.columns)}\n")

# COMMAND ----------

# MAGIC %md
# MAGIC <h3> Exportando Tab join 3

# COMMAND ----------

caminho_saida = "/Volumes/workspace/00_dados/v2_projeto/parquet_files/Tab_Joins/tab_join_3"

tab_join_3.write \
    .format("delta") \
    .mode("overwrite") \
    .option("overwriteSchema", "true") \
    .save(caminho_saida)

print(f"Arquivo salvo com sucesso em: {caminho_saida}")

# COMMAND ----------

tab_join_3 = spark.read.format("delta").load(
    "/Volumes/workspace/00_dados/v2_projeto/parquet_files/Tab_Joins/tab_join_3/"
)

tab_join_4 = tab_join_3.join(Person_agg, on="case_id", how="left")

print(f"Linhas: {tab_join_4.count()}, Colunas: {len(tab_join_4.columns)}\n")

# COMMAND ----------

# MAGIC %md
# MAGIC <h3> Exportando Tab join 4

# COMMAND ----------

caminho_saida = "/Volumes/workspace/00_dados/v2_projeto/parquet_files/Tab_Joins/tab_join_4"

tab_join_4.write \
    .format("delta") \
    .mode("overwrite") \
    .option("overwriteSchema", "true") \
    .save(caminho_saida)

print(f"Arquivo salvo com sucesso em: {caminho_saida}")

# COMMAND ----------

tab_join_4 = spark.read.format("delta").load(
    "/Volumes/workspace/00_dados/v2_projeto/parquet_files/Tab_Joins/tab_join_4/"
)

tab_join_5 = tab_join_4.join(Static_CB_agg, on="case_id", how="left")

print(f"Linhas: {tab_join_5.count()}, Colunas: {len(tab_join_5.columns)}\n")

# COMMAND ----------

# MAGIC %md
# MAGIC <h3> Exportando Tab join 5

# COMMAND ----------

caminho_saida = "/Volumes/workspace/00_dados/v2_projeto/parquet_files/Tab_Joins/tab_join_5"

tab_join_5.write \
    .format("delta") \
    .mode("overwrite") \
    .option("overwriteSchema", "true") \
    .save(caminho_saida)

print(f"Arquivo salvo com sucesso em: {caminho_saida}")

# COMMAND ----------

tab_join_5 = spark.read.format("delta").load(
    "/Volumes/workspace/00_dados/v2_projeto/parquet_files/Tab_Joins/tab_join_5/"
)

tab_join_6 = tab_join_5.join(Static_agg, on="case_id", how="left")

print(f"Linhas: {tab_join_6.count()}, Colunas: {len(tab_join_6.columns)}\n")

# COMMAND ----------

# MAGIC %md
# MAGIC <h3> Exportando Tab join 6

# COMMAND ----------

caminho_saida = "/Volumes/workspace/00_dados/v2_projeto/parquet_files/Tab_Joins/tab_join_6"

tab_join_6.write \
    .format("delta") \
    .mode("overwrite") \
    .option("overwriteSchema", "true") \
    .save(caminho_saida)

print(f"Arquivo salvo com sucesso em: {caminho_saida}")

# COMMAND ----------

tab_join_6 = spark.read.format("delta").load(
    "/Volumes/workspace/00_dados/v2_projeto/parquet_files/Tab_Joins/tab_join_6/"
)

tab_join_7 = tab_join_6.join(Tax_Registry_A_agg, on="case_id", how="left")

print(f"Linhas: {tab_join_7.count()}, Colunas: {len(tab_join_7.columns)}\n")

# COMMAND ----------

# MAGIC
# MAGIC %md
# MAGIC <h3> Exportando Tab join 7

# COMMAND ----------

caminho_saida = "/Volumes/workspace/00_dados/v2_projeto/parquet_files/Tab_Joins/tab_join_7"

tab_join_7.write \
    .format("delta") \
    .mode("overwrite") \
    .option("overwriteSchema", "true") \
    .save(caminho_saida)

print(f"Arquivo salvo com sucesso em: {caminho_saida}")

# COMMAND ----------

tab_join_7 = spark.read.format("delta").load(
    "/Volumes/workspace/00_dados/v2_projeto/parquet_files/Tab_Joins/tab_join_7/"
)

tab_join_8 = tab_join_7.join(Tax_Registry_B_agg, on="case_id", how="left")

print(f"Linhas: {tab_join_8.count()}, Colunas: {len(tab_join_8.columns)}\n")

# COMMAND ----------

# MAGIC
# MAGIC %md
# MAGIC <h3> Exportando Tab join 8

# COMMAND ----------

caminho_saida = "/Volumes/workspace/00_dados/v2_projeto/parquet_files/Tab_Joins/tab_join_8"

tab_join_8.write \
    .format("delta") \
    .mode("overwrite") \
    .option("overwriteSchema", "true") \
    .save(caminho_saida)

print(f"Arquivo salvo com sucesso em: {caminho_saida}")

# COMMAND ----------

tab_join_8 = spark.read.format("delta").load(
    "/Volumes/workspace/00_dados/v2_projeto/parquet_files/Tab_Joins/tab_join_8/"
)

tab_join_9 = tab_join_8.join(Tax_Registry_C_agg, on="case_id", how="left")

print(f"Linhas: {tab_join_9.count()}, Colunas: {len(tab_join_9.columns)}\n")

# COMMAND ----------

# MAGIC
# MAGIC %md
# MAGIC <h3> Exportando Tab join 9

# COMMAND ----------

caminho_saida = "/Volumes/workspace/00_dados/v2_projeto/parquet_files/Tab_Joins/tab_join_9"

tab_join_9.write \
    .format("delta") \
    .mode("overwrite") \
    .option("overwriteSchema", "true") \
    .save(caminho_saida)

print(f"Arquivo salvo com sucesso em: {caminho_saida}")

# COMMAND ----------

tab_join_9 = spark.read.format("delta").load(
    "/Volumes/workspace/00_dados/v2_projeto/parquet_files/Tab_Joins/tab_join_9/"
)

tab_join_1O = tab_join_9.join(debitcard_agg, on="case_id", how="left")

print(f"Linhas: {tab_join_1O.count()}, Colunas: {len(tab_join_1O.columns)}\n")

# COMMAND ----------

# MAGIC
# MAGIC %md
# MAGIC <h3> Exportando Tab join 10

# COMMAND ----------

caminho_saida = "/Volumes/workspace/00_dados/v2_projeto/parquet_files/Tab_Joins/tab_join_1O"

tab_join_1O.write \
    .format("delta") \
    .mode("overwrite") \
    .option("overwriteSchema", "true") \
    .save(caminho_saida)

print(f"Arquivo salvo com sucesso em: {caminho_saida}")

# COMMAND ----------

tab_join_1O = spark.read.format("delta").load(
    "/Volumes/workspace/00_dados/v2_projeto/parquet_files/Tab_Joins/tab_join_1O/"
)

tab_join_11 = tab_join_1O.join(deposit_agg, on="case_id", how="left")

print(f"Linhas: {tab_join_11.count()}, Colunas: {len(tab_join_11.columns)}\n")

# COMMAND ----------

# MAGIC
# MAGIC %md
# MAGIC <h3> Exportando Tab join 11

# COMMAND ----------

caminho_saida = "/Volumes/workspace/00_dados/v2_projeto/parquet_files/Tab_Joins/tab_join_11"

tab_join_11.write \
    .format("delta") \
    .mode("overwrite") \
    .option("overwriteSchema", "true") \
    .save(caminho_saida)

print(f"Arquivo salvo com sucesso em: {caminho_saida}")

# COMMAND ----------

tab_join_11 = spark.read.format("delta").load(
    "/Volumes/workspace/00_dados/v2_projeto/parquet_files/Tab_Joins/tab_join_11/"
)

tab_join_12 = tab_join_11.join(other_agg, on="case_id", how="left")

print(f"Linhas: {tab_join_12.count()}, Colunas: {len(tab_join_12.columns)}\n")

# COMMAND ----------

# MAGIC
# MAGIC %md
# MAGIC <h3> Exportando Tab join 12

# COMMAND ----------

caminho_saida = "/Volumes/workspace/00_dados/v2_projeto/parquet_files/Tab_Joins/tab_join_12"

tab_join_12.write \
    .format("delta") \
    .mode("overwrite") \
    .option("overwriteSchema", "true") \
    .save(caminho_saida)

print(f"Arquivo salvo com sucesso em: {caminho_saida}")