# -----------------------------------------
#
#                PACOTES e SPARK
#
# -----------------------------------------

import os
import glob
import gc
import json
import sys
import re
import pandas as pd
import matplotlib.pyplot as plt
import logging
import numpy as np
import io


from logging import Logger
from pprint import pprint
from math import log, sqrt, log2
from pathlib import Path, PosixPath
from itertools import combinations
from pyspark import SparkContext
from pyspark.sql import SparkSession, DataFrame, Window
from pyspark.sql import functions as F
from pyspark.sql.functions import col, when, lit, isnan, isnull
from pyspark.sql import types as T
from pyspark.ml.stat import Correlation, Summarizer
from pyspark.ml.feature import VectorAssembler, StandardScaler, Imputer
from pyspark.ml.regression import LinearRegression
from pyspark.ml.evaluation import RegressionEvaluator
from pyspark.ml.classification import DecisionTreeClassifier
from pyspark.ml import Pipeline
from typing import Iterable, Optional, Tuple, Dict, List
from datetime import date, datetime
from pyspark.ml.stat import ChiSquareTest, KolmogorovSmirnovTest
from pyspark.ml.regression import GeneralizedLinearRegression, GBTRegressor, RandomForestRegressor
from optbinning import OptimalBinning

from pyspark.sql.types import (
    StringType, IntegerType, LongType, FloatType, DoubleType, NumericType,
    ShortType, ByteType, BooleanType, DecimalType, DateType, TimestampType)

from pyspark.sql import SparkSession
from pyspark.sql.functions import col
from pyspark.sql.types import NumericType, StringType # Import StringType for checking
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.regression import LinearRegression
from pyspark.ml.evaluation import RegressionEvaluator
from tgb.config import BASE_MODELAGEM, RAW_TRAIN

spark = SparkSession.builder \
    .appName("Engenharia_Analitycs") \
    .config("spark.driver.memory", "8g") \
    .config("spark.executor.memory", "8g") \
    .config("spark.sql.files.maxPartitionBytes", "128MB") \
    .config("spark.sql.shuffle.partitions", "200") \
    .config("spark.driver.maxResultSize", "8g") \
    .config("spark.network.timeout", "800s") \
    .config("spark.executor.heartbeatInterval", "60s") \
    .config("spark.driver.port", "50001") \
    .config("spark.driver.host", "localhost") \
    .config("spark.dynamicAllocation.enabled", "false") \
    .getOrCreate()

class Logger:
    def __init__(self, name):
        self.logger = logging.getLogger(name)
        self.logger.setLevel(logging.INFO)
        handler = logging.StreamHandler()
        formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
        handler.setFormatter(formatter)
        if not self.logger.handlers:
            self.logger.addHandler(handler)

    def info(self, message: str):
        self.logger.info(message)

    def warning(self, message: str):
        self.logger.warning(message)

    def error(self, message: str):
        self.logger.error(message)

# -----------------------------------------
#
#                FUNÇÕES
#
# -----------------------------------------

def split_columns_in_types(
    dataframe: DataFrame, colunas_chave: list[str] | None = ["case_id"]
) -> dict[str, list]:
    dc_resultado: dict[str, list] = {}
    lista_categoricas: list[str] = []
    lista_numericas: list[str] = []
    lista_datas: list[str] = []
    lista_outros: list[str] = []

    colunas_df = dataframe.columns
    if colunas_chave:
        colunas_df_sem_chave = list(set(colunas_df).difference(set(colunas_chave)))
        dataframe = dataframe.select(colunas_df_sem_chave)

    schema = dataframe.schema

    for entrada_schema in schema:
        if entrada_schema.dataType in [
            T.DateType(),
            T.DayTimeIntervalType(),
            T.YearMonthIntervalType(),
        ]:
            lista_datas.append(entrada_schema.name)
        elif entrada_schema.dataType in [
            T.DoubleType(),
            T.DecimalType(),
            T.FloatType(),
            T.FractionalType(),
        ]:
            lista_numericas.append(entrada_schema.name)
        elif entrada_schema.dataType in [
            T.CharType(255),
            T.BinaryType(),
            T.StringType(),
        ]:
            lista_categoricas.append(entrada_schema.name)
        else:
            lista_outros.append(entrada_schema.name)

    dc_resultado["categoricas"] = lista_categoricas
    dc_resultado["datas"] = lista_datas
    dc_resultado["numericas"] = lista_numericas
    dc_resultado["outros"] = lista_outros

    return dc_resultado

def validate_params(
    dataframe: DataFrame, logger: Logger, colunas_selecionadas: list[str] | None = None
) -> list[str]:
    lista_colunas_invalidas: list[str] = []
    colunas_elegiveis_analise = dataframe.columns

    if colunas_selecionadas:
        for coluna in colunas_selecionadas:
            if coluna not in colunas_elegiveis_analise:
                logger.info(f"Coluna inválida encontrada {coluna}")
                lista_colunas_invalidas.append(coluna)

        if len(lista_colunas_invalidas) > 0:
            if colunas_selecionadas == lista_colunas_invalidas:
                logger.error("Todas as colunas fornecidas são inválidas")
                logger.info("Prosseguindo com todas as colunas do dataframe")
            else:
                logger.info("Selecionando colunas válidas")
                colunas_elegiveis_analise = list(
                    set(colunas_elegiveis_analise).intersection(
                        set(colunas_selecionadas).difference(
                            set(lista_colunas_invalidas)
                        )
                    )
                )
    return colunas_elegiveis_analise

# -----------------------------------------
#
#                IMPORTANDO TABELA
#
# -----------------------------------------

# ------------------------------
# Dados com variáveis
# ------------------------------

# print("\n ------------------ \n Dados com variáveis \n ------------------ \n ")

caminho_df_final = str(BASE_MODELAGEM)
padrao_arquivos = os.path.join(caminho_df_final, "*.parquet")
arquivos = glob.glob(padrao_arquivos)

dados = spark.read.option("mergeSchema", "true").parquet(*arquivos)

# print(f"Número de linhas: {dados.count()}")
# print(f"Número de colunas: {len(dados.columns)}\n")

# ------------------------------
# Dados base
# ------------------------------

# print("\n ------------------ \n Dados base \n ------------------ \n ")

pasta_base = f"{RAW_TRAIN}/"
padrao_arquivos = os.path.join(pasta_base, "train_base.parquet")
arquivos = glob.glob(padrao_arquivos)

dados_base = spark.read.parquet(*arquivos)

# print(f"Número de linhas: {dados_base.count()}")
# print(f"Número de colunas: {len(dados_base.columns)}\n")

# ------------------------------
# Left Join
# ------------------------------

# print("\n ------------------ \n Resultado Left Join \n ------------------ \n ")

base_modelagem = dados.join(
    dados_base,      # Tabela da direita com as colunas selecionadas
    on="case_id",           # Nome da coluna que serve como chave (deve ter o mesmo nome em ambas)
    how="left"              # Tipo do join: left
)

# print(f"Número de linhas: {base_modelagem.count()}")
# print(f"Número de colunas: {len(base_modelagem.columns)}\n")

# ------------------------------
# Validação
# ------------------------------

# print("\n ------------------ \n Percentual de Nulos - Base Modelagem \n ------------------ \n ")

# def calcular_percentual_nulos_robusto(df: DataFrame) -> dict:
#     """
#     Calcula o percentual de valores nulos e NaN para cada coluna de um DataFrame PySpark,
#     lidando corretamente com diferentes tipos de dados.

#     Args:
#         df (DataFrame): O DataFrame PySpark a ser analisado.

#     Returns:
#         dict: Um dicionário onde as chaves são os nomes das colunas e os valores
#               são seus respectivos percentuais de nulos/NaN.
#     """
#     total_rows = df.count()

#     if total_rows == 0:
#         return {col: 0.0 for col in df.columns}

#     # Dicionário de tipos de coluna para fácil consulta: {'col_name': 'data_type'}
#     column_types = {name: dtype for name, dtype in df.dtypes}
    
#     null_counts_expr = []
#     for col_name, col_type in column_types.items():
#         # Verifica se a coluna é do tipo float ou double
#         if col_type in ('float', 'double'):
#             # Para tipos numéricos, checamos tanto isNull() quanto isNaN()
#             expression = F.sum(F.when(F.col(col_name).isNull() | F.isnan(col_name), 1).otherwise(0)).alias(col_name)
#         else:
#             # Para todos os outros tipos, checamos apenas isNull()
#             expression = F.sum(F.when(F.col(col_name).isNull(), 1).otherwise(0)).alias(col_name)
        
#         null_counts_expr.append(expression)

#     # Executa a agregação em uma única passagem
#     null_counts_dict = df.agg(*null_counts_expr).first().asDict()

#     # Calcula o percentual para cada coluna
#     result_dict = {
#         variavel: (count / total_rows) * 100
#         for variavel, count in null_counts_dict.items()
#     }

#     return result_dict

# # dicionario_de_nulos = calcular_percentual_nulos_robusto(base_modelagem)

# # sorted_nulos = sorted(dicionario_de_nulos.items(), key=lambda item: item[1], reverse=True)

# # if not sorted_nulos:
# #     print("O dicionário está vazio.")
# # else:
# #     for variavel, percentual in sorted_nulos:
# #         print(f"{variavel:<40}: {percentual:7.2f}%")

# resultado = split_columns_in_types(dados, colunas_chave=["case_id", "Data_referencia", "date_decision", "target", "tipo_amostra",  'WEEK_NUM', "MONTH"])

# categoricas = resultado["categoricas"]
# var_cat = ['Categoria_mais_frequente_isbidproduct_390L_3_0M','Categoria_mais_frequente_isbidproduct_390L_6_0M'] 
# categoricas.extend(var_cat)

# numericas = resultado["numericas"]
# datas = resultado["datas"]

# outros = resultado["outros"]
# remover = ['Categoria_mais_frequente_isbidproduct_390L_3_0M','Categoria_mais_frequente_isbidproduct_390L_6_0M'] 
# outros = [item for item in outros if item not in remover]


# print("\n ------------------ \n Informações da tabela Final \n ------------------ \n ")

# print(f"Número de linhas: {dados.count()}")
# print(f"Número de colunas: {len(dados.columns)}\n")

# print(f"-- Número de colunas categoricas: {len(categoricas)}")
# print(f"-- Número de colunas numericas: {len(numericas)}")
# print(f"-- Número de colunas datas: {len(datas)}")
# print(f"-- Número de colunas outros: {len(outros)}\n")

#dados.printSchema()


print("\n ------------------ \n Análise de Safra - Base Original \n ------------------ \n ")

analise_safra_base_orig = dados_base.groupBy("MONTH").agg(
    F.count("*").alias("total_clientes"),
    F.sum("target").alias("total_maus")
).withColumn(
    "percentual_maus", 
    F.format_number((F.col("total_maus") / F.col("total_clientes")) * 100, 2)
).orderBy("MONTH") 

analise_safra_base_orig.show()


print("\n ------------------ \n Análise de Safra - Base Modelagem \n ------------------ \n ")

analise_safra = base_modelagem.groupBy("MONTH").agg(
    F.count("*").alias("total_clientes"),
    F.sum("target").alias("total_maus")
).withColumn(
    "percentual_maus", 
    F.format_number((F.col("total_maus") / F.col("total_clientes")) * 100, 2)
).orderBy("MONTH") 

analise_safra.show()

# print("\n ------------------ \n Exportando arquivo \n ------------------ \n ")

# caminho_saida = str(BASE_MODELAGEM)

# base_modelagem.write.parquet(caminho_saida, mode="overwrite")

# print("\n Arquivo exportado \n  ")
