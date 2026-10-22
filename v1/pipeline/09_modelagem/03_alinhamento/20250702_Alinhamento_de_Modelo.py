# -----------------------------------------
#
#                PACOTES e SPARK
#
# -----------------------------------------

import os
import sys
import gc
import re
import json
import io
import glob
import logging
from logging import Logger
from pprint import pprint
from datetime import date, datetime
from functools import reduce
from math import log, sqrt, log2
from pathlib import Path, PosixPath
from itertools import combinations
from typing import (
    Iterable,
    Optional,
    Tuple,
    Dict,
    List,
)

import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from pyspark import SparkContext
from pyspark.sql import (SparkSession,DataFrame,Window,)
from pyspark.sql import functions as F
from pyspark.sql.functions import (col,when,lit,isnan,isnull,)
from pyspark.sql import types as T
from pyspark.sql.types import (StringType,IntegerType,LongType,FloatType,DoubleType,NumericType,ShortType,
ByteType,BooleanType,DecimalType,DateType,TimestampType,StructType,StructField,)

from pyspark.ml import Pipeline, PipelineModel
from pyspark.ml.classification import (DecisionTreeClassifier,LogisticRegression,)
from pyspark.ml.evaluation import (RegressionEvaluator,BinaryClassificationEvaluator,)
from pyspark.ml.feature import (VectorAssembler,StandardScaler,Imputer,StringIndexer,OneHotEncoder,)
from pyspark.ml.regression import (LinearRegression,GeneralizedLinearRegression,GBTRegressor,RandomForestRegressor,)
from pyspark.ml.stat import (Correlation,Summarizer,ChiSquareTest,KolmogorovSmirnovTest,)
from pyspark.ml.tuning import (ParamGridBuilder,CrossValidator)
from pyspark.ml.linalg import Vectors


# from optbinning import OptimalBinning
from xgboost.spark import SparkXGBClassifier
from tgb.config import DADOS_COM_SCORE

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

def calcular_ks(previsoes: DataFrame, probability_col: str, label_col: str) -> float:
    """
    Calcula a estatística de Kolmogorov-Smirnov (KS) para um modelo de classificação binária.

    :param previsoes: DataFrame com as previsões do modelo.
    :param probability_col: Nome da coluna com o vetor de probabilidades [prob_0, prob_1].
    :param label_col: Nome da coluna com os rótulos verdadeiros (0 e 1).
    :return: O valor do KS (float).
    """
    # 1. Extrair a probabilidade da classe positiva (target=1)
    extract_prob_udf = F.udf(lambda v: float(v[1]), T.FloatType())
    df = previsoes.withColumn('prob_1', extract_prob_udf(F.col(probability_col)))

    # 2. Calcular o total de positivos (1s) e negativos (0s)
    total_pos = df.filter(F.col(label_col) == 1).count()
    total_neg = df.filter(F.col(label_col) == 0).count()
    
    if total_pos == 0 or total_neg == 0:
        print("Atenção: Não há amostras de ambas as classes no DataFrame para calcular o KS.")
        return 0.0

    # 3. Calcular a distribuição acumulada para cada classe
    window = Window.orderBy(F.desc('prob_1')).rowsBetween(Window.unboundedPreceding, Window.currentRow)
    
    df_ranked = df.withColumn('cum_pos', F.sum(F.when(F.col(label_col) == 1, 1).otherwise(0)).over(window)) \
                  .withColumn('cum_neg', F.sum(F.when(F.col(label_col) == 0, 1).otherwise(0)).over(window))

    # 4. Calcular a porcentagem acumulada (CDF) e a diferença
    df_ks = df_ranked.withColumn('cdf_pos', F.col('cum_pos') / total_pos) \
                     .withColumn('cdf_neg', F.col('cum_neg') / total_neg) \
                     .withColumn('ks', F.abs(F.col('cdf_pos') - F.col('cdf_neg')))

    # 5. Encontrar o valor máximo da diferença (o KS)
    ks_result = df_ks.agg(F.max('ks').alias('max_ks')).collect()
    ks_value = ks_result[0]['max_ks'] if ks_result else 0.0
    
    return ks_value

def plotar_e_salvar_ks(previsoes, probabilidade_col, target_col, caminho_saida):
    """
    Prepara os dados, plota e salva o gráfico da estatística KS.
    """
    extract_prob_udf = F.udf(lambda v: float(v[1]), T.FloatType())
    previsoes_com_prob = previsoes.withColumn("prob_pos", extract_prob_udf(probabilidade_col))

    # Converte para Pandas APENAS as colunas necessárias para a plotagem
    df_pandas = previsoes_com_prob.select("prob_pos", target_col).toPandas()
    df_pandas = df_pandas.sort_values(by="prob_pos", ascending=False).reset_index(drop=True)

    total_bads = (df_pandas[target_col] == 0).sum()
    total_goods = (df_pandas[target_col] == 1).sum()

    if total_bads == 0 or total_goods == 0:
        print("AVISO: Não foi possível gerar o gráfico KS pois não há amostras de uma das classes.")
        return

    df_pandas['acum_bads'] = (df_pandas[target_col] == 0).cumsum() / total_bads
    df_pandas['acum_goods'] = (df_pandas[target_col] == 1).cumsum() / total_goods
    df_pandas['ks'] = df_pandas['acum_goods'] - df_pandas['acum_bads']

    ks_max = df_pandas['ks'].max()
    ponto_ks = df_pandas['ks'].idxmax()
    
    plt.figure(figsize=(10, 7))
    plt.plot(df_pandas.index / len(df_pandas), df_pandas['acum_goods'], label='Acum. de Bons Pagadores (target=1)')
    plt.plot(df_pandas.index / len(df_pandas), df_pandas['acum_bads'], label='Acum. de Maus Pagadores (target=0)')
    
    plt.plot([ponto_ks / len(df_pandas), ponto_ks / len(df_pandas)], 
             [df_pandas['acum_bads'][ponto_ks], df_pandas['acum_goods'][ponto_ks]], 
             'k--', label=f'KS = {ks_max:.4f}')

    plt.title('Gráfico de Kolmogorov-Smirnov (KS) - Dados de Teste')
    plt.xlabel('Percentil da População (ordenado por score)')
    plt.ylabel('Percentual Acumulado')
    plt.legend(loc='lower right')
    plt.grid(True)
    
    nome_arquivo = "grafico_ks_teste.png"
    caminho_completo = os.path.join(caminho_saida, nome_arquivo)
    plt.savefig(caminho_completo)
    print(f"\nGráfico KS de teste foi salvo em: {caminho_completo}")
    plt.close()

# -----------------------------------------
#
#                IMPORTANDO TABELA
#
# -----------------------------------------

caminho_df_final = str(DADOS_COM_SCORE)
padrao_arquivos = os.path.join(caminho_df_final, "*.parquet")
arquivos = glob.glob(padrao_arquivos)

dados = spark.read.option("mergeSchema", "true").parquet(*arquivos)

resultado = split_columns_in_types(dados, colunas_chave=["case_id", "Data_referencia", "date_decision", "target", "tipo_amostra",  'WEEK_NUM', "MONTH"])

#
# Variaveis categoricas
#
categoricas = resultado["categoricas"]

#
# Variaveis Numéricas
#
numericas = resultado["numericas"]

#
# Variaveis Datas
#
datas = resultado["datas"]

#
# Variaveis Outros tipos
#
outros = resultado["outros"]



# print("\n ------------------ \n Dados base \n ------------------ \n ")

# print(f"Número de linhas: {dados.count()}")
# print(f"Número de colunas: {len(dados.columns)}")
# print(f"-- Número de colunas categoricas: {len(categoricas)}")
# print(f"-- Número de colunas numericas: {len(numericas)}")
# print(f"-- Número de colunas datas: {len(datas)}")
# print(f"-- Número de colunas outros: {len(outros)}\n")

dados.show(n=5, truncate=False)

print("\n ------------------ \n Inicio do processo de Alinhamento de Score \n ------------------ \n ")

from pyspark.sql.functions import col, log, when, trunc
from pyspark.sql.types import DoubleType
from pyspark.ml.linalg import VectorUDT
from pyspark.sql.functions import udf
import math
from pyspark.sql.functions import bround

# 1. Extrair a probabilidade da classe 1
def get_prob_class1(v):
    return float(v[1])

udf_get_prob = udf(get_prob_class1, DoubleType())
df = dados.withColumn("prob_class1", udf_get_prob("probability"))

# 2. Calcular log-odds e auxiliar
scaling_factor = 100 / math.log(2)
score_base = 1000

#df.withColumn("xbeta", -log(1 / col("prob_class1")) - 1)\
#.withColumn("aux", bround(500 + col("xbeta") * scaling_factor, 0))

df_scored = df.withColumn("xbeta", log(col("prob_class1") / (1 - col("prob_class1"))))\
              .withColumn("aux", bround(score_base + col("xbeta") * scaling_factor, 0))

# 3. Calcular score final por faixas
df_scored = df_scored.withColumn("score",
    when(col("aux") <= 283, 0)
    .when(col("aux") <= 391, 0 + (col("aux") - 283) * (100 - 0) / (391 - 283))
    .when(col("aux") <= 430, 101 + (col("aux") - 391) * (200 - 101) / (430 - 391))
    .when(col("aux") <= 470, 201 + (col("aux") - 430) * (300 - 201) / (470 - 430))
    .when(col("aux") <= 547, 301 + (col("aux") - 470) * (400 - 301) / (547 - 470))
    .when(col("aux") <= 610, 401 + (col("aux") - 547) * (500 - 401) / (610 - 547))
    .when(col("aux") <= 643, 501 + (col("aux") - 610) * (600 - 501) / (643 - 610))
    .when(col("aux") <= 673, 601 + (col("aux") - 643) * (700 - 601) / (673 - 643))
    .when(col("aux") <= 696, 701 + (col("aux") - 673) * (800 - 701) / (696 - 673))
    .when(col("aux") <= 734, 801 + (col("aux") - 696) * (900 - 801) / (734 - 696))
    .when(col("aux") <= 863, 901 + (col("aux") - 734) * (1000 - 901) / (863 - 734))
    .otherwise(1000)
)

# 4. Arredondar o score
df_scored = df_scored.withColumn("score", bround(col("score"), 0))

print("Estatísticas Básicas do Score:")
df_scored.select("score").summary().show()

# --------------------------
# 1. AGREGAR SCORE POR FAIXAS
# --------------------------
from pyspark.sql.functions import floor, col

# Criar bins de 50 pontos (ex: 0, 50, 100, ..., 950)
df_plot = df.withColumn("score_bin", floor(col("score") / 50) * 50)

# Agrupar por faixa
score_dist = df_plot.groupBy("score_bin").count().orderBy("score_bin")

# --------------------------
# 2. CONVERTER PARA PANDAS
# --------------------------
score_pd = score_dist.toPandas()

# --------------------------
# 3. PLOTAR GRÁFICO
# --------------------------
import matplotlib.pyplot as plt
import seaborn as sns

# Definir estilo
sns.set(style="whitegrid")

# Criar gráfico
plt.figure(figsize=(12, 6))
sns.barplot(data=score_pd, x="score_bin", y="count", color="steelblue")

# Ajustar rótulos
plt.title("Distribuição do Score (por Faixa)", fontsize=14)
plt.xlabel("Faixa de Score", fontsize=12)
plt.ylabel("Quantidade", fontsize=12)
plt.xticks(rotation=45)
plt.tight_layout()

# --------------------------
# 4. SALVAR COMO IMAGEM
# --------------------------
plt.savefig("score_distribution.png", dpi=300)
plt.show()
