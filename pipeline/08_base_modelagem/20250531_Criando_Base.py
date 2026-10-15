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
from tgb.config import BASE_CATEGORIZADA, BASE_MODELAGEM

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

caminho_df_final = str(BASE_CATEGORIZADA)
padrao_arquivos = os.path.join(caminho_df_final, "*.parquet")
arquivos = glob.glob(padrao_arquivos)

df_trat2 = spark.read.option("mergeSchema", "true").parquet(*arquivos)

resultado = split_columns_in_types(df_trat2, colunas_chave=["case_id", "Data_referencia", "date_decision", "target", "tipo_amostra",  'WEEK_NUM', "MONTH"])

categoricas = resultado["categoricas"]
var_cat = ['Categoria_mais_frequente_isbidproduct_390L_3_0M','Categoria_mais_frequente_isbidproduct_390L_6_0M'] 
categoricas.extend(var_cat)

numericas = resultado["numericas"]

var_num = ['diff_responsedate_4527233D3M',
 'Max_num_letras_cancelreason_3545846M_3_0M',
 'Min_num_letras_credtype_587L_3_0M',
 'Min_num_letras_profession_152M_3_0M',
 'Total_registros_education_1138M_3_0M',
 'Num_categorias_distintas_rejectreason_755M_6_0M',
 'Min_num_letras_cancelreason_3545846M_3_0M',
 'Total_registros_rejectreason_755M_3_0M',
 'Num_categorias_distintas_education_1138M_6_0M',
 '0_Contagem_downpmt_134A_6_0M',
 'recorddate_4527225D_grupo_minimo1M',
 'Num_categorias_distintas_postype_4733339M_3_0M',
 'Min_num_letras_cancelreason_3545846M_6_0M',
 '0_Contagem_credamount_590A_3_0M',
 'Total_registros_status_219L_3_0M',
 'name_4527232M_frequencia_modo1M',
 'Max_num_letras_postype_4733339M_3_0M',
 'name_4527232M_frequencia_modo6M',
 'name_4527232M_contagem_total1M',
 'name_4527232M_contagem_distintos3M',
 'recorddate_4527225D_grupo_soma6M',
 'Min_num_letras_inittransactioncode_279L_3_0M',
 '0_Contagem_actualdpd_943P_3_0M',
 'Max_num_letras_profession_152M_6_0M',
 'Num_categorias_distintas_isbidproduct_390L_6_0M',
 'Num_categorias_distintas_status_219L_6_0M',
 'Max_num_letras_status_219L_3_0M',
 'Total_registros_cancelreason_3545846M_6_0M',
 'Max_num_letras_district_544M_3_0M',
 '0_Contagem_credacc_credlmt_575A_6_0M',
 'Total_registros_inittransactioncode_279L_3_0M',
 'Min_num_letras_profession_152M_6_0M',
 'Min_num_letras_status_219L_6_0M',
 'Min_num_letras_inittransactioncode_279L_6_0M',
 'Total_registros_status_219L_6_0M',
 'Min_num_letras_status_219L_3_0M',
 'Min_num_letras_district_544M_3_0M',
 'diff_responsedate_4527233D1M',
 'Min_num_letras_postype_4733339M_6_0M',
 'Total_registros_profession_152M_3_0M',
 'Total_registros_credtype_587L_6_0M',
 'recorddate_4527225D_grupo_soma3M',
 'Max_num_letras_isbidproduct_390L_3_0M',
 'recorddate_4527225D_grupo_minimo3M',
 '0_Contagem_mainoccupationinc_437A_6_0M',
 'Max_num_letras_education_1138M_6_0M',
 'Max_num_letras_education_1138M_3_0M',
 'recorddate_4527225D_grupo_soma1M',
 'recorddate_4527225D_grupo_range3M',
 'Min_num_letras_rejectreason_755M_3_0M',
 'Total_registros_district_544M_6_0M',
 'Min_num_letras_education_1138M_6_0M',
 'Total_registros_profession_152M_6_0M',
 'Num_categorias_distintas_cancelreason_3545846M_6_0M',
 'Total_registros_rejectreason_755M_6_0M',
 'Min_num_letras_credtype_587L_6_0M',
 'diff_responsedate_4527233D6M',
 'Max_num_letras_rejectreason_755M_6_0M',
 'Num_categorias_distintas_inittransactioncode_279L_6_0M',
 'Num_categorias_distintas_status_219L_3_0M',
 'Num_categorias_distintas_credtype_587L_3_0M',
 'Total_registros_credtype_587L_3_0M',
 'Max_num_letras_cancelreason_3545846M_6_0M',
 'Total_registros_isbidproduct_390L_3_0M',
 'Total_registros_inittransactioncode_279L_6_0M',
 'Num_categorias_distintas_cancelreason_3545846M_3_0M',
 '0_Contagem_mainoccupationinc_437A_3_0M',
 'recorddate_4527225D_grupo_range6M',
 'Min_num_letras_rejectreason_755M_6_0M',
 'name_4527232M_contagem_total3M',
 'Num_categorias_distintas_credtype_587L_6_0M',
 'Total_registros_postype_4733339M_3_0M',
 'Max_num_letras_credtype_587L_3_0M',
 'name_4527232M_contagem_distintos1M',
 'Min_num_letras_district_544M_6_0M',
 'diff_lastapplicationdate_877D6M',
 'Num_categorias_distintas_district_544M_6_0M',
 'Total_registros_district_544M_3_0M',
 '0_Contagem_credacc_credlmt_575A_3_0M',
 'recorddate_4527225D_grupo_maximo6M',
 'Min_num_letras_isbidproduct_390L_3_0M',
 'Num_categorias_distintas_isbidproduct_390L_3_0M',
 'Max_num_letras_isbidproduct_390L_6_0M',
 'name_4527232M_frequencia_modo3M',
 'Num_categorias_distintas_profession_152M_6_0M',
 'Max_num_letras_credtype_587L_6_0M',
 '0_Contagem_annuity_853A_6_0M',
 'Total_registros_education_1138M_6_0M',
 '0_Contagem_actualdpd_943P_6_0M',
 'Min_num_letras_postype_4733339M_3_0M',
 'Num_categorias_distintas_education_1138M_3_0M',
 '0_Contagem_credamount_590A_6_0M',
 'recorddate_4527225D_grupo_range1M',
 'diff_lastapplicationdate_877D3M',
 'Max_num_letras_district_544M_6_0M',
 'name_4527232M_contagem_distintos6M',
 'Num_categorias_distintas_district_544M_3_0M',
 'Max_num_letras_rejectreason_755M_3_0M',
 'Max_num_letras_status_219L_6_0M',
 'Num_categorias_distintas_inittransactioncode_279L_3_0M',
 'recorddate_4527225D_grupo_maximo1M',
 'Max_num_letras_postype_4733339M_6_0M',
 'Num_categorias_distintas_postype_4733339M_6_0M',
 'name_4527232M_contagem_total6M',
 '0_Contagem_downpmt_134A_3_0M',
 'recorddate_4527225D_grupo_minimo6M',
 'Num_categorias_distintas_rejectreason_755M_3_0M',
 'Total_registros_isbidproduct_390L_6_0M',
 'Max_num_letras_inittransactioncode_279L_3_0M',
 'recorddate_4527225D_grupo_maximo3M',
 'Max_num_letras_inittransactioncode_279L_6_0M',
 'Max_num_letras_profession_152M_3_0M',
 '0_Contagem_annuity_853A_3_0M',
 'Min_num_letras_education_1138M_3_0M',
 'Num_categorias_distintas_profession_152M_3_0M',
 'Total_registros_postype_4733339M_6_0M',
 'Total_registros_cancelreason_3545846M_3_0M',
 'Min_num_letras_isbidproduct_390L_6_0M']
numericas.extend(var_num)

datas = resultado["datas"]
outros = resultado["outros"]

remover = ['diff_responsedate_4527233D3M',
 'Max_num_letras_cancelreason_3545846M_3_0M',
 'Min_num_letras_credtype_587L_3_0M',
 'Min_num_letras_profession_152M_3_0M',
 'Total_registros_education_1138M_3_0M',
 'Num_categorias_distintas_rejectreason_755M_6_0M',
 'Min_num_letras_cancelreason_3545846M_3_0M',
 'Total_registros_rejectreason_755M_3_0M',
 'Num_categorias_distintas_education_1138M_6_0M',
 '0_Contagem_downpmt_134A_6_0M',
 'recorddate_4527225D_grupo_minimo1M',
 'Num_categorias_distintas_postype_4733339M_3_0M',
 'Min_num_letras_cancelreason_3545846M_6_0M',
 '0_Contagem_credamount_590A_3_0M',
 'Total_registros_status_219L_3_0M',
 'name_4527232M_frequencia_modo1M',
 'Max_num_letras_postype_4733339M_3_0M',
 'name_4527232M_frequencia_modo6M',
 'name_4527232M_contagem_total1M',
 'name_4527232M_contagem_distintos3M',
 'recorddate_4527225D_grupo_soma6M',
 'Min_num_letras_inittransactioncode_279L_3_0M',
 '0_Contagem_actualdpd_943P_3_0M',
 'Max_num_letras_profession_152M_6_0M',
 'Num_categorias_distintas_isbidproduct_390L_6_0M',
 'Num_categorias_distintas_status_219L_6_0M',
 'Max_num_letras_status_219L_3_0M',
 'Total_registros_cancelreason_3545846M_6_0M',
 'Max_num_letras_district_544M_3_0M',
 '0_Contagem_credacc_credlmt_575A_6_0M',
 'Total_registros_inittransactioncode_279L_3_0M',
 'Min_num_letras_profession_152M_6_0M',
 'Min_num_letras_status_219L_6_0M',
 'Min_num_letras_inittransactioncode_279L_6_0M',
 'Total_registros_status_219L_6_0M',
 'Min_num_letras_status_219L_3_0M',
 'Min_num_letras_district_544M_3_0M',
 'diff_responsedate_4527233D1M',
 'Min_num_letras_postype_4733339M_6_0M',
 'Total_registros_profession_152M_3_0M',
 'Total_registros_credtype_587L_6_0M',
 'recorddate_4527225D_grupo_soma3M',
 'Max_num_letras_isbidproduct_390L_3_0M',
 'recorddate_4527225D_grupo_minimo3M',
 '0_Contagem_mainoccupationinc_437A_6_0M',
 'Max_num_letras_education_1138M_6_0M',
 'Max_num_letras_education_1138M_3_0M',
 'recorddate_4527225D_grupo_soma1M',
 'recorddate_4527225D_grupo_range3M',
 'Min_num_letras_rejectreason_755M_3_0M',
 'Total_registros_district_544M_6_0M',
 'Min_num_letras_education_1138M_6_0M',
 'Total_registros_profession_152M_6_0M',
 'Num_categorias_distintas_cancelreason_3545846M_6_0M',
 'Total_registros_rejectreason_755M_6_0M',
 'Min_num_letras_credtype_587L_6_0M',
 'diff_responsedate_4527233D6M',
 'Max_num_letras_rejectreason_755M_6_0M',
 'Num_categorias_distintas_inittransactioncode_279L_6_0M',
 'Num_categorias_distintas_status_219L_3_0M',
 'Num_categorias_distintas_credtype_587L_3_0M',
 'Total_registros_credtype_587L_3_0M',
 'Max_num_letras_cancelreason_3545846M_6_0M',
 'Total_registros_isbidproduct_390L_3_0M',
 'Total_registros_inittransactioncode_279L_6_0M',
 'Num_categorias_distintas_cancelreason_3545846M_3_0M',
 '0_Contagem_mainoccupationinc_437A_3_0M',
 'recorddate_4527225D_grupo_range6M',
 'Min_num_letras_rejectreason_755M_6_0M',
 'name_4527232M_contagem_total3M',
 'Num_categorias_distintas_credtype_587L_6_0M',
 'Total_registros_postype_4733339M_3_0M',
 'Max_num_letras_credtype_587L_3_0M',
 'name_4527232M_contagem_distintos1M',
 'Min_num_letras_district_544M_6_0M',
 'diff_lastapplicationdate_877D6M',
 'Num_categorias_distintas_district_544M_6_0M',
 'Total_registros_district_544M_3_0M',
 '0_Contagem_credacc_credlmt_575A_3_0M',
 'recorddate_4527225D_grupo_maximo6M',
 'Min_num_letras_isbidproduct_390L_3_0M',
 'Num_categorias_distintas_isbidproduct_390L_3_0M',
 'Max_num_letras_isbidproduct_390L_6_0M',
 'name_4527232M_frequencia_modo3M',
 'Num_categorias_distintas_profession_152M_6_0M',
 'Max_num_letras_credtype_587L_6_0M',
 '0_Contagem_annuity_853A_6_0M',
 'Total_registros_education_1138M_6_0M',
 '0_Contagem_actualdpd_943P_6_0M',
 'Min_num_letras_postype_4733339M_3_0M',
 'Num_categorias_distintas_education_1138M_3_0M',
 '0_Contagem_credamount_590A_6_0M',
 'recorddate_4527225D_grupo_range1M',
 'diff_lastapplicationdate_877D3M',
 'Max_num_letras_district_544M_6_0M',
 'name_4527232M_contagem_distintos6M',
 'Num_categorias_distintas_district_544M_3_0M',
 'Max_num_letras_rejectreason_755M_3_0M',
 'Max_num_letras_status_219L_6_0M',
 'Num_categorias_distintas_inittransactioncode_279L_3_0M',
 'recorddate_4527225D_grupo_maximo1M',
 'Max_num_letras_postype_4733339M_6_0M',
 'Num_categorias_distintas_postype_4733339M_6_0M',
 'name_4527232M_contagem_total6M',
 '0_Contagem_downpmt_134A_3_0M',
 'recorddate_4527225D_grupo_minimo6M',
 'Num_categorias_distintas_rejectreason_755M_3_0M',
 'Total_registros_isbidproduct_390L_6_0M',
 'Max_num_letras_inittransactioncode_279L_3_0M',
 'recorddate_4527225D_grupo_maximo3M',
 'Max_num_letras_inittransactioncode_279L_6_0M',
 'Max_num_letras_profession_152M_3_0M',
 '0_Contagem_annuity_853A_3_0M',
 'Min_num_letras_education_1138M_3_0M',
 'Num_categorias_distintas_profession_152M_3_0M',
 'Total_registros_postype_4733339M_6_0M',
 'Total_registros_cancelreason_3545846M_3_0M',
 'Min_num_letras_isbidproduct_390L_6_0M',
 'Categoria_mais_frequente_isbidproduct_390L_3_0M','Categoria_mais_frequente_isbidproduct_390L_6_0M']

outros = [item for item in outros if item not in remover]

print("\n ------------------ \n Informações da tabela Final \n ------------------ \n ")

df_trat3 = df_trat2.select(categoricas + ["case_id"])

print(f"Número de linhas: {df_trat3.count()}")
print(f"Número de colunas: {len(df_trat3.columns)}\n")


# print(f"-- Número de colunas categoricas: {len(categoricas)}")
# print(f"-- Número de colunas numericas: {len(numericas)}")
# print(f"-- Número de colunas datas: {len(datas)}")
# print(f"-- Número de colunas outros: {len(outros)}\n")

# df_trat2.printSchema()

print("\n ------------------ \n Exportando arquivo \n ------------------ \n ")

caminho_saida = str(BASE_MODELAGEM)

df_trat3.write.parquet(caminho_saida, mode="overwrite")

print("\n Arquivo exportado \n  ")
