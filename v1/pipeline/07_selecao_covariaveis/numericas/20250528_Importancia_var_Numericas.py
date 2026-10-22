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
from tgb.config import BASE_CATEGORIZADA, REPORTS_DIR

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

def analisar_regressoes_simples(df, y_col, x_cols, salvar_em=None):
    """
    Gera múltiplas regressões lineares simples e salva um gráfico com o MSE de cada modelo.

    Parâmetros:
        df (pyspark.sql.DataFrame): DataFrame Spark com os dados.
        y_col (str): Nome da variável resposta.
        x_cols (list[str]): Lista de nomes das covariáveis numéricas.
        salvar_em (str, opcional): Caminho do arquivo PNG para salvar o gráfico (ex: 'resultados/mse_plot.png').

    Retorna:
        matplotlib.figure.Figure: Objeto da figura gerada.
    """
    # Validar colunas numéricas
    schema = dict(df.dtypes)
    x_cols_validas = [x for x in x_cols if isinstance(df.schema[x].dataType, NumericType)]
    resultados = []

    for x in x_cols:
        if x not in x_cols_validas:
            print(f"[AVISO] Coluna ignorada (não numérica): {x}")
            continue

        try:
            df_temp = df.select(x, y_col).na.drop()  # <-- nova linha
            assembler = VectorAssembler(inputCols=[x], outputCol="features")
            df_model = assembler.transform(df_temp).select("features", col(y_col).alias("label"))

            lr = LinearRegression(featuresCol="features", labelCol="label")
            modelo = lr.fit(df_model)
            predicoes = modelo.transform(df_model)

            evaluator_rmse = RegressionEvaluator(predictionCol="prediction", labelCol="label", metricName="mse")
            evaluator_r2 = RegressionEvaluator(predictionCol="prediction", labelCol="label", metricName="r2")

            mse = evaluator_rmse.evaluate(predicoes)
            r2 = evaluator_r2.evaluate(predicoes)

            resultados.append((x, mse, r2))

        except Exception as e:
            print(f"[ERRO] Falha ao processar '{x}': {e}")
            continue

    if not resultados:
        print("[ERRO] Nenhum modelo foi ajustado com sucesso.")
        return None

    resultados_df = pd.DataFrame(resultados, columns=["covariavel", "MSE", "R2"])
    resultados_df = resultados_df.sort_values("MSE", ascending=True)

    # Criar gráfico
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(resultados_df["covariavel"], resultados_df["MSE"], color="skyblue")
    ax.set_xlabel("Erro Quadrático Médio (MSE)")
    ax.set_title("MSE por Covariável na Regressão Linear Simples")
    ax.grid(True, axis='x', linestyle='--', alpha=0.7)

    for i, (cov, mse) in enumerate(zip(resultados_df["covariavel"], resultados_df["MSE"])):
        ax.text(mse, i, f"{mse:.2f}", va='center', ha='left', fontsize=8)

    plt.tight_layout()

    # Salvar imagem se caminho for fornecido
    if salvar_em:
        try:
            os.makedirs(os.path.dirname(salvar_em), exist_ok=True)
            fig.savefig(salvar_em, format="png", dpi=300)
            print(f"[INFO] Gráfico salvo em: {salvar_em}")
        except Exception as e:
            print(f"[ERRO] Falha ao salvar imagem: {e}")

    return fig

def analisar_regressoes_simples_com_dict(df: DataFrame, y_col: str, x_cols: list[str]):
    """
    Gera múltiplas regressões lineares simples, salva um gráfico com o MSE de cada modelo
    e retorna um dicionário com as métricas R² e MSE para cada modelo.

    Parâmetros:
        df (pyspark.sql.DataFrame): DataFrame Spark com os dados.
        y_col (str): Nome da variável resposta.
        x_cols (list[str]): Lista de nomes das covariáveis numéricas candidatas.
        salvar_em (str, opcional): Caminho do arquivo PNG para salvar o gráfico (ex: 'resultados/mse_plot.png').

    Retorna:
        tuple: (dict, matplotlib.figure.Figure or None)
               Um dicionário com as métricas (formato: {'y~x1': 'r^2 = 0.xx|MSE=y.yy', ...})
               e o objeto da figura gerada (ou None se nenhum modelo for ajustado).
    """
    resultados_metricas = [] # Para o DataFrame do gráfico
    metricas_dict = {}     # Para o dicionário de retorno

    # --- Validações Iniciais ---
    if not isinstance(df, DataFrame):
        print("[ERRO] 'df' deve ser um DataFrame Spark.")
        return {}, None
    if not isinstance(y_col, str) or not y_col:
        print("[ERRO] 'y_col' deve ser uma string não vazia.")
        return {}, None
    if not isinstance(x_cols, list) or not all(isinstance(c, str) for c in x_cols):
        print("[ERRO] 'x_cols' deve ser uma lista de strings.")
        return {}, None

    all_df_cols = df.columns
    if y_col not in all_df_cols:
        print(f"[ERRO] Coluna resposta '{y_col}' não encontrada no DataFrame.")
        return {}, None

    # Validar se y_col é numérica
    if not isinstance(df.schema[y_col].dataType, NumericType):
        print(f"[ERRO] Coluna resposta '{y_col}' (tipo: {df.schema[y_col].dataType}) não é numérica.")
        return {}, None

    # Validar colunas covariáveis (x_cols)
    x_cols_validas_numericas = []
    for x_cand in x_cols:
        if x_cand not in all_df_cols:
            print(f"[AVISO] Covariável '{x_cand}' não encontrada no DataFrame. Ignorando.")
            continue
        if isinstance(df.schema[x_cand].dataType, NumericType):
            x_cols_validas_numericas.append(x_cand)
        else:
            print(f"[AVISO] Covariável '{x_cand}' (tipo: {df.schema[x_cand].dataType}) não é numérica. Ignorando.")

    if not x_cols_validas_numericas:
        print("[AVISO] Nenhuma covariável numérica válida foi fornecida ou encontrada.")
        return {}, None

    print(f"--- Iniciando análise de regressões para resposta '{y_col}' ---")
    for x_cov in x_cols_validas_numericas:
        print(f"Processando covariável: {x_cov}")
        try:
            # Selecionar apenas as colunas relevantes e remover linhas com NaNs NESSAS colunas
            df_temp = df.select(x_cov, y_col).na.drop()

            if df_temp.count() < 2: # Regressão linear precisa de pelo menos 2 pontos
                print(f"   [AVISO] Covariável '{x_cov}' tem menos de 2 pontos de dados não nulos com '{y_col}'. Ignorando.")
                continue

            assembler = VectorAssembler(inputCols=[x_cov], outputCol="features")
            # Transforma e renomeia a coluna de resposta para "label"
            df_model = assembler.transform(df_temp).select("features", col(y_col).alias("label"))

            lr = LinearRegression(featuresCol="features", labelCol="label")
            modelo = lr.fit(df_model)
            predicoes = modelo.transform(df_model)

            # Usar RegressionEvaluator para MSE e R²
            evaluator_mse = RegressionEvaluator(predictionCol="prediction", labelCol="label", metricName="mse")
            evaluator_r2 = RegressionEvaluator(predictionCol="prediction", labelCol="label", metricName="r2")

            mse = evaluator_mse.evaluate(predicoes)
            r2 = evaluator_r2.evaluate(predicoes)

            # Adicionar aos resultados para o gráfico
            resultados_metricas.append((x_cov, mse, r2))

            # Adicionar ao dicionário no formato solicitado
            chave_dict = f"{y_col}~{x_cov}"
            valor_dict = f"r^2 = {r2:.2f}|MSE={mse:.2f}" # Formatando para 2 casas decimais
            metricas_dict[chave_dict] = valor_dict

            print(f"   Modelo para '{x_cov}': MSE = {mse:.4f}, R² = {r2:.4f}")

        except Exception as e:
            print(f"   [ERRO] Falha ao processar '{x_cov}': {e}")
            continue # Pula para a próxima covariável

    if not resultados_metricas:
        print("[ERRO] Nenhum modelo foi ajustado com sucesso.")
        return metricas_dict, None # Retorna o dicionário (pode estar vazio) e None para fig

    # Converter para DataFrame Pandas para plotagem
    try:
        resultados_df = pd.DataFrame(resultados_metricas, columns=["covariavel", "MSE", "R2"])
        resultados_df = resultados_df.sort_values("MSE", ascending=True) # Ordena para o gráfico
    except Exception as e:
        print(f"[ERRO] Falha ao criar DataFrame Pandas para plotagem: {e}")
        return metricas_dict, None

    print("--- Análise de regressões concluída ---")
    return metricas_dict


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

# print("\n ------------------ \n Informações da tabela Final \n ------------------ \n ")

# print(f"Número de linhas: {df_trat2.count()}")
# print(f"Número de colunas: {len(df_trat2.columns)}\n")

# print(f"-- Número de colunas categoricas: {len(categoricas)}")
# print(f"-- Número de colunas numericas: {len(numericas)}")
# print(f"-- Número de colunas datas: {len(datas)}")
# print(f"-- Número de colunas outros: {len(outros)}\n")

# Supondo classe binária 0/1
df_1 = df_trat2.filter(col("target") == 1)
df_0 = df_trat2.filter(col("target") == 0).sample(False, 0.05, seed=42)
df_balanceado = df_1.union(df_0)

# fig = analisar_regressoes_simples_com_dict_paginado(
#     df_balanceado ,
#     y_col="target",
#     x_cols = numericas,
#     salvar_em=f"{REPORTS_DIR}/07_selecao_covariaveis/numericas/graficos_mse/mse_por_covariavel.png",
#     covariaveis_por_grafico=20
# )


# dicionario_metricas, lista_figuras = analisar_regressoes_simples_com_dict_paginado(
#         df_balanceado,
#         "target",
#         numericas,
#         salvar_em_base=f"{REPORTS_DIR}/07_selecao_covariaveis/numericas/graficos_mse/mse_por_covariavel.png",
#         covariaveis_por_grafico=20 # Definindo 10 covariáveis por gráfico
#     )

caminho_output_txt = f"{REPORTS_DIR}/07_selecao_covariaveis/numericas/graficos_mse/metricas_regressao.txt" # Onde salvar o TXT
y_alvo = "target"

metricas = analisar_regressoes_simples_com_dict(
    df_balanceado,
    "target",
    numericas
)

# 5. Exporte o dicionário 'metricas' (retornado pela função) para um arquivo TXT
#    USANDO a variável caminho_output_txt
if metricas:
    try:
        dir_name_txt = os.path.dirname(caminho_output_txt)
        if dir_name_txt:
            os.makedirs(dir_name_txt, exist_ok=True)

        with open(caminho_output_txt, 'w', encoding='utf-8') as f: 
            f.write(f"Resultados da Regressão para Variável Resposta: {y_alvo}\n")
            f.write("=" * 50 + "\n")
            if not metricas:
                f.write("Nenhuma métrica foi calculada.\n")
            else:
                for chave, valor in metricas.items():
                    f.write(f"{chave}: {valor}\n")
        print(f"[INFO] Dicionário de métricas salvo em: {caminho_output_txt}")
    except Exception as e:
        print(f"[ERRO] Falha ao salvar o dicionário de métricas em '{caminho_output_txt}': {e}")
else:
    print("[INFO] Dicionário de métricas está vazio. Nenhum arquivo TXT foi gerado.")