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
import logging
import numpy as np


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
from pyspark.ml.classification import DecisionTreeClassifier
from pyspark.ml import Pipeline
from typing import Iterable, Optional, Tuple, Dict, List
from datetime import date, datetime
from pyspark.ml.stat import ChiSquareTest, KolmogorovSmirnovTest
from pyspark.ml.regression import GeneralizedLinearRegression, GBTRegressor, RandomForestRegressor
from optbinning import OptimalBinning

from pyspark.sql.types import ( # Para checagem de tipo da coluna
    StringType, IntegerType, LongType, FloatType, DoubleType,
    ShortType, ByteType, BooleanType, DecimalType, DateType, TimestampType
)
from tgb.config import BASE_CATEGORIZADA, BASE_FINAL, REPORTS_DIR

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


#                                                      
# Função para inferir tipo da coluna            
#                                                       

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
#
# Função para Validação de colunas
#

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

#
# Função para encontrar melhores intervalos e calcular WOE
#

def calcula_pearson_v3(
    dataframe: DataFrame,
    logger: Logger,
    metodo: str = "pearson", # O cálculo é fixo para Pearson nesta implementação
    colunas_selecionadas: list[str] | None = None,
    # Adicionando validate_params como um argumento se você quiser injetá-la,
    # ou assumindo que ela está no escopo global/módulo.
    # Para este exemplo, vou assumir que validate_params está disponível no escopo.
):
    print(f"Calculado a correlação de {metodo}") # Este print refere-se ao parâmetro 'metodo'

    if colunas_selecionadas:
        # Se você tiver 'validate_params' definida, chame-a aqui.
        # Se não, e colunas_selecionadas for uma lista, use-a diretamente
        # após verificar se as colunas existem no dataframe.
        # Exemplo:
        colunas_existentes = [col for col in colunas_selecionadas if col in dataframe.columns]
        if len(colunas_existentes) != len(colunas_selecionadas):
            logger.warning("Algumas colunas especificadas em 'colunas_selecionadas' não existem no DataFrame e serão ignoradas.")
        
        if not colunas_existentes:
             logger.error("Nenhuma das colunas selecionadas existe no DataFrame. Encerrando cálculo.")
             return {}
        colunas_elegiveis_analise = colunas_existentes
        # Se você tem sua validate_params:
        # colunas_elegiveis_analise = validate_params(dataframe, logger, colunas_selecionadas)
        # if not colunas_elegiveis_analise:
        #     logger.error("Nenhuma coluna elegível para análise após validação. Encerrando cálculo de correlação.")
        #     return {}
    else:
        # Se nenhuma coluna for selecionada, considera todas as colunas do DataFrame.
        # Idealmente, filtrar apenas para tipos numéricos aqui.
        colunas_elegiveis_analise = dataframe.columns
        logger.info(f"Nenhuma coluna selecionada, usando todas as colunas do DataFrame: {colunas_elegiveis_analise}")


    dicionario_correlacao: dict[str, float] = {}
    
    if len(colunas_elegiveis_analise) < 2:
        logger.warning("Menos de duas colunas elegíveis para calcular correlações de pares.")
        return {}

    for feature_pair in combinations(colunas_elegiveis_analise, 2):
        logger.info(f"Processando par: {feature_pair}")
        
        # Tentar calcular estatísticas básicas
        try:
            stats = dataframe.agg(
                F.mean(feature_pair[0]).alias("mean_x"),
                F.mean(feature_pair[1]).alias("mean_y"),
                F.stddev_pop(feature_pair[0]).alias("stddev_x"),
                F.stddev_pop(feature_pair[1]).alias("stddev_y")
            ).collect()[0]
        except Exception as e:
            logger.error(f"Erro ao calcular estatísticas básicas para o par {feature_pair}: {e}")
            dicionario_correlacao[f"{feature_pair[0]}|{feature_pair[1]}"] = float('nan')
            print(feature_pair, float('nan')) # Mantendo o print original da sua função
            continue

        mean_x = stats["mean_x"]
        mean_y = stats["mean_y"]
        stddev_x = stats["stddev_x"]
        stddev_y = stats["stddev_y"]

        # Verificar se médias ou desvios padrão são None (pode acontecer se a coluna for toda NULL ou o DF vazio)
        if mean_x is None or mean_y is None or stddev_x is None or stddev_y is None:
            logger.warning(
                f"Média ou desvio padrão nulo para o par {feature_pair} (coluna(s) podem ser todas NULL ou DataFrame vazio). "
                f"mean_x: {mean_x}, mean_y: {mean_y}, stddev_x: {stddev_x}, stddev_y: {stddev_y}. Correlação é NaN."
            )
            dicionario_correlacao[f"{feature_pair[0]}|{feature_pair[1]}"] = float('nan')
            print(feature_pair, float('nan'))
            continue
        
        # Verificar desvios padrão zero
        if stddev_x == 0 or stddev_y == 0:
            logger.warning(
                f"Desvio padrão zero para uma ou ambas as colunas no par {feature_pair} "
                f"(stddev_x: {stddev_x}, stddev_y: {stddev_y}). Correlação não pode ser calculada (ou é indefinida)."
            )
            # Se ambos stddev são 0 e as colunas são idênticas, corr é 1. Se diferentes, é complicado.
            # Para simplificar, consideramos NaN se algum stddev é 0 e a correlação é calculada por esta fórmula.
            dicionario_correlacao[f"{feature_pair[0]}|{feature_pair[1]}"] = float('nan')
            print(feature_pair, float('nan'))
            continue

        # Calcular o numerador da covariância
        try:
            numerator_covariance = dataframe.agg(
                F.sum(
                    (F.col(feature_pair[0]) - F.lit(mean_x))
                    * (F.col(feature_pair[1]) - F.lit(mean_y))
                ).alias("covariance_numerator")
            ).collect()[0]["covariance_numerator"]
        except Exception as e:
            logger.error(f"Erro ao calcular numerador da covariância para o par {feature_pair}: {e}")
            dicionario_correlacao[f"{feature_pair[0]}|{feature_pair[1]}"] = float('nan')
            print(feature_pair, float('nan'))
            continue
            
        # VERIFICAÇÃO CRÍTICA para o TypeError que você encontrou
        if numerator_covariance is None:
            logger.warning(
                f"Numerador da covariância é nulo para o par {feature_pair} "
                f"(provavelmente nenhuma linha onde AMBOS os valores do par são não-nulos). Correlação será NaN."
            )
            dicionario_correlacao[f"{feature_pair[0]}|{feature_pair[1]}"] = float('nan')
            print(feature_pair, float('nan'))
            continue

        n = dataframe.count()
        if n == 0:
            logger.warning(f"DataFrame possui zero linhas. Correlação não pode ser calculada para {feature_pair}.")
            # Este caso já deveria ter sido pego pelas verificações de mean/stddev None, mas é uma salvaguarda.
            dicionario_correlacao[f"{feature_pair[0]}|{feature_pair[1]}"] = float('nan')
            print(feature_pair, float('nan'))
            continue
            
        covariance_xy = numerator_covariance / n # Covariância populacional

        pearson_corr = covariance_xy / (stddev_x * stddev_y)

        dicionario_correlacao[f"{feature_pair[0]}|{feature_pair[1]}"] = round(
            pearson_corr, 4 # Mantendo o arredondamento original
        )
        print(feature_pair, round(pearson_corr, 4)) # Mantendo o print original

    return dicionario_correlacao

def calcula_pearson(dataframe: DataFrame, logger: Logger, metodo: str = "pearson"):
    print(f"Calculado a correlação de {metodo}")
    dicionario_correlacao: dict[str, float] = {}
    trat_dataframe = dataframe.na.drop()
    assembler = VectorAssembler(
        inputCols=dataframe.columns, outputCol="features", handleInvalid="keep"
    )
    trat_dataframe = assembler.transform(trat_dataframe).drop(*dataframe.columns)

    trat_dataframe.show(50, truncate=False)
    pearson_corr_matrix = Correlation.corr(trat_dataframe, "features", "spearman")
    print(str(pearson_corr_matrix).replace("nan", "NaN"))

    return dicionario_correlacao, trat_dataframe

def calcula_pearson_v2(
    dataframe: DataFrame,
    logger: Logger, # Supondo que Logger é uma classe que você tem
    metodo: str = "pearson",
    colunas_selecionadas: List[str] | None = None,
) -> Optional[Dict[str, float]]: # Adicionado tipo de retorno
    print(f"Calculado a correlação de {metodo}")

    colunas_elegiveis_analise = dataframe.columns

    if colunas_selecionadas:
        # Supondo que validate_params está definida
        # Se não estiver, essa parte pode dar erro ou precisar ser comentada/adaptada
        colunas_elegiveis_analise = validate_params(
             dataframe, logger, colunas_selecionadas
        )
        if not colunas_elegiveis_analise: # Adicionado para segurança
            logger.error("Nenhuma coluna elegível após validação.")
            return {}


    dicionario_correlacao: dict[str, float] = {}
    if len(colunas_elegiveis_analise) < 2:
        logger.info("Menos de duas colunas elegíveis para calcular correlação de Pearson.")
        return {}

    for feature_pair in combinations(colunas_elegiveis_analise, 2):
        try:
            mean_x_y = dataframe.agg(
                F.mean(feature_pair[0]).alias("mean_x"),
                F.mean(feature_pair[1]).alias("mean_y"),
            ).collect()[0]
            mean_x = mean_x_y["mean_x"]
            mean_y = mean_x_y["mean_y"]

            if mean_x is None or mean_y is None:
                logger.warning(f"Média nula para o par {feature_pair}. Pulando.")
                dicionario_correlacao[f"{feature_pair[0]}|{feature_pair[1]}"] = float('nan')
                print(f"AVISO: Média nula para {feature_pair}, correlação será NaN.")
                continue

            stddev_x_y = dataframe.agg(
                F.stddev_pop(feature_pair[0]).alias("stddev_x"), # Usando stddev_pop para consistência
                F.stddev_pop(feature_pair[1]).alias("stddev_y"),
            ).collect()[0]
            stddev_x = stddev_x_y["stddev_x"]
            stddev_y = stddev_x_y["stddev_y"]

            if stddev_x is None or stddev_y is None:
                logger.warning(f"Desvio padrão nulo para o par {feature_pair}. Pulando.")
                dicionario_correlacao[f"{feature_pair[0]}|{feature_pair[1]}"] = float('nan')
                print(f"AVISO: Desvio padrão nulo para {feature_pair}, correlação será NaN.")
                continue

            if stddev_x == 0 or stddev_y == 0:
                logger.warning(f"Desvio padrão zero para {feature_pair}. Correlação é NaN ou indefinida.")
                dicionario_correlacao[f"{feature_pair[0]}|{feature_pair[1]}"] = float('nan')
                print(f"AVISO: Desvio padrão zero para {feature_pair}, correlação será NaN.")
                # A função original tinha `return None` aqui, o que pararia todo o cálculo.
                # Alterei para continuar com NaN para este par, que é mais comum.
                # Se você quiser o comportamento original de parar tudo, descomente a linha abaixo
                # e comente as duas acima.
                # return None
                continue


            numerator_covariance = dataframe.agg(
                F.sum(
                    (F.col(feature_pair[0]) - F.lit(mean_x))
                    * (F.col(feature_pair[1]) - F.lit(mean_y))
                ).alias("covariance_numerator")
            ).collect()[0]["covariance_numerator"]

            if numerator_covariance is None:
                logger.warning(f"Numerador da covariância nulo para {feature_pair}. Pulando.")
                dicionario_correlacao[f"{feature_pair[0]}|{feature_pair[1]}"] = float('nan')
                print(f"AVISO: Numerador da covariância nulo para {feature_pair}, correlação NaN.")
                continue

            n_rows_pair = dataframe.select(feature_pair[0], feature_pair[1]).na.drop().count()
            if n_rows_pair == 0: # Verifica se há linhas não nulas para o par
                logger.warning(f"Nenhuma linha não nula para o par {feature_pair} após na.drop(). Pulando.")
                dicionario_correlacao[f"{feature_pair[0]}|{feature_pair[1]}"] = float('nan')
                print(f"AVISO: Nenhuma linha não nula para {feature_pair}, correlação NaN.")
                continue

            # n = dataframe.count() # A função original usava n = dataframe.count()
            # Usar n_rows_pair é mais preciso para o cálculo da covariância de Pearson para dados com nulos.
            # No entanto, para manter a consistência com a fórmula original da função, vamos usar N do df.
            # Se a intenção for a correlação de Pearson robusta a nulos por par, a lógica precisaria mudar mais.
            n = dataframe.count()
            if n == 0:
                logger.warning("DataFrame vazio. Impossível calcular correlações.")
                return {} # Retorna dicionário vazio se df estiver vazio


            covariance_xy = numerator_covariance / n # Covariância populacional

            pearson_corr = covariance_xy / (stddev_x * stddev_y)

            dicionario_correlacao[f"{feature_pair[0]}|{feature_pair[1]}"] = round(
                pearson_corr, 4
            )
            print(feature_pair, round(pearson_corr, 4)) # Mantido o arredondamento também no print

        except Exception as e:
            logger.error(f"Erro ao calcular correlação para {feature_pair}: {e}")
            dicionario_correlacao[f"{feature_pair[0]}|{feature_pair[1]}"] = float('nan')
            print(f"ERRO para {feature_pair}: {e}, correlação será NaN.")
            continue


    return dicionario_correlacao

def categoriza_variaveis_numericas(
    dataframe: DataFrame,
    logger: Logger,
    metodo: str = "tree",
    colunas_selecionadas: list[str] | None = None,
):
    print("Categorizando variáveis numéricas")

    colunas_elegiveis_analise = dataframe.columns

    if colunas_selecionadas:
        del colunas_elegiveis_analise
        colunas_elegiveis_analise = validate_params(
            dataframe, logger, colunas_selecionadas
        )
    print(dataframe.columns)
    for feature_index, feature_name in enumerate(colunas_elegiveis_analise):
        if feature_name == "case_id" or feature_name == "target":
            continue
        dataframe.select(feature_name, "target").describe().show()

        trat_df = dataframe.select(feature_name, "case_id", "target")
        trat_df = trat_df.fillna(
            trat_df.select(feature_name).agg(F.median(feature_name)).collect()[0][0]
        )
        assembler = VectorAssembler(
            inputCols=[feature_name], outputCol="features", handleInvalid="keep"
        )
        trat_df = assembler.transform(trat_df)
        print(trat_df.filter(F.col("features").isNull()).count())
        print(trat_df.filter(F.isnan(F.col(feature_name))).count())

        arvore_decisao = DecisionTreeClassifier(
            maxDepth=3,
            maxBins=128,
            impurity="gini",
            labelCol="target",
            leafCol="leafId",
        )
        modelo_arvore = arvore_decisao.fit(trat_df)
        print(modelo_arvore.toDebugString)


# -----------------------------------------
#
#                IMPORTANDO TABELA
#
# -----------------------------------------

caminho_df_final = f"{BASE_FINAL}/base_join_7"
padrao_arquivos = os.path.join(caminho_df_final, "*.parquet")
arquivos = glob.glob(padrao_arquivos)

df_final = spark.read.option("mergeSchema", "true").parquet(*arquivos)

novos_nomes_colunas = [c.replace('.', '_') for c in df_final.columns]

df_final = df_final.toDF(*novos_nomes_colunas)

print("\n ------------------ \n Informações da tabela Final \n ------------------ \n ")

resultado = split_columns_in_types(df_final, colunas_chave=["case_id", "Data_referencia", "date_decision", "target", "tipo_amostra"])

categoricas = resultado["categoricas"]
numericas = resultado["numericas"]
datas = resultado["datas"]
outros = resultado["outros"]

print(f"Número de linhas: {df_final.count()}")
print(f"Número de colunas: {len(df_final.columns)}\n")

print(f"-- Número de colunas categoricas: {len(categoricas)}")
print(f"-- Número de colunas numericas: {len(numericas)}")
print(f"-- Número de colunas datas: {len(datas)}")
print(f"-- Número de colunas outros: {len(outros)}\n")

# -----------------------------------------

#              APLICANDO PEARSON 

# -----------------------------------------

# caminho_df_final = str(BASE_CATEGORIZADA)
# padrao_arquivos = os.path.join(caminho_df_final, "*.parquet")
# arquivos = glob.glob(padrao_arquivos)

# df_trat2 = spark.read.option("mergeSchema", "true").parquet(*arquivos)

# #print("\n ------------------ \n Informações da tabela categorizada \n ------------------ \n ")

# resultado = split_columns_in_types(df_trat2, colunas_chave=["case_id", "Data_referencia", "date_decision", "target", "tipo_amostra",  'WEEK_NUM', "MONTH"])

# categoricas = resultado["categoricas"]
# var_cat = ['Categoria_mais_frequente_isbidproduct_390L_3_0M','Categoria_mais_frequente_isbidproduct_390L_6_0M'] 
# categoricas.extend(var_cat)

# numericas = resultado["numericas"]

# var_num = ['diff_responsedate_4527233D3M',
#  'Max_num_letras_cancelreason_3545846M_3_0M',
#  'Min_num_letras_credtype_587L_3_0M',
#  'Min_num_letras_profession_152M_3_0M',
#  'Total_registros_education_1138M_3_0M',
#  'Num_categorias_distintas_rejectreason_755M_6_0M',
#  'Min_num_letras_cancelreason_3545846M_3_0M',
#  'Total_registros_rejectreason_755M_3_0M',
#  'Num_categorias_distintas_education_1138M_6_0M',
#  '0_Contagem_downpmt_134A_6_0M',
#  'recorddate_4527225D_grupo_minimo1M',
#  'Num_categorias_distintas_postype_4733339M_3_0M',
#  'Min_num_letras_cancelreason_3545846M_6_0M',
#  '0_Contagem_credamount_590A_3_0M',
#  'Total_registros_status_219L_3_0M',
#  'name_4527232M_frequencia_modo1M',
#  'Max_num_letras_postype_4733339M_3_0M',
#  'name_4527232M_frequencia_modo6M',
#  'name_4527232M_contagem_total1M',
#  'name_4527232M_contagem_distintos3M',
#  'recorddate_4527225D_grupo_soma6M',
#  'Min_num_letras_inittransactioncode_279L_3_0M',
#  '0_Contagem_actualdpd_943P_3_0M',
#  'Max_num_letras_profession_152M_6_0M',
#  'Num_categorias_distintas_isbidproduct_390L_6_0M',
#  'Num_categorias_distintas_status_219L_6_0M',
#  'Max_num_letras_status_219L_3_0M',
#  'Total_registros_cancelreason_3545846M_6_0M',
#  'Max_num_letras_district_544M_3_0M',
#  '0_Contagem_credacc_credlmt_575A_6_0M',
#  'Total_registros_inittransactioncode_279L_3_0M',
#  'Min_num_letras_profession_152M_6_0M',
#  'Min_num_letras_status_219L_6_0M',
#  'Min_num_letras_inittransactioncode_279L_6_0M',
#  'Total_registros_status_219L_6_0M',
#  'Min_num_letras_status_219L_3_0M',
#  'Min_num_letras_district_544M_3_0M',
#  'diff_responsedate_4527233D1M',
#  'Min_num_letras_postype_4733339M_6_0M',
#  'Total_registros_profession_152M_3_0M',
#  'Total_registros_credtype_587L_6_0M',
#  'recorddate_4527225D_grupo_soma3M',
#  'Max_num_letras_isbidproduct_390L_3_0M',
#  'recorddate_4527225D_grupo_minimo3M',
#  '0_Contagem_mainoccupationinc_437A_6_0M',
#  'Max_num_letras_education_1138M_6_0M',
#  'Max_num_letras_education_1138M_3_0M',
#  'recorddate_4527225D_grupo_soma1M',
#  'recorddate_4527225D_grupo_range3M',
#  'Min_num_letras_rejectreason_755M_3_0M',
#  'Total_registros_district_544M_6_0M',
#  'Min_num_letras_education_1138M_6_0M',
#  'Total_registros_profession_152M_6_0M',
#  'Num_categorias_distintas_cancelreason_3545846M_6_0M',
#  'Total_registros_rejectreason_755M_6_0M',
#  'Min_num_letras_credtype_587L_6_0M',
#  'diff_responsedate_4527233D6M',
#  'Max_num_letras_rejectreason_755M_6_0M',
#  'Num_categorias_distintas_inittransactioncode_279L_6_0M',
#  'Num_categorias_distintas_status_219L_3_0M',
#  'Num_categorias_distintas_credtype_587L_3_0M',
#  'Total_registros_credtype_587L_3_0M',
#  'Max_num_letras_cancelreason_3545846M_6_0M',
#  'Total_registros_isbidproduct_390L_3_0M',
#  'Total_registros_inittransactioncode_279L_6_0M',
#  'Num_categorias_distintas_cancelreason_3545846M_3_0M',
#  '0_Contagem_mainoccupationinc_437A_3_0M',
#  'recorddate_4527225D_grupo_range6M',
#  'Min_num_letras_rejectreason_755M_6_0M',
#  'name_4527232M_contagem_total3M',
#  'Num_categorias_distintas_credtype_587L_6_0M',
#  'Total_registros_postype_4733339M_3_0M',
#  'Max_num_letras_credtype_587L_3_0M',
#  'name_4527232M_contagem_distintos1M',
#  'Min_num_letras_district_544M_6_0M',
#  'diff_lastapplicationdate_877D6M',
#  'Num_categorias_distintas_district_544M_6_0M',
#  'Total_registros_district_544M_3_0M',
#  '0_Contagem_credacc_credlmt_575A_3_0M',
#  'recorddate_4527225D_grupo_maximo6M',
#  'Min_num_letras_isbidproduct_390L_3_0M',
#  'Num_categorias_distintas_isbidproduct_390L_3_0M',
#  'Max_num_letras_isbidproduct_390L_6_0M',
#  'name_4527232M_frequencia_modo3M',
#  'Num_categorias_distintas_profession_152M_6_0M',
#  'Max_num_letras_credtype_587L_6_0M',
#  '0_Contagem_annuity_853A_6_0M',
#  'Total_registros_education_1138M_6_0M',
#  '0_Contagem_actualdpd_943P_6_0M',
#  'Min_num_letras_postype_4733339M_3_0M',
#  'Num_categorias_distintas_education_1138M_3_0M',
#  '0_Contagem_credamount_590A_6_0M',
#  'recorddate_4527225D_grupo_range1M',
#  'diff_lastapplicationdate_877D3M',
#  'Max_num_letras_district_544M_6_0M',
#  'name_4527232M_contagem_distintos6M',
#  'Num_categorias_distintas_district_544M_3_0M',
#  'Max_num_letras_rejectreason_755M_3_0M',
#  'Max_num_letras_status_219L_6_0M',
#  'Num_categorias_distintas_inittransactioncode_279L_3_0M',
#  'recorddate_4527225D_grupo_maximo1M',
#  'Max_num_letras_postype_4733339M_6_0M',
#  'Num_categorias_distintas_postype_4733339M_6_0M',
#  'name_4527232M_contagem_total6M',
#  '0_Contagem_downpmt_134A_3_0M',
#  'recorddate_4527225D_grupo_minimo6M',
#  'Num_categorias_distintas_rejectreason_755M_3_0M',
#  'Total_registros_isbidproduct_390L_6_0M',
#  'Max_num_letras_inittransactioncode_279L_3_0M',
#  'recorddate_4527225D_grupo_maximo3M',
#  'Max_num_letras_inittransactioncode_279L_6_0M',
#  'Max_num_letras_profession_152M_3_0M',
#  '0_Contagem_annuity_853A_3_0M',
#  'Min_num_letras_education_1138M_3_0M',
#  'Num_categorias_distintas_profession_152M_3_0M',
#  'Total_registros_postype_4733339M_6_0M',
#  'Total_registros_cancelreason_3545846M_3_0M',
#  'Min_num_letras_isbidproduct_390L_6_0M']
# numericas.extend(var_num)

# datas = resultado["datas"]
# outros = resultado["outros"]

# remover = ['diff_responsedate_4527233D3M',
#  'Max_num_letras_cancelreason_3545846M_3_0M',
#  'Min_num_letras_credtype_587L_3_0M',
#  'Min_num_letras_profession_152M_3_0M',
#  'Total_registros_education_1138M_3_0M',
#  'Num_categorias_distintas_rejectreason_755M_6_0M',
#  'Min_num_letras_cancelreason_3545846M_3_0M',
#  'Total_registros_rejectreason_755M_3_0M',
#  'Num_categorias_distintas_education_1138M_6_0M',
#  '0_Contagem_downpmt_134A_6_0M',
#  'recorddate_4527225D_grupo_minimo1M',
#  'Num_categorias_distintas_postype_4733339M_3_0M',
#  'Min_num_letras_cancelreason_3545846M_6_0M',
#  '0_Contagem_credamount_590A_3_0M',
#  'Total_registros_status_219L_3_0M',
#  'name_4527232M_frequencia_modo1M',
#  'Max_num_letras_postype_4733339M_3_0M',
#  'name_4527232M_frequencia_modo6M',
#  'name_4527232M_contagem_total1M',
#  'name_4527232M_contagem_distintos3M',
#  'recorddate_4527225D_grupo_soma6M',
#  'Min_num_letras_inittransactioncode_279L_3_0M',
#  '0_Contagem_actualdpd_943P_3_0M',
#  'Max_num_letras_profession_152M_6_0M',
#  'Num_categorias_distintas_isbidproduct_390L_6_0M',
#  'Num_categorias_distintas_status_219L_6_0M',
#  'Max_num_letras_status_219L_3_0M',
#  'Total_registros_cancelreason_3545846M_6_0M',
#  'Max_num_letras_district_544M_3_0M',
#  '0_Contagem_credacc_credlmt_575A_6_0M',
#  'Total_registros_inittransactioncode_279L_3_0M',
#  'Min_num_letras_profession_152M_6_0M',
#  'Min_num_letras_status_219L_6_0M',
#  'Min_num_letras_inittransactioncode_279L_6_0M',
#  'Total_registros_status_219L_6_0M',
#  'Min_num_letras_status_219L_3_0M',
#  'Min_num_letras_district_544M_3_0M',
#  'diff_responsedate_4527233D1M',
#  'Min_num_letras_postype_4733339M_6_0M',
#  'Total_registros_profession_152M_3_0M',
#  'Total_registros_credtype_587L_6_0M',
#  'recorddate_4527225D_grupo_soma3M',
#  'Max_num_letras_isbidproduct_390L_3_0M',
#  'recorddate_4527225D_grupo_minimo3M',
#  '0_Contagem_mainoccupationinc_437A_6_0M',
#  'Max_num_letras_education_1138M_6_0M',
#  'Max_num_letras_education_1138M_3_0M',
#  'recorddate_4527225D_grupo_soma1M',
#  'recorddate_4527225D_grupo_range3M',
#  'Min_num_letras_rejectreason_755M_3_0M',
#  'Total_registros_district_544M_6_0M',
#  'Min_num_letras_education_1138M_6_0M',
#  'Total_registros_profession_152M_6_0M',
#  'Num_categorias_distintas_cancelreason_3545846M_6_0M',
#  'Total_registros_rejectreason_755M_6_0M',
#  'Min_num_letras_credtype_587L_6_0M',
#  'diff_responsedate_4527233D6M',
#  'Max_num_letras_rejectreason_755M_6_0M',
#  'Num_categorias_distintas_inittransactioncode_279L_6_0M',
#  'Num_categorias_distintas_status_219L_3_0M',
#  'Num_categorias_distintas_credtype_587L_3_0M',
#  'Total_registros_credtype_587L_3_0M',
#  'Max_num_letras_cancelreason_3545846M_6_0M',
#  'Total_registros_isbidproduct_390L_3_0M',
#  'Total_registros_inittransactioncode_279L_6_0M',
#  'Num_categorias_distintas_cancelreason_3545846M_3_0M',
#  '0_Contagem_mainoccupationinc_437A_3_0M',
#  'recorddate_4527225D_grupo_range6M',
#  'Min_num_letras_rejectreason_755M_6_0M',
#  'name_4527232M_contagem_total3M',
#  'Num_categorias_distintas_credtype_587L_6_0M',
#  'Total_registros_postype_4733339M_3_0M',
#  'Max_num_letras_credtype_587L_3_0M',
#  'name_4527232M_contagem_distintos1M',
#  'Min_num_letras_district_544M_6_0M',
#  'diff_lastapplicationdate_877D6M',
#  'Num_categorias_distintas_district_544M_6_0M',
#  'Total_registros_district_544M_3_0M',
#  '0_Contagem_credacc_credlmt_575A_3_0M',
#  'recorddate_4527225D_grupo_maximo6M',
#  'Min_num_letras_isbidproduct_390L_3_0M',
#  'Num_categorias_distintas_isbidproduct_390L_3_0M',
#  'Max_num_letras_isbidproduct_390L_6_0M',
#  'name_4527232M_frequencia_modo3M',
#  'Num_categorias_distintas_profession_152M_6_0M',
#  'Max_num_letras_credtype_587L_6_0M',
#  '0_Contagem_annuity_853A_6_0M',
#  'Total_registros_education_1138M_6_0M',
#  '0_Contagem_actualdpd_943P_6_0M',
#  'Min_num_letras_postype_4733339M_3_0M',
#  'Num_categorias_distintas_education_1138M_3_0M',
#  '0_Contagem_credamount_590A_6_0M',
#  'recorddate_4527225D_grupo_range1M',
#  'diff_lastapplicationdate_877D3M',
#  'Max_num_letras_district_544M_6_0M',
#  'name_4527232M_contagem_distintos6M',
#  'Num_categorias_distintas_district_544M_3_0M',
#  'Max_num_letras_rejectreason_755M_3_0M',
#  'Max_num_letras_status_219L_6_0M',
#  'Num_categorias_distintas_inittransactioncode_279L_3_0M',
#  'recorddate_4527225D_grupo_maximo1M',
#  'Max_num_letras_postype_4733339M_6_0M',
#  'Num_categorias_distintas_postype_4733339M_6_0M',
#  'name_4527232M_contagem_total6M',
#  '0_Contagem_downpmt_134A_3_0M',
#  'recorddate_4527225D_grupo_minimo6M',
#  'Num_categorias_distintas_rejectreason_755M_3_0M',
#  'Total_registros_isbidproduct_390L_6_0M',
#  'Max_num_letras_inittransactioncode_279L_3_0M',
#  'recorddate_4527225D_grupo_maximo3M',
#  'Max_num_letras_inittransactioncode_279L_6_0M',
#  'Max_num_letras_profession_152M_3_0M',
#  '0_Contagem_annuity_853A_3_0M',
#  'Min_num_letras_education_1138M_3_0M',
#  'Num_categorias_distintas_profession_152M_3_0M',
#  'Total_registros_postype_4733339M_6_0M',
#  'Total_registros_cancelreason_3545846M_3_0M',
#  'Min_num_letras_isbidproduct_390L_6_0M',
#  'Categoria_mais_frequente_isbidproduct_390L_3_0M','Categoria_mais_frequente_isbidproduct_390L_6_0M']

# outros = [item for item in outros if item not in remover]

# #
# # --------------------------------
# #

# class Logger:
#     def __init__(self, name):
#         self.logger_name = name # Evitando conflito com o módulo logging
#         # Configuração básica do logger, adapte se necessário
#         self.internal_logger = logging.getLogger(name)
#         if not self.internal_logger.hasHandlers():
#             self.internal_logger.setLevel(logging.INFO)
#             handler = logging.StreamHandler(sys.stdout) # Importante para o redirecionamento
#             formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
#             handler.setFormatter(formatter)
#             self.internal_logger.addHandler(handler)

#     def info(self, message: str):
#         self.internal_logger.info(message)

#     def warning(self, message: str):
#         self.internal_logger.warning(message)

#     def error(self, message: str):
#         self.internal_logger.error(message)

# logger_real = Logger(name="PearsonAnalysis")
# logger_real.info("Logger para análise de Pearson inicializado.")

# output_filepath_pearson = f"{REPORTS_DIR}/07_selecao_covariaveis/numericas/pearson_v2_analysis.txt"

# original_stdout = sys.stdout
# resultados_pearson = {} 

# try:
#     with open(output_filepath_pearson, 'w', encoding='utf-8') as f_out:
#         sys.stdout = f_out

#         print("--- Iniciando cálculo da correlação de Pearson (v2) ---")
        
#         colunas_numericas_existentes = [col for col in numericas if col in df_trat2.columns]

#         colunas_para_pearson_final = []
#         if colunas_numericas_existentes:
#             schema_df = df_trat2.select(colunas_numericas_existentes).schema 
#             for field in schema_df.fields:
#                 if isinstance(field.dataType, (T.DoubleType, T.IntegerType, T.FloatType, T.LongType, T.ShortType, T.DecimalType, T.ByteType)):
#                     colunas_para_pearson_final.append(field.name)
#                 else:
#                     logger_real.warning(f"Coluna '{field.name}' listada como numérica, mas não é tipo numérico no schema ({field.dataType}). Será ignorada para Pearson.")
        
#         if len(colunas_para_pearson_final) >= 2:

#             df_para_analise_pearson = df_trat2.select(*colunas_para_pearson_final)

#             logger_real.info(f"Calculando Pearson para as colunas: {colunas_para_pearson_final}")

#             resultados_pearson = calcula_pearson_v2(
#                 dataframe=df_para_analise_pearson,    # DataFrame com apenas as colunas numéricas
#                 logger=logger_real,                   # Sua instância do logger
#                 metodo="pearson",                   # Pode manter ou mudar
#                 colunas_selecionadas=None           # Passar None aqui, pois df_para_analise_pearson já contém apenas as colunas desejadas.
#                                                     # Ou, se preferir, pode passar colunas_para_pearson_final,
#                                                     # a função validate_params interna vai confirmar.
#                                                     # Passar None é mais direto se o df já está filtrado.
#             )
#         else:
#             print("Não há colunas numéricas suficientes ou válidas para calcular a correlação de Pearson.")
#             logger_real.warning("Não há colunas numéricas suficientes ou válidas para calcular a correlação de Pearson.")
#             resultados_pearson = {} 

#         print("\n--- Resultados Finais (Dicionário de Correlação de Pearson) ---")
#         if resultados_pearson is not None and isinstance(resultados_pearson, dict):

#             resultados_pearson_cleaned = {
#                 k: (v if not (isinstance(v, float) and np.isnan(v)) else None)
#                 for k, v in resultados_pearson.items()
#             }
#             sorted_results = sorted(resultados_pearson_cleaned.items())
#             if sorted_results:
#                 for key, value in sorted_results:
#                     print(f"{key}: {value}")
#             else:
#                 print("Nenhuma correlação calculada ou o dicionário de resultados está vazio.")
#         elif resultados_pearson is None:
#             print("A função retornou None (possivelmente devido a stddev zero no início do cálculo para todos os pares).")
#         else:
#             print(f"Resultado inesperado da função: {resultados_pearson}")


#         print("\n--- Fim do cálculo de Pearson ---")

# finally:
#     sys.stdout = original_stdout

# print(f"Saída da função calcula_pearson_v2 (com dados reais) salva em: {output_filepath_pearson}")
# if resultados_pearson is not None and isinstance(resultados_pearson, dict):
#     print("Dicionário de correlação de Pearson retornado:", resultados_pearson)
# elif resultados_pearson is None:
#      print("Dicionário de correlação de Pearson retornado: None")
# else:
#     print(f"Resultado inesperado da função (fora do try/finally): {resultados_pearson}")