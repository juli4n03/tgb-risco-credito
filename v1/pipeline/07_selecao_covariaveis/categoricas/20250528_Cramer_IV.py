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

def calcula_crammer_iv(dataframe: DataFrame):
    dicionario_correlacao: dict[str, float] = {}
    for feature_pair in combinations(dataframe.columns, 2):
        print(f"Calculado correlação de crammer para {feature_pair}")
        contingency = dataframe.groupBy(feature_pair[0], feature_pair[1]).agg(
            F.count("*").alias("count")
        )
        row_totals = contingency.groupBy(feature_pair[0]).agg(
            F.sum("count").alias("total_linha")
        )
        col_totals = contingency.groupBy(feature_pair[1]).agg(
            F.sum("count").alias("total_coluna")
        )

        row_totals = F.broadcast(row_totals)
        col_totals = F.broadcast(col_totals)
        grand_total = contingency.agg(F.sum("count").alias("total_geral")).collect()[0][
            "total_geral"
        ]

        contingency = contingency.join(row_totals, on=feature_pair[0]).join(
            col_totals, on=feature_pair[1]
        )
        contingency = contingency.withColumn(
            "esperado", (F.col("total_linha") * F.col("total_coluna")) / grand_total
        )
        contingency = contingency.withColumn(
            "chi_component",
            ((F.col("count") - F.col("esperado")) ** 2) / F.col("esperado"),
        )

        chi2 = contingency.agg(F.sum("chi_component").alias("chi2")).collect()[0][
            "chi2"
        ]
        if grand_total and chi2:
            phi2 = chi2 / grand_total
        else:
            pass
            # raise ImpossivelCalcularCorrelacaoException(f"Falha ao calcular o componente chi2 do par {feature_pair[0]}, {feature_pair[1]}")

        k = dataframe.select(feature_pair[0]).distinct().count()
        r = dataframe.select(feature_pair[1]).distinct().count()
        min_dim = min(k - 1, r - 1)
        cramer_v = sqrt(phi2 / min_dim)
        dicionario_correlacao[f"{feature_pair[0]}|{feature_pair[1]}"] = round(
            cramer_v, 4
        )
    return dicionario_correlacao

def calcula_crammer_iv_v2(dataframe: DataFrame, output_txt_filepath: Optional[str] = None) -> Dict[str, float]:
    dicionario_correlacao: Dict[str, float] = {}

    # Helper para escrever no arquivo e/ou console
    def log_message(message: str, to_console: bool = True):
        if to_console:
            print(message)
        if output_txt_filepath:
            # Usar 'a' (append) para adicionar ao arquivo
            with open(output_txt_filepath, 'a', encoding='utf-8') as f_out:
                f_out.write(message + '\n')

    if output_txt_filepath:
        # Limpa o arquivo ou cria um cabeçalho inicial na primeira chamada (ao iniciar a função)
        # Usar 'w' (write) para sobrescrever o arquivo no início da execução da função
        with open(output_txt_filepath, 'w', encoding='utf-8') as f_out:
            f_out.write("--- Log de Cálculo do V de Cramer ---\n")

    for feature_pair in combinations(dataframe.columns, 2):
        log_message(f"Calculando correlação de Cramer para {feature_pair}...")
        
        try:
            # Etapa 1: Calcular tabela de contingência
            contingency = dataframe.groupBy(feature_pair[0], feature_pair[1]).agg(
                F.count("*").alias("count")
            )
            
            if contingency.rdd.isEmpty():
                log_message(f"AVISO: Tabela de contingência vazia para {feature_pair}. Pulando.")
                dicionario_correlacao[f"{feature_pair[0]}|{feature_pair[1]}"] = float('nan')
                continue

            # Etapa 2: Calcular totais de linha, coluna e geral
            row_totals = contingency.groupBy(feature_pair[0]).agg(F.sum("count").alias("total_linha"))
            col_totals = contingency.groupBy(feature_pair[1]).agg(F.sum("count").alias("total_coluna"))
            
            grand_total_row = contingency.agg(F.sum("count").alias("total_geral")).first()

            if grand_total_row is None or grand_total_row["total_geral"] is None or grand_total_row["total_geral"] == 0:
                log_message(f"AVISO: Grand total é zero ou nulo para {feature_pair}. Pulando.")
                dicionario_correlacao[f"{feature_pair[0]}|{feature_pair[1]}"] = float('nan')
                continue
            grand_total = grand_total_row["total_geral"]

            # Etapa 3: Juntar totais e calcular valores esperados e componentes Chi^2
            contingency = contingency.join(F.broadcast(row_totals), on=feature_pair[0]) \
                                     .join(F.broadcast(col_totals), on=feature_pair[1])

            contingency = contingency.withColumn(
                "esperado", (F.col("total_linha") * F.col("total_coluna")) / grand_total
            )
            contingency = contingency.withColumn(
                "chi_component",
                F.when(F.col("esperado") == 0, 0.0) # Evita divisão por zero se esperado for 0
                 .otherwise(((F.col("count") - F.col("esperado")) ** 2) / F.col("esperado"))
            )

            # Etapa 4: Calcular Chi^2
            chi2_row = contingency.agg(F.sum("chi_component").alias("chi2")).first()
            if chi2_row is None or chi2_row["chi2"] is None:
                log_message(f"AVISO: Chi2 é nulo para {feature_pair}. Pulando.")
                dicionario_correlacao[f"{feature_pair[0]}|{feature_pair[1]}"] = float('nan')
                continue
            chi2 = chi2_row["chi2"]

            # Etapa 5: Calcular V de Cramer
            phi2 = 0.0
            if grand_total > 0 : # grand_total já foi verificado como > 0
                phi2 = chi2 / grand_total
            
            k = dataframe.select(feature_pair[0]).distinct().count()
            r = dataframe.select(feature_pair[1]).distinct().count()
            
            cramer_v = float('nan') # Default para casos onde não pode ser calculado
            if k > 1 and r > 1: # V de Cramer é definido para tabelas maiores que 1x1
                min_dim = min(k - 1, r - 1)
                if min_dim > 0:
                    if phi2 >=0: # phi2 deve ser não-negativo
                         cramer_v = sqrt(phi2 / min_dim)
                    else:
                        log_message(f"AVISO: phi2 ({phi2}) é negativo para {feature_pair}. Não é possível calcular sqrt.")
                else: # Este caso não deveria ocorrer se k > 1 e r > 1
                    log_message(f"AVISO: min_dim é zero ou menos para {feature_pair} (k={k}, r={r}), mesmo com k,r > 1. Verifique a lógica.")
            else:
                log_message(f"AVISO: Uma ou ambas as variáveis em {feature_pair} têm apenas uma categoria distinta (k={k}, r={r}). V de Cramer não aplicável.")

            # Armazenar o resultado
            current_cramer_v = round(cramer_v, 4) if not np.isnan(cramer_v) else float('nan')
            dicionario_correlacao[f"{feature_pair[0]}|{feature_pair[1]}"] = current_cramer_v
            log_message(f"  Resultado para {feature_pair}: {current_cramer_v}", to_console=False) # Log apenas para o arquivo

        except Exception as e:
            log_message(f"ERRO ao calcular V de Cramer para {feature_pair}: {e}")
            dicionario_correlacao[f"{feature_pair[0]}|{feature_pair[1]}"] = float('nan')
            continue # Pula para o próximo par

    if output_txt_filepath:
        with open(output_txt_filepath, 'a', encoding='utf-8') as f_out:
            f_out.write("\n--- Resultados Finais do V de Cramer ---\n")
            if dicionario_correlacao:
                sorted_results = sorted(dicionario_correlacao.items(), key=lambda item: str(item[1]), reverse=True) # Ordena por valor
                for key, value in sorted_results:
                    f_out.write(f"{key}: {value}\n")
            else:
                f_out.write("Nenhum resultado de V de Cramer foi calculado.\n")
        print(f"Resultados do V de Cramer também salvos em: {output_txt_filepath}")

    return dicionario_correlacao

# ----------------------------------------

#              APLICANDO CRAMMER 

# -----------------------------------------

caminho_df_final = str(BASE_CATEGORIZADA)
padrao_arquivos = os.path.join(caminho_df_final, "*.parquet")
arquivos = glob.glob(padrao_arquivos)

df_trat2 = spark.read.option("mergeSchema", "true").parquet(*arquivos)

#print("\n ------------------ \n Informações da tabela categorizada \n ------------------ \n ")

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

print(f"Número de linhas: {df_trat2.count()}")
print(f"Número de colunas: {len(df_trat2.columns)}\n")

print(f"-- Número de colunas categoricas: {len(categoricas)}")
print(f"-- Número de colunas numericas: {len(numericas)}")
print(f"-- Número de colunas datas: {len(datas)}")
print(f"-- Número de colunas outros: {len(outros)}\n")

# resultado_crammer = calcula_crammer_iv(categoricas)

# trat_cat_df = df_trat2.select(*resultado["categoricas"])

# dicionario_correlacao = calcula_crammer_iv(trat_cat_df)
# dict_json = json.dumps(dicionario_correlacao, indent=4, sort_keys=True)
# with open("correlacao.json", "w") as f:
#     f.write(dict_json)

# colunas_categoricas_validas = [col for col in resultado["categoricas"] if col in df_trat2.columns]

# if not colunas_categoricas_validas or len(colunas_categoricas_validas) < 2:
#     print("Não há colunas categóricas suficientes para calcular o V de Cramer.")
# else:
#     trat_cat_df = df_trat2.select(*colunas_categoricas_validas)

#     output_txt_file = f"{REPORTS_DIR}/07_selecao_covariaveis/categoricas/crammer_v_analysis.txt" 

#     print(f"Iniciando cálculo do V de Cramer. Logs e resultados serão salvos em: {output_txt_file}")
#     dicionario_correlacao = calcula_crammer_iv_v2(trat_cat_df, output_txt_filepath = output_txt_file)