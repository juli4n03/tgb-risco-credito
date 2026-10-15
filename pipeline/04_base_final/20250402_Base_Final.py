############################################
#                                          #
#              Pacotes e Spark             #
#                                          #
############################################

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.functions import count, sum, round, when, lit
from pyspark.sql.functions import expr, array, struct, col, explode, regexp_extract, input_file_name, to_date, concat_ws, last_day
from pyspark.sql import DataFrame 
from pyspark.sql.window import Window
from pyspark.sql.types import (StructType, StructField, StringType, IntegerType, 
                             LongType, FloatType, DoubleType, DecimalType, 
                             DateType, TimestampType, NumericType)

# Imports para manipulação de arquivos e paths
from pathlib import Path
import os
import glob
import gc
import shutil
from datetime import datetime, date

# Imports para visualização e análise de dados
import pandas as pd
import matplotlib.pyplot as plt

# Imports para geração de relatório Excel
import openpyxl
from openpyxl.drawing.image import Image
from io import BytesIO
from typing import List, Dict, Optional, Union, Tuple

# Configurações gerais
import logging
import warnings
import re
import sys
import time
from functools import reduce
from dateutil.relativedelta import relativedelta
from tgb.config import AMOSTRA_ESTRATIFICADA, BASE_FINAL, FEATURES_COMPLETAS

spark = SparkSession.builder \
    .appName("Base Final - Joins") \
    .config("spark.driver.memory", "12g") \
    .config("spark.executor.memory", "12g") \
    .config("spark.sql.files.maxPartitionBytes", "128MB") \
    .config("spark.sql.shuffle.partitions", "200") \
    .config("spark.driver.maxResultSize", "12g") \
    .config("spark.network.timeout", "800s") \
    .config("spark.executor.heartbeatInterval", "60s") \
    .config("spark.driver.port", "50001") \
    .config("spark.driver.host", "localhost") \
    .config("spark.dynamicAllocation.enabled", "false") \
    .getOrCreate()

##############################################################################
#                                                                            #
#                                Tabela Base                                 #
#                                                                            #
##############################################################################

# caminho_tabela_base = str(AMOSTRA_ESTRATIFICADA)
# padrao_arquivos = os.path.join(caminho_tabela_base, "*.parquet")
# arquivos = glob.glob(padrao_arquivos)

# tabela_base = spark.read.option("mergeSchema", "true").parquet(*arquivos)

# tabela_base = tabela_base.withColumn("Data_referencia", last_day(
#     concat_ws("-", col("month").substr(1, 4), col("month").substr(5, 2), col("month").substr(5, 2)).cast("date")
# ))

# qtd_linhas = tabela_base.count()
# qtd_colunas = len(tabela_base.columns) 
# print("\n=== Tabela tabela base ===")
# print(f"""Qtnd Linhas: {qtd_linhas} e Qtnd Colunas: {qtd_colunas}\n""")

# print("\nColunas da tabela base")
# print(tabela_base.columns[:5])

#tabela_base.groupBy("Data_referencia").count().show()

##############################################################################
#                                                                            #
#                                    applprev                                #
#                                                                            #
##############################################################################

# caminho_applprev = f"{FEATURES_COMPLETAS}/applrev/applrev_completa"
# padrao_arquivos = os.path.join(caminho_applprev, "*.parquet")
# arquivos = glob.glob(padrao_arquivos)

# applprev = spark.read.option("mergeSchema", "true").parquet(*arquivos)
# qtd_linhas = applprev.count()
# qtd_colunas = len(applprev.columns) 
# print("\n=== Tabela applprev ===")
# print(f"""Qtnd Linhas: {qtd_linhas} e Qtnd Colunas: {qtd_colunas}\n""")

# print("\nColunas da tabela applprev")
# print(applprev.columns[:5])

#applprev.groupBy("data_referencia").count().show()

##############################################################################
#                                                                            #
#                                    bureau_b1                               #
#                                                                            #
##############################################################################

# caminho_bureau_b1 = f"{FEATURES_COMPLETAS}/bureau_b1"
# padrao_arquivos = os.path.join(caminho_bureau_b1, "*.parquet")
# arquivos = glob.glob(padrao_arquivos)

# bureau_b1 = spark.read.option("mergeSchema", "true").parquet(*arquivos)
# qtd_linhas = bureau_b1.count()
# qtd_colunas = len(bureau_b1.columns) 
# print("\n=== Tabela bureau_b1 ===")
# print(f"""Qtnd Linhas: {qtd_linhas} e Qtnd Colunas: {qtd_colunas}\n""")

# print("\nColunas da tabela bureau_b1")
# print(bureau_b1.columns[:10])

#bureau_b1.groupBy("Data_referencia").count().show()

##############################################################################
#                                                                            #
#                                    bureau_b2                               #
#                                                                            #
##############################################################################

# caminho_bureau_b2 = f"{FEATURES_COMPLETAS}/bureau_b2"
# padrao_arquivos = os.path.join(caminho_bureau_b2, "*.parquet")
# arquivos = glob.glob(padrao_arquivos)

# bureau_b2 = spark.read.option("mergeSchema", "true").parquet(*arquivos)
# qtd_linhas = bureau_b2.count()
# qtd_colunas = len(bureau_b2.columns) 
# print("\n=== Tabela bureau_b2 ===")
# print(f"""Qtnd Linhas: {qtd_linhas} e Qtnd Colunas: {qtd_colunas}\n""")

# print("\nColunas da tabela bureau_b2")
# print(bureau_b2.columns[:10])

#bureau_b2.groupBy("Data_referencia").count().show()

##############################################################################
#                                                                            #
#                                     person                                 #
#                                                                            #
##############################################################################

# caminho_person = f"{FEATURES_COMPLETAS}/person"
# padrao_arquivos = os.path.join(caminho_person, "*.parquet")
# arquivos = glob.glob(padrao_arquivos)

# person = spark.read.option("mergeSchema", "true").parquet(*arquivos)

# qtd_linhas = person.count()
# qtd_colunas = len(person.columns) 
# print("\n=== Tabela person ===")
# print(f"""Qtnd Linhas: {qtd_linhas} e Qtnd Colunas: {qtd_colunas}\n""")

# print("\nColunas da tabela person")
# print(person.columns[:10])

#bureau_b2.groupBy("Data_referencia").count().show()

##############################################################################
#                                                                            #
#                                     static                                 #
#                                                                            #
##############################################################################

# caminho_static = f"{FEATURES_COMPLETAS}/static"
# padrao_arquivos = os.path.join(caminho_static, "*.parquet")
# arquivos = glob.glob(padrao_arquivos)

# static = spark.read.option("mergeSchema", "true").parquet(*arquivos)
# qtd_linhas = static.count()
# qtd_colunas = len(static.columns) 
# print("\n=== Tabela static ===")
# print(f"""Qtnd Linhas: {qtd_linhas} e Qtnd Colunas: {qtd_colunas}\n""")

# print("\nColunas da tabela static")
# print(static.columns[:10])

#static.groupBy("Data_referencia").count().show()

##############################################################################
#                                                                            #
#                                  static_cb                                 #
#                                                                            #
##############################################################################

# caminho_static_cb = f"{FEATURES_COMPLETAS}/static_cb"
# padrao_arquivos = os.path.join(caminho_static_cb, "*.parquet")
# arquivos = glob.glob(padrao_arquivos)

# static_cb = spark.read.option("mergeSchema", "true").parquet(*arquivos)

# static_cb = static_cb.withColumn("Data_referencia", last_day(
#     concat_ws("-", col("month").substr(1, 4), col("month").substr(5, 2), col("month").substr(5, 2)).cast("date")
# ))

# qtd_linhas = static_cb.count()
# qtd_colunas = len(static_cb.columns) 
# print("\n=== Tabela static_cb ===")
# print(f"""Qtnd Linhas: {qtd_linhas} e Qtnd Colunas: {qtd_colunas}\n""")

# print("\nColunas da tabela static_cb")
# print(static_cb.columns[:10])

#static_cb.groupBy("Data_referencia").count().show()

##############################################################################
#                                                                            #
#                                  tax_registry                              #
#                                                                            #
##############################################################################

caminho_tax_registry = f"{FEATURES_COMPLETAS}/tax_registry"
padrao_arquivos = os.path.join(caminho_tax_registry, "*.parquet")
arquivos = glob.glob(padrao_arquivos)

tax_registry = spark.read.option("mergeSchema", "true").parquet(*arquivos)
qtd_linhas = tax_registry.count()
qtd_colunas = len(tax_registry.columns) 
print("\n=== Tabela tax_registry ===")
print(f"""Qtnd Linhas: {qtd_linhas} e Qtnd Colunas: {qtd_colunas}\n""")

# print("\nColunas da tabela tax_registry")
# print(tax_registry.columns[:10])

#ax_registry.groupBy("Data_referencia").count().show()

##############################################################################
#                                                                            #
#                                    Joins                                   #
#                                                                            #
##############################################################################

#
# Join 1
#

# print("\n=== Tabela Join 1 ===")

# base_join1 = tabela_base.join(
#              applprev, on=["case_id", "Data_referencia"], how="left")

# qtd_linhas = base_join1.count()
# qtd_colunas = len(base_join1.columns)
# print(f"""Qtd linhas: {qtd_linhas} e Qtd colunas: {qtd_colunas} """)

# caminho_saida = str(BASE_FINAL)
# base_join1.write.parquet(caminho_saida, mode="overwrite")

#
# Join 2
#

# Importando Join 1

# caminho_person = f"{BASE_FINAL}/base_join_1"
# padrao_arquivos = os.path.join(caminho_person, "*.parquet")
# arquivos = glob.glob(padrao_arquivos)

# base_join1 = spark.read.option("mergeSchema", "true").parquet(*arquivos)

# qtd_linhas = base_join1.count()
# qtd_colunas = len(base_join1.columns) 
# print("\n=== Tabela base_join1 ===")
# print(f"""Qtnd Linhas: {qtd_linhas} e Qtnd Colunas: {qtd_colunas}\n""")

# colunas_para_excluir = ['month', 'week_num', 'target',"date_decision"]
# bureau_b1 = bureau_b1.drop(*colunas_para_excluir)

# base_join2 = base_join1.join(
#              bureau_b1, on=["case_id", "Data_referencia"], how="left")

# qtd_linhas = base_join2.count()
# qtd_colunas = len(base_join2.columns)
# print(f"""Qtd linhas: {qtd_linhas} e Qtd colunas: {qtd_colunas} """)

# caminho_saida = f"{BASE_FINAL}/base_join_2"

# base_join2.write.parquet(caminho_saida, mode="overwrite")

#
# Join 3
#

# Importando Join 2

# caminho_person = f"{BASE_FINAL}/base_join_2"
# padrao_arquivos = os.path.join(caminho_person, "*.parquet")
# arquivos = glob.glob(padrao_arquivos)

# base_join2 = spark.read.option("mergeSchema", "true").parquet(*arquivos)

# qtd_linhas = base_join2.count()
# qtd_colunas = len(base_join2.columns) 
# print("\n=== Tabela base_join2 ===")
# print(f"""Qtnd Linhas: {qtd_linhas} e Qtnd Colunas: {qtd_colunas}\n""")

# colunas_para_excluir = ['month', 'week_num', 'target',"date_decision"]
# bureau_b2 = bureau_b2.drop(*colunas_para_excluir)

# base_join3 = base_join2.join(
#              bureau_b2, on=["case_id", "Data_referencia"], how="left")

# qtd_linhas = base_join2.count()
# qtd_colunas = len(base_join2.columns)
# print(f"""Qtd linhas: {qtd_linhas} e Qtd colunas: {qtd_colunas} """)

# caminho_saida = f"{BASE_FINAL}/base_join_3"

# base_join3.write.parquet(caminho_saida, mode="overwrite")


# #
# # Join 4
# #

# # Importando Join 3

# caminho_person = f"{BASE_FINAL}/base_join_3"
# padrao_arquivos = os.path.join(caminho_person, "*.parquet")
# arquivos = glob.glob(padrao_arquivos)

# base_join3 = spark.read.option("mergeSchema", "true").parquet(*arquivos)

# qtd_linhas = base_join3.count()
# qtd_colunas = len(base_join3.columns) 
# print("\n=== Tabela base_join3 ===")
# print(f"""Qtnd Linhas: {qtd_linhas} e Qtnd Colunas: {qtd_colunas}\n""")

# colunas_para_excluir = ['month', 'week_num', 'target',"date_decision"]
# person = person.drop(*colunas_para_excluir)

# base_join4 = base_join3.join(
#              person, on=["case_id", "Data_referencia"], how="left")

# qtd_linhas = base_join3.count()
# qtd_colunas = len(base_join3.columns)
# print(f"""Qtd linhas: {qtd_linhas} e Qtd colunas: {qtd_colunas} """)

# caminho_saida = f"{BASE_FINAL}/base_join_4"

# base_join3.write.parquet(caminho_saida, mode="overwrite")


# #
# # Join 5
# #

# # Importando Join 4

# caminho_person = f"{BASE_FINAL}/base_join_4"
# padrao_arquivos = os.path.join(caminho_person, "*.parquet")
# arquivos = glob.glob(padrao_arquivos)

# base_join4 = spark.read.option("mergeSchema", "true").parquet(*arquivos)

# qtd_linhas = base_join4.count()
# qtd_colunas = len(base_join4.columns) 
# print("\n=== Tabela base_join4 ===")
# print(f"""Qtnd Linhas: {qtd_linhas} e Qtnd Colunas: {qtd_colunas}\n""")

# colunas_para_excluir = ['month', 'week_num', 'target',"date_decision"]
# static = static.drop(*colunas_para_excluir)

# base_join5 = base_join4.join(
#              static, on=["case_id", "Data_referencia"], how="left")

# qtd_linhas = base_join5.count()
# qtd_colunas = len(base_join5.columns)
# print(f"""Qtd linhas: {qtd_linhas} e Qtd colunas: {qtd_colunas} """)

# caminho_saida = f"{BASE_FINAL}/base_join_5"

# base_join5.write.parquet(caminho_saida, mode="overwrite")

# #
# # Join 6
# #

# # Importando Join 5

# caminho_person = f"{BASE_FINAL}/base_join_5"
# padrao_arquivos = os.path.join(caminho_person, "*.parquet")
# arquivos = glob.glob(padrao_arquivos)

# base_join5 = spark.read.option("mergeSchema", "true").parquet(*arquivos)

# qtd_linhas = base_join5.count()
# qtd_colunas = len(base_join5.columns) 
# print("\n=== Tabela base_join5 ===")
# print(f"""Qtnd Linhas: {qtd_linhas} e Qtnd Colunas: {qtd_colunas}\n""")

# colunas_para_excluir = ['month', 'week_num', 'target',"date_decision"]
# static_cb = static_cb.drop(*colunas_para_excluir)

# base_join6 = base_join5.join(
#              static_cb, on=["case_id", "Data_referencia"], how="left")

# qtd_linhas = base_join6.count()
# qtd_colunas = len(base_join6.columns)
# print(f"""Qtd linhas: {qtd_linhas} e Qtd colunas: {qtd_colunas} """)

# caminho_saida = f"{BASE_FINAL}/base_join_6"

# base_join6.write.parquet(caminho_saida, mode="overwrite")

#
# Join 7
#

# Importando Join 6

caminho_person = f"{BASE_FINAL}/base_join_6"
padrao_arquivos = os.path.join(caminho_person, "*.parquet")
arquivos = glob.glob(padrao_arquivos)

base_join6 = spark.read.option("mergeSchema", "true").parquet(*arquivos)

qtd_linhas = base_join6.count()
qtd_colunas = len(base_join6.columns) 
print("\n=== Tabela base_join6 ===")
print(f"""Qtnd Linhas: {qtd_linhas} e Qtnd Colunas: {qtd_colunas}\n""")

colunas_para_excluir = ['month', 'week_num', 'target',"date_decision"]
tax_registry = tax_registry.drop(*colunas_para_excluir)

base_join7 = base_join6.join(
             tax_registry, on=["case_id", "Data_referencia"], how="left")

qtd_linhas = base_join7.count()
qtd_colunas = len(base_join7.columns)
print(f"""Qtd linhas: {qtd_linhas} e Qtd colunas: {qtd_colunas} """)

caminho_saida = f"{BASE_FINAL}/base_join_7"

base_join7.write.parquet(caminho_saida, mode="overwrite")