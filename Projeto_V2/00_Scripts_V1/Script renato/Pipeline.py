import os
import json
from typing import NamedTuple
from collections import namedtuple
from logging import Logger
from pprint import pprint
from math import sqrt
from pathlib import Path
from itertools import combinations
from pyspark import SparkContext
from pyspark.sql import SparkSession, DataFrame
from pyspark.sql import functions as F
from pyspark.sql import types as T

from rotinas_engenharia import (
    calcula_pearson_v2,
    remove_colunas_com_baixo_percentual_unicidade,
    calcula_pearson,
    calcula_crammer_iv,
    categoriza_variaveis_numericas,
)

os.environ["SPARK_HOME"] = "/opt/spark"

spark: SparkSession = SparkSession.builder.appName("ExemploParquet").getOrCreate()
sc = spark.sparkContext

sc.setJobDescription("Calculando Crammer IV")
sc.setLogLevel("WARN")


class ImpossivelCalcularCorrelacaoException(Exception):
    pass


class ColunasFornecidasInvalidaException(Exception):
    pass


sc.addJobTag("Seleção de colunas")




sc.addJobTag("Crammer")


# logger = Logger("TGNet")

# df = spark.read.parquet(
#     "/home/rfileto/Portfolio/DataProcessingSH/dados/home-credit/parquet/train/train_applprev_1_*.parquet"
# )
# print(df.count())

# label_df = spark.read.parquet(
#     "/home/rfileto/Portfolio/DataProcessingSH/dados/home-credit/parquet/trat/train_base.parquet"
# )
# print(len(df.columns))

# dc_colunas = split_columns_in_types(df)
# trat_cat_df = df.select(*dc_colunas["categoricas"])
# print(f"Colunas categóricas encontradas: {len(dc_colunas['categoricas'])}")
# print(f"Colunas data encontradas: {len(dc_colunas['datas'])}")
# print(f"Colunas numéricas encontradas: {len(dc_colunas['numericas'])}")
# print(f"Colunas outros encontradas: {len(dc_colunas['outros'])}")


# dicionario_metricas, trat_cat_df = remove_colunas_com_alto_percentual_nulos(
#     trat_cat_df, logger
# )
# dict_json = json.dumps(dicionario_metricas, indent=4, sort_keys=True)
# with open("pct_cat_nulos_coluna.json", "w") as f:
#     f.write(dict_json)


# print(len(trat_cat_df.columns))

# dicionario_metricas, trat_cat_df = (
#     remove_colunas_cat_com_baixo_percentual_variabilidade(trat_cat_df, logger)
# )
# dict_json = json.dumps(dicionario_metricas, indent=4, sort_keys=True)
# with open("entropia_normalizada_coluna.json", "w") as f:
#     f.write(dict_json)

# print(len(trat_cat_df.columns))

# dicionario_correlacao = calcula_crammer_iv(trat_cat_df)
# dict_json = json.dumps(dicionario_correlacao, indent=4, sort_keys=True)
# with open("correlacao.json", "w") as f:
#     f.write(dict_json)


# trat_num_df = df.select(*dc_colunas["numericas"])

# dicionario_metricas, trat_num_df = remove_colunas_com_alto_percentual_nulos(
#     trat_num_df, logger
# )
# dict_json = json.dumps(dicionario_metricas, indent=4, sort_keys=True)
# with open("pct_num_nulos_coluna.json", "w") as f:
#     f.write(dict_json)

# print(
#     f"Colunas total {len(dc_colunas['numericas'])}, removidas {len(dc_colunas['numericas']) - len(trat_num_df.columns)}. Pecentual restante: {100 * round((len(dc_colunas['numericas']) - len(trat_num_df.columns)) / len(dc_colunas['numericas']), 2)}%"
# )

# dicionario_metricas, trat_num_df = (
#     remove_colunas_num_com_baixo_percentual_variabilidade(trat_num_df, logger)
# )
# dict_json = json.dumps(dicionario_metricas, indent=4, sort_keys=True)
# with open("iqr_normalizado.json", "w") as f:
#     f.write(dict_json)

# print(
#     f"Colunas total {len(dc_colunas['numericas'])}, removidas {len(dc_colunas['numericas']) - len(trat_num_df.columns)}. Pecentual restante: {100 * round((len(dc_colunas['numericas']) - len(trat_num_df.columns)) / len(dc_colunas['numericas']), 2)}%"
# )

# split_num_df = label_df.select("case_id", "target").join(
#     df.select("case_id", *trat_num_df.columns), on="case_id", how="inner"
# )

# dicionario_metricas = calcula_pearson_v2(split_num_df.drop("case_id"), logger)
# dict_json = json.dumps(dicionario_metricas, indent=4, sort_keys=True)
# with open("pearson.json", "w") as f:
#     f.write(dict_json)

# categoriza_variaveis_numericas(split_num_df, logger)
