import gc
import json
from math import log2
from logging import Logger
from pathlib import Path, PosixPath
from pprint import pprint
from typing import Iterable
from datetime import date, datetime

import numpy as np

from pyspark.sql import SparkSession, DataFrame, Window
from pyspark.sql import functions as F
from pyspark.sql import types as T

from pyspark.ml.feature import VectorAssembler, StandardScaler, Imputer
from pyspark.ml.stat import ChiSquareTest, KolmogorovSmirnovTest
from pyspark.ml.regression import GeneralizedLinearRegression, GBTRegressor, RandomForestRegressor

from optbinning import OptimalBinning

from rotinas_engenharia import validate_params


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

from pyspark.sql import DataFrame
from pyspark.sql import functions as F
from logging import Logger

def remove_high_null_columns(
    dataframe: DataFrame,
    logger: Logger,
    colunas_chave: list[str] | None = None,
    colunas_selecionadas: list[str] | None = None
) -> tuple[dict[str, float], DataFrame]:
    
    colunas_chave = colunas_chave or []
    all_columns = dataframe.columns

    if colunas_selecionadas:
        colunas_elegiveis = validate_params(dataframe, logger, colunas_selecionadas)
    else:
        colunas_elegiveis = [col for col in all_columns if col not in colunas_chave]

    agg_exprs = [
        F.sum(F.when(F.col(col).isNull(), 1).otherwise(0)).alias(col)
        for col in colunas_elegiveis
    ]
    null_counts = dataframe.agg(*agg_exprs).first().asDict()
    total_rows = dataframe.count() or 1  

    dicionario_metricas = {
        col: null_counts[col] / total_rows for col in colunas_elegiveis
    }
    colunas_filtradas = [
        col for col in colunas_elegiveis if dicionario_metricas[col] < 0.90
    ]

    final_columns = colunas_chave + colunas_filtradas if colunas_chave else colunas_filtradas
    dataframe = dataframe.select(*final_columns)

    return dicionario_metricas, dataframe


# def remove_column_by_norm_entropy_threshold(
#     dataframe: DataFrame, logger: Logger, colunas_selecionadas: list[str] | None = None
# ) -> tuple[dict[str, float], DataFrame]:
#     dicionario_metricas: dict = {}
#     colunas_elegiveis_analise = dataframe.columns
#     lista_colunas_inelegiveis: list[str] = []

#     if colunas_selecionadas:
#         del colunas_elegiveis_analise
#         colunas_elegiveis_analise = validate_params(
#             dataframe, logger, colunas_selecionadas
#         )

#     for col in colunas_elegiveis_analise:
#         count_total_coluna = dataframe.select(col).count()
#         count_by_category = dataframe.groupBy(col).count()
#         category_probabilities = count_by_category.withColumn(
#             "probability", F.col("count") / count_total_coluna
#         )

#         num_unique_categories = dataframe.select(col).distinct().count()
#         max_entropy = log2(num_unique_categories) if num_unique_categories > 1 else 0
#         category_entropy = category_probabilities.withColumn(
#             "entropy_contribution",
#             F.when(F.col("probability") == 0, F.lit(0.0)).otherwise(
#                 -F.col("probability") * F.log2(F.col("probability"))
#             ),
#         )
#         total_entropy = category_entropy.agg(
#             F.sum("entropy_contribution").alias("entropy")
#         ).collect()[0]["entropy"]
#         normalized_entropy = total_entropy / max_entropy if max_entropy > 0 else 0
#         if normalized_entropy <= 0.05:
#             lista_colunas_inelegiveis.append(col)
#         dicionario_metricas[col] = normalized_entropy

#     colunas_elegiveis = list(
#         set(colunas_elegiveis_analise).intersection(
#             set(colunas_elegiveis_analise).difference(set(lista_colunas_inelegiveis))
#         )
#     )
#     dataframe = dataframe.select(*colunas_elegiveis)

#     return dicionario_metricas, dataframe

from pyspark.sql import DataFrame
from pyspark.sql import functions as F
from logging import Logger
from math import log2
from typing import Optional, Tuple, Dict, List

def remove_column_by_norm_entropy_threshold(
    df: DataFrame,
    logger: Logger,
    selected_columns: Optional[List[str]] = None,
    entropy_threshold: float = 0.05,
    validate_fn: Optional[callable] = None
) -> Tuple[Dict[str, float], DataFrame]:
    """
    Removes columns from a DataFrame with normalized entropy below the threshold.

    Parameters:
    - df: Input DataFrame
    - logger: Logger instance
    - selected_columns: Optional list of columns to analyze
    - entropy_threshold: Minimum normalized entropy to retain column
    - validate_fn: Optional validation function for selected columns

    Returns:
    - Dictionary of {column: normalized_entropy}
    - Filtered DataFrame
    """
    if selected_columns:
        cols = validate_fn(df, logger, selected_columns) if validate_fn else selected_columns
    else:
        cols = df.columns

    entropy_metrics = {}
    cols_to_keep = []

    for col in cols:
        category_counts = df.groupBy(col).count()

        total_count = df.select(col).count() or 1
        num_unique = df.select(col).distinct().count()
        max_entropy = log2(num_unique) if num_unique > 1 else 0.0

        if max_entropy == 0.0:
            entropy_metrics[col] = 0.0
            continue

        # Compute entropy
        with_probs = category_counts.withColumn(
            "p", F.col("count") / total_count
        ).withColumn(
            "entropy_contrib", -F.col("p") * F.log2(F.col("p"))
        )

        entropy = with_probs.agg(F.sum("entropy_contrib").alias("entropy")).first()["entropy"]
        normalized_entropy = entropy / max_entropy

        entropy_metrics[col] = normalized_entropy
        if normalized_entropy > entropy_threshold:
            cols_to_keep.append(col)

    logger.info(f"Columns removed by low entropy: {[c for c in cols if c not in cols_to_keep]}")
    return entropy_metrics, df.select(*cols_to_keep)


def remove_columns_by_norm_iqr_threshold(
    dataframe: DataFrame, logger, colunas_selecionadas: list[str] | None = None
) -> tuple[dict[str, float], DataFrame]:
    dicionario_metricas: dict[str, float] = {}
    lista_colunas_inelegiveis: list[str] = []

    colunas = (
        validate_params(dataframe, logger, colunas_selecionadas)
        if colunas_selecionadas
        else dataframe.columns
    )

    # Batch min/max computation
    agg_exprs = [F.min(c).alias(f"{c}_min") for c in colunas] + [F.max(c).alias(f"{c}_max") for c in colunas]
    min_max_row = dataframe.agg(*agg_exprs).first()

    for col in colunas:
        try:
            min_val = min_max_row[f"{col}_min"]
            max_val = min_max_row[f"{col}_max"]
            if min_val == max_val:
                lista_colunas_inelegiveis.append(col)
                dicionario_metricas[col] = 0.0
                continue

            # Approx quantiles on raw col
            q1, q3 = dataframe.approxQuantile(col, [0.25, 0.75], 0.01)

            # Scale IQR manually
            scaled_iqr = (q3 - q1) / (max_val - min_val)
            dicionario_metricas[col] = scaled_iqr

            if scaled_iqr <= 0.05:
                lista_colunas_inelegiveis.append(col)

        except Exception as e:
            logger.warning(f"Erro ao processar coluna '{col}': {e}")
            lista_colunas_inelegiveis.append(col)

    colunas_elegiveis = [c for c in colunas if c not in lista_colunas_inelegiveis]
    return dicionario_metricas, dataframe.select(*colunas_elegiveis)

# def remove_columns_by_norm_iqr_threshold(
#     dataframe: DataFrame, logger: Logger, colunas_selecionadas: list[str] | None = None
# ) -> tuple[dict[str, float], DataFrame]:
#     dicionario_metricas: dict = {}
#     colunas_elegiveis_analise = dataframe.columns
#     lista_colunas_inelegiveis: list[str] = []
#     iqr_scaled = 0

#     if colunas_selecionadas:
#         del colunas_elegiveis_analise
#         colunas_elegiveis_analise = validate_params(
#             dataframe, logger, colunas_selecionadas
#         )

#     for col in colunas_elegiveis_analise:
#         min_col = dataframe.select(F.min(col)).collect()[0][0]
#         max_col = dataframe.select(F.max(col)).collect()[0][0]

#         min_max_scaled_df = dataframe.select(
#             (F.col(col) - F.lit(min_col)) / (F.lit(max_col) - F.lit(min_col)).alias(f"{col}_scaled")
#         )
#         try:
#             q1_scaled = min_max_scaled_df.approxQuantile(f"{col}_scaled", [0.25], 0.01)[
#                 0
#             ]
#             q3_scaled = min_max_scaled_df.approxQuantile(f"{col}_scaled", [0.75], 0.01)[
#                 0
#             ]
#             iqr_scaled = q3_scaled - q1_scaled
#         except Exception as e:
#             lista_colunas_inelegiveis.append(col)
#             print(f"Erro ao calcular IQR {e}")
#             continue
#         finally:
#             if iqr_scaled <= 0.05:
#                 lista_colunas_inelegiveis.append(col)
#             dicionario_metricas[col] = iqr_scaled

#     colunas_elegiveis = list(
#         set(colunas_elegiveis_analise).intersection(
#             set(colunas_elegiveis_analise).difference(set(lista_colunas_inelegiveis))
#         )
#     )
#     dataframe = dataframe.select(*colunas_elegiveis)

#     return dicionario_metricas, dataframe


def optimal_binning(dataframe: DataFrame, logger: Logger, column_to_bin: str, target_column: str):
    step_df = dataframe.select(column_to_bin, target_column)
    x = np.array(step_df.select(column_to_bin).rdd.flatMap(lambda x: x).collect())
    y = np.array(step_df.select(target_column).rdd.flatMap(lambda x: x).collect())
    optb = OptimalBinning(name=column_to_bin, min_n_bins=2, max_n_bins=10, dtype='numerical', monotonic_trend='ascending', solver="cp")
    optb.fit(x, y)
    optb.transform(x, metric='woe')
    print( optb.binning_table.build() )
    print( optb.binning_table.analysis() )

def generate_features(dataframe: DataFrame, logger: Logger):
    pass

def input_missing_values(dataframe: DataFrame, logger: Logger):
    pass

def apply_regression_model(dataframe: DataFrame, logger: Logger) :
    pass



spark = (
    SparkSession.builder.appName("PipelineModelo")
    .master("local[12]")
    .config("spark.driver.memory", "8g")
    .config("spark.executor.memory", "40g")
    .config("spark.sql.extensions", "io.delta.sql.DeltaSparkSessionExtension")
    .config(
        "spark.sql.catalog.spark_catalog",
        "org.apache.spark.sql.delta.catalog.DeltaCatalog",
    )
    .getOrCreate()
)
sc = spark.sparkContext

sc.setJobDescription("Leitura Dataframe")
sc.setLogLevel("WARN")

def null_percentages(df):
    total_rows = df.count()
    nulls_dict = {
        col_name: (df.select(
            (F.count(F.when(F.col(col_name).isNull(), col_name)) / total_rows).alias(col_name)
        ).first()[0])
        for col_name in df.columns
    }
    return nulls_dict

logger = Logger("Pipeline Modelo")
bronze_path = Path('/home/rfileto/Portfolio/DataProcessingSH/data/bronze')
file_path = bronze_path.joinpath('train_static_0')
df_static: DataFrame = spark.read.format("delta").load(file_path.__str__())

file_path = bronze_path.joinpath('train_static_cb_0')
df_static_cb = spark.read.format("delta").load(file_path.__str__())

file_path = bronze_path.joinpath('train_base')
df_base = spark.read.format("delta").load(file_path.__str__()).select("case_id", "date_decision", "target")

sc.setJobDescription("Joins")
df_combined = df_static.join(df_static_cb, on="case_id", how="left")

sc.setJobDescription("Preparação dos dados")
sc.setJobDescription("Remoção de colunas com alto percentual de nulos")
_, step_df = remove_high_null_columns(df_combined, logger, ["case_id"])

sc.setJobDescription("Classifica colunas por definição estatística")
features = split_columns_in_types(step_df)

sc.setJobDescription("Remoção de colunas categóricas de baixa entropia")
_, step_cat_df = remove_column_by_norm_entropy_threshold(df_combined.select(features['categoricas']), logger)

sc.setJobDescription("Remoção de colunas numéricas de baixa variabilidade")
_, step_num_df = remove_columns_by_norm_iqr_threshold(df_combined.select(features['numericas']), logger)

step_df_with_target = df_base.join(step_num_df.select('case_id', *features['numericas']), on='case_id', how="left").drop("case_id")
for col in features['numericas']:
    optimal_binning(step_df_with_target, logger, col, 'target')
    
step_df_with_target = df_base.join(step_cat_df.select('case_id', *features['categoricas']), on='case_id', how="left").drop("case_id")
for col in features['categoricas']:
    optimal_binning(step_df_with_target, logger, col, 'target')
    
