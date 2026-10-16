import os
from logging import Logger
from pprint import pprint
from math import log, sqrt, log2
from pathlib import Path
from itertools import combinations
from pyspark import SparkContext
from pyspark.sql import SparkSession, DataFrame, Window
from pyspark.sql import functions as F
from pyspark.sql import types as T
from pyspark.ml.stat import Correlation, Summarizer
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.classification import DecisionTreeClassifier
from pyspark.ml import Pipeline


# caminho_arquivos = Path("/home/rfileto/Portfolio/DataProcessingSH/dados/home-credit/parquet_files/train")
# lista_tuplas_arquivos: list[tuple[str,str,str]] = []
# for file in sorted(caminho_arquivos.iterdir()):
#     nome_arquivo_sem_extensao = file.name.split(".")[0]
#     lista_tuplas_arquivos.append(nome_arquivo_sem_extensao.rpartition("_"))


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







def remove_colunas_com_baixo_percentual_unicidade(
    dataframe: DataFrame, logger: Logger, colunas_selecionadas: list[str] | None = None
) -> tuple[dict[str, float], DataFrame]:
    dicionario_metricas: dict = {}
    colunas_elegiveis_analise = dataframe.columns
    lista_colunas_inelegiveis: list[str] = []

    if colunas_selecionadas:
        del colunas_elegiveis_analise
        colunas_elegiveis_analise = validate_params(
            dataframe, logger, colunas_selecionadas
        )

    for col in colunas_elegiveis_analise:
        count_total_coluna = dataframe.select(col).count()
        count_distinct_coluna = dataframe.select(col).distinct().count()
        pct_uniqueness = count_distinct_coluna / count_total_coluna
        if pct_uniqueness < 0.01:
            lista_colunas_inelegiveis.append(col)
        dicionario_metricas[col] = pct_uniqueness

    colunas_elegiveis = list(
        set(colunas_elegiveis_analise).intersection(
            set(colunas_elegiveis_analise).difference(set(lista_colunas_inelegiveis))
        )
    )
    dataframe = dataframe.select(*colunas_elegiveis)

    return dicionario_metricas, dataframe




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
    logger: Logger,
    metodo: str = "pearson",
    colunas_selecionadas: list[str] | None = None,
):
    print(f"Calculado a correlação de {metodo}")

    colunas_elegiveis_analise = dataframe.columns

    if colunas_selecionadas:
        del colunas_elegiveis_analise
        colunas_elegiveis_analise = validate_params(
            dataframe, logger, colunas_selecionadas
        )

    dicionario_correlacao: dict[str, float] = {}
    for feature_pair in combinations(colunas_elegiveis_analise, 2):
        mean_x_y = dataframe.agg(
            F.mean(feature_pair[0]).alias("mean_x"),
            F.mean(feature_pair[1]).alias("mean_y"),
        ).collect()[0]
        mean_x = mean_x_y["mean_x"]
        mean_y = mean_x_y["mean_y"]

        stddev_x_y = dataframe.agg(
            F.stddev(feature_pair[0]).alias("stddev_x"),
            F.stddev(feature_pair[1]).alias("stddev_y"),
        ).collect()[0]
        stddev_x = stddev_x_y["stddev_x"]
        stddev_y = stddev_x_y["stddev_y"]

        if stddev_x == 0 or stddev_y == 0:
            return None

        numerator_covariance = dataframe.agg(
            F.sum(
                (F.col(feature_pair[0]) - F.lit(mean_x))
                * (F.col(feature_pair[1]) - F.lit(mean_y))
            ).alias("covariance_numerator")
        ).collect()[0]["covariance_numerator"]
        n = dataframe.count()
        covariance_xy = numerator_covariance / n

        pearson_corr = covariance_xy / (stddev_x * stddev_y)

        dicionario_correlacao[f"{feature_pair[0]}|{feature_pair[1]}"] = round(
            pearson_corr, 4
        )
        print(feature_pair, pearson_corr)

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
