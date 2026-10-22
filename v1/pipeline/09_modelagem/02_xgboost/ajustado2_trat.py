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

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from pyspark import SparkContext
from pyspark.sql import (SparkSession,DataFrame,Window,)
from pyspark.sql import functions as F
from pyspark.sql.functions import (col,when,lit,isnan,isnull,)
from pyspark.sql import types as T
from pyspark.sql.types import (
    StringType,
    IntegerType,
    LongType,
    FloatType,
    DoubleType,
    NumericType,
    ShortType,
    ByteType,
    BooleanType,
    DecimalType,
    DateType,
    TimestampType,
    StructType,
    StructField,
)

from pyspark.ml import Pipeline, PipelineModel
from pyspark.ml.classification import (DecisionTreeClassifier,LogisticRegression,)
from pyspark.ml.evaluation import (RegressionEvaluator,BinaryClassificationEvaluator,)
from pyspark.ml.feature import (VectorAssembler,StandardScaler,Imputer,StringIndexer,OneHotEncoder,)
from pyspark.ml.regression import (LinearRegression,GeneralizedLinearRegression,GBTRegressor,RandomForestRegressor,)
from pyspark.ml.stat import (Correlation,Summarizer,ChiSquareTest,KolmogorovSmirnovTest,)
from pyspark.ml.tuning import (ParamGridBuilder,CrossValidator,)

# from optbinning import OptimalBinning
from xgboost.spark import SparkXGBClassifier
from tgb.config import BASE_CATEGORIZADA

spark = SparkSession.builder \
    .appName("Engenharia_Analitycs") \
    .config("spark.driver.memory", "8g") \
    .config("spark.executor.memory", "8g") \
    .config("spark.sql.files.maxPartitionBytes", "2g") \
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
        #T.YearMonthIntervalType(),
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
           # T.CharType(255),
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
    print(f"Valor KS: {ks_value}")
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

def plotar_distribuicao_scores(previsoes: DataFrame, probability_col: str, label_col: str, caminho_saida: str):
    """Gera e salva um histograma da distribuição dos scores por classe."""
    extract_prob_udf = F.udf(lambda v: float(v[1]), T.FloatType())
    df_pd = previsoes.withColumn("score", extract_prob_udf(F.col(probability_col))) \
                     .select("score", label_col).toPandas()

    plt.figure(figsize=(10, 6))
    sns.histplot(data=df_pd, x='score', hue=label_col, bins=50, kde=True, palette='viridis')
    plt.title('Distribuição dos Scores de Previsão por Classe')
    plt.xlabel('Score (Probabilidade de ser Target = 1)')
    plt.ylabel('Contagem')
    plt.legend(title='Target', labels=['1 (Bom)', '0 (Mau)'])
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    caminho_completo = os.path.join(caminho_saida, "grafico_distribuicao_scores.png")
    plt.savefig(caminho_completo)
    print(f"Gráfico de distribuição de scores salvo em: {caminho_completo}")
    plt.close()

def obter_nomes_features(pipeline_model: PipelineModel, df_schema: T.StructType) -> List[str]:
    """Extrai os nomes das features do VectorAssembler no pipeline treinado."""
    vec_assembler_stage = next(s for s in pipeline_model.stages if isinstance(s, VectorAssembler))
    attrs = df_schema[vec_assembler_stage.getOutputCol()].metadata["ml_attr"]["attrs"]
    
    feature_names = []
    if "numeric" in attrs:
        feature_names.extend([attr["name"] for attr in attrs["numeric"]])
    if "binary" in attrs:
        feature_names.extend([attr["name"] for attr in attrs["binary"]])
    
    return feature_names

def plotar_e_salvar_roc(previsoes: DataFrame, evaluator: BinaryClassificationEvaluator, caminho_saida: str):
    """Gera e salva o gráfico da Curva ROC a partir das previsões."""
    roc_points = evaluator.getMetric('areaUnderROC', {evaluator.metricName: "roc"})
    plt.figure(figsize=(8, 6))
    plt.plot(roc_points.select("FPR").rdd.flatMap(lambda x: x).collect(),
             roc_points.select("TPR").rdd.flatMap(lambda x: x).collect(),
             marker='.', label='Curva ROC do Modelo')
    plt.plot([0, 1], [0, 1], 'k--', label='Classificador Aleatório')
    plt.title('Curva ROC - Desempenho no Conjunto de Teste')
    plt.xlabel('Taxa de Falsos Positivos (FPR)')
    plt.ylabel('Taxa de Verdadeiros Positivos (TPR)')
    plt.legend()
    plt.grid(True)
    caminho_completo = os.path.join(caminho_saida, "grafico_roc_teste.png")
    plt.savefig(caminho_completo)
    print(f"Gráfico ROC salvo em: {caminho_completo}")
    plt.close()

def remover_colunas_nulas(df: DataFrame, limiar: float = 0.60) -> DataFrame:
    """
    Remove colunas de um DataFrame PySpark se a proporção de valores nulos
    exceder um determinado limiar.

    :param df: O DataFrame de entrada.
    :param limiar: A proporção de nulos (entre 0.0 e 1.0) acima da qual
                   uma coluna deve ser removida. O padrão é 0.90 (90%).
    :return: Um novo DataFrame com as colunas de alta nulidade removidas.
    """
    # 1. Obter a contagem total de linhas. É uma ação, então fazemos apenas uma vez.
    total_linhas = df.count()
    
    # Se o DataFrame estiver vazio, não há nada a fazer.
    if total_linhas == 0:
        return df

    # 2. Construir uma lista de expressões de agregação para contar nulos em cada coluna.
    # Esta é a forma mais eficiente de fazer isso em uma única passagem sobre os dados.
    expressoes_agg = [
        F.sum(F.when(F.col(c).isNull(), 1).otherwise(0)).alias(c)
        for c in df.columns
    ]

    # 3. Executar a agregação para obter a contagem de nulos de todas as colunas.
    # O resultado é um DataFrame com uma única linha.
    contagem_nulos_df = df.agg(*expressoes_agg)
    
    # 4. Coletar o resultado (apenas uma linha, então é seguro) e converter para um dicionário.
    contagem_nulos_dict = contagem_nulos_df.first().asDict()

    # 5. Identificar as colunas a serem removidas.
    colunas_para_remover = [
        coluna for coluna, contagem in contagem_nulos_dict.items()
        if (contagem / total_linhas) > limiar
    ]

    # 6. Imprimir as colunas que serão removidas (útil para logging).
    if colunas_para_remover:
        print(f"Removendo {len(colunas_para_remover)} colunas com mais de {limiar:.0%} de nulos:")
        for col in colunas_para_remover:
            perc = (contagem_nulos_dict[col] / total_linhas) * 100
            print(f"  - {col} ({perc:.2f}%)")
    else:
        print("Nenhuma coluna excedeu o limiar de nulidade para remoção.")

    # 7. Retornar um novo DataFrame sem as colunas identificadas.
    df_resultado = df.drop(*colunas_para_remover)

    return df_resultado

# -----------------------------------------
#
#                IMPORTANDO TABELA
#
# -----------------------------------------

caminho_df_final = str(BASE_CATEGORIZADA)
padrao_arquivos = os.path.join(caminho_df_final, "*.parquet")
arquivos = glob.glob(padrao_arquivos)

dados = spark.read.option("mergeSchema", "true").parquet(*arquivos)

resultado = split_columns_in_types(dados, colunas_chave=["case_id", "Data_referencia", "date_decision", "target", "tipo_amostra",  'WEEK_NUM', "MONTH"])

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

# print(f"Número de linhas: {dados.count()}")
# print(f"Número de colunas: {len(dados.columns)}\n")

# print(f"-- Número de colunas categoricas: {len(categoricas)}")
# print(f"-- Número de colunas numericas: {len(numericas)}")
# print(f"-- Número de colunas datas: {len(datas)}")
# print(f"-- Número de colunas outros: {len(outros)}\n")

# #
# # Variaveis categoricas
# #
# categoricas = resultado["categoricas"]
               

# Problematicas
exc_cat = ["name_4527232M_modo3M",                                         
"name_4527232M_modo6M",                                         
"name_4527232M_modo1M",                                         
"description_5085714M3M ",                                      
"description_5085714M1M",                                       
"description_5085714M6M",     
"Categoria_mais_frequente_district_544M_6_0M",                  
"Categoria_mais_frequente_district_544M_3_0M",                  
"Categoria_mais_frequente_cancelreason_3545846M_6_0M",          
"Categoria_mais_frequente_cancelreason_3545846M_3_0M",          
"Categoria_mais_frequente_rejectreason_755M_6_0M",
"Categoria_mais_frequente_isbidproduct_390L_3_0M",
"Categoria_mais_frequente_isbidproduct_390L_6_0M"]             


# Lista vira conjunto (propriedades[diferenca])

categoricas_v2 = list(set(categoricas).difference(set(exc_cat))) 

#------------------------
#
#                TREINO\TESTE
#
# -----------------------------------------

dados_Trat = remover_colunas_nulas(dados)

(dados_treino, dados_teste) = dados_Trat.randomSplit([0.7, 0.3], seed=123)


# Cache the training data for faster access during cross-validation
dados_treino.cache()

print(f"Dados de Treino: {dados_treino.count()} linhas")
print(f"Dados de Teste: {dados_teste.count()} linhas")

# -----------------------------------------
# PIPELINE, GRID SEARCH E MODELO (XGBOOST)
# -----------------------------------------

# 1. ETAPAS DE PRÉ-PROCESSAMENTO

# Etapa 1: Indexar colunas categóricas
output_col_indexadas = [f"{col}_idx" for col in categoricas_v2]
string_indexer = StringIndexer(
    inputCols=categoricas_v2,
    outputCols=output_col_indexadas,
    handleInvalid="keep"  # 'keep' é bom para imputar nulos/categorias raras
)

# Etapa 2: Vetorizar as features
# CORREÇÃO CRÍTICA: Incluindo as variáveis numéricas no assembler.
# O modelo anterior estava ignorando completamente todas as colunas numéricas.
features_para_vetorizar = output_col_indexadas + numericas 
vector_assembler = VectorAssembler(
    inputCols=features_para_vetorizar,
    outputCol="features",
    handleInvalid="skip" # Pula linhas com valores nulos nas features
)

print("Calculando o peso para a classe minoritária...")
num_negatives = dados_treino.filter(col("target") == 0).count()
num_positives = dados_treino.filter(col("target") == 1).count()

# Avoid division by zero if one class is missing in the training set
if num_positives > 0:
    scale_pos_weight_value = num_negatives / num_positives
else:
    scale_pos_weight_value = 1.0

# Etapa 3: Modelo XGBoost
# Definido com os nomes de coluna padrão que o pipeline irá criar.
xgb_classifier = SparkXGBClassifier(
    features_col="features",
    label_col="target",
    seed=123,
    num_workers=4,
    eval_metric='auc',
    scale_pos_weight=scale_pos_weight_value
)

# Montar o pipeline
pipeline = Pipeline(stages=[
    string_indexer,
    vector_assembler,
    xgb_classifier
])

paramGrid = ParamGridBuilder() \
    .addGrid(xgb_classifier.max_depth, [3, 5, 7]) \
    .addGrid(xgb_classifier.n_estimators, [100, 200, 300]) \
    .addGrid(xgb_classifier.learning_rate, [0.1, 0.05]) \
    .addGrid(xgb_classifier.subsample, [0.7, 0.8, 0.9]) \
    .addGrid(xgb_classifier.colsample_bytree, [0.7, 0.8]) \
    .addGrid(xgb_classifier.gamma, [0, 0.1]) \
    .build()

# 2. AVALIADOR (Ainda necessário para avaliar o modelo final)
evaluator = BinaryClassificationEvaluator(
    labelCol="target",
    rawPredictionCol="probability",
    metricName="areaUnderROC"
)

crossval = CrossValidator(
    estimator=pipeline,
    estimatorParamMaps=paramGrid,
    evaluator=evaluator,
    numFolds=5,
    parallelism=2,
    seed=123
)


# 3. TREINAMENTO
# ## MODIFICADO ## - Treinando o pipeline diretamente, sem Cross-Validation.
print("\nIniciando o treinamento do modelo XGBoost com parâmetros fixos...")
pipeline_model = pipeline.fit(dados_Trat)
print("Treinamento concluído.")

# Liberar o cache
dados_treino.unpersist()


# 4. APLIQUE O MODELO TREINADO NOS DADOS DE TESTE
# ## MODIFICADO ## - Usando o 'pipeline_model' diretamente.
print("\nFazendo previsões nos dados de teste...")
previsoes_teste = pipeline_model.transform(dados_teste)
ks_value = calcular_ks(previsoes_teste, 'probability', 'target')

print("Previsões concluídas.")

# Cache das previsões para acelerar as múltiplas avaliações abaixo
previsoes_teste.cache()


# 5. AVALIE E MOSTRE OS RESULTADOS
auc = evaluator.evaluate(previsoes_teste)

# Extrair o modelo XGBoost do pipeline treinado
xgb_model_trained = pipeline_model.stages[-1]
best_params = xgb_model_trained.extractParamMap()


print("\n------------------ RESULTADOS XGBOOST ------------------\n")
print("Parâmetros do Modelo Treinado:")
# Acessamos o valor usando o próprio objeto de parâmetro como chave
# print(f"  - max_depth: {best_params[xgb_model_trained.max_depth]}")
# print(f"  - n_estimators: {best_params[xgb_model_trained.n_estimators]}")
# print(f"  - learning_rate: {best_params[xgb_model_trained.learning_rate]}\n")

print(" MÉTRICAS DE PERFORMANCE NO CONJUNTO DE TESTE:")
print(f"   - Área Sob a Curva ROC (AUC): {auc:.4f}")
print(f"   - Kolmogorov-Smirnov (KS):   {ks_value:.4f}")
print("\n---------------------------------------------------------\n")



# --- GERAÇÃO E SALVAMENTO DOS GRÁFICOS ---
caminho_saida_imagens = "Graficos_XGBoost"
os.makedirs(caminho_saida_imagens, exist_ok=True)


# Função para plotar ROC - A mesma da versão anterior, mas colocada aqui para manter o bloco completo.
def plotar_e_salvar_roc(previsoes: DataFrame, label_col: str, prob_col: str, caminho_saida: str):
    """Gera e salva o gráfico da Curva ROC usando BinaryClassificationMetrics."""
    from pyspark.ml.evaluation import BinaryClassificationMetrics

    preds_and_labels = previsoes.select(prob_col, label_col).rdd.map(
        lambda row: (float(row[prob_col][1]), float(row[label_col]))
    )

    metrics = BinaryClassificationMetrics(preds_and_labels)
    roc_points = metrics.roc.toPandas()

    plt.figure(figsize=(8, 6))
    plt.plot(roc_points['FPR'], roc_points['TPR'], marker='.', label='Curva ROC do Modelo')
    plt.plot([0, 1], [0, 1], 'k--', label='Classificador Aleatório')
    plt.title('Curva ROC - Desempenho no Conjunto de Teste')
    plt.xlabel('Taxa de Falsos Positivos (FPR)')
    plt.ylabel('Taxa de Verdadeiros Positivos (TPR)')
    plt.legend()
    plt.grid(True)
    caminho_completo = os.path.join(caminho_saida, "grafico_roc_teste.png")
    plt.savefig(caminho_completo)
    print(f"Gráfico ROC salvo em: {caminho_completo}")
    plt.close()

# Gerar e salvar gráfico da curva ROC
plotar_e_salvar_roc(previsoes_teste, 'target', 'probability', caminho_saida_imagens)

# Gerar e salvar o gráfico KS de teste
plotar_e_salvar_ks(previsoes_teste, 'probability', 'target', caminho_saida_imagens)

# Gerar e salvar o gráfico de distribuição de scores
plotar_distribuicao_scores(previsoes_teste, 'probability', 'target', caminho_saida_imagens)

# Liberar o cache das previsões
previsoes_teste.unpersist()


# 6. IMPORTÂNCIA DAS FEATURES DO MODELO
print("\n IMPORTÂNCIA DAS FEATURES (FEATURE IMPORTANCE)\n")

# ## MODIFICADO ## - A lógica agora usa 'pipeline_model' em vez de 'cv_model.bestModel'
# O restante da lógica para extrair os nomes permanece o mesmo.
vec_assembler_stage = pipeline_model.stages[-2]
attrs = previsoes_teste.schema[vec_assembler_stage.getOutputCol()].metadata["ml_attr"]["attrs"]
feature_names_raw = [attrs['numeric'][i]['name'] for i in range(len(features_para_vetorizar))]

final_feature_names = []
for name in feature_names_raw:
    final_feature_names.append(name[:-4] if name.endswith("_idx") else name)

importances = xgb_model_trained.getFeatureImportances()

importance_df = pd.DataFrame(
    list(zip(final_feature_names, importances.values())),
    columns=["Variável (Feature)", "Importância"]
).sort_values(by="Importância", ascending=False)

print("Importância das variáveis (Top 30, ordenadas pela contribuição ao modelo):")
pd.set_option('display.float_format', '{:.4f}'.format)
print(importance_df.head(30).to_string(index=False))

print("\n---------------------------------------------------------\n")
print("Processo finalizado com sucesso.")

