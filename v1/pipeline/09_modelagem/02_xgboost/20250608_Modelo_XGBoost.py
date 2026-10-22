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
from tgb.config import BASE_MODELAGEM_TRATADA, PROCESSED_DIR, REPORTS_DIR

spark = SparkSession.builder \
    .appName("Engenharia_Analitycs") \
    .config("spark.driver.memory", "4g") \
    .config("spark.executor.memory", "4g") \
    .config("spark.sql.files.maxPartitionBytes", "2g") \
    .config("spark.sql.shuffle.partitions", "200") \
    .config("spark.driver.maxResultSize", "4g") \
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

# -----------------------------------------
#
#                IMPORTANDO TABELA
#
# -----------------------------------------

caminho_df_final = str(BASE_MODELAGEM_TRATADA)
padrao_arquivos = os.path.join(caminho_df_final, "*.parquet")
arquivos = glob.glob(padrao_arquivos)

dados = spark.read.option("mergeSchema", "true").parquet(*arquivos)

resultado = split_columns_in_types(dados, colunas_chave=["case_id", "Data_referencia", "date_decision", "target", "tipo_amostra",  'WEEK_NUM', "MONTH"])

#
# Variaveis categoricas
#
categoricas = resultado["categoricas"]
               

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
"Categoria_mais_frequente_rejectreason_755M_6_0M"]             


# Lista vira conjunto (propriedades[diferenca])

categoricas_v2 = list(set(categoricas).difference(set(exc_cat))) 

# print(categoricas_v2)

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

# print("\n ------------------ \n Perfil Categorico \n ------------------ \n ")

# perfil_categorico = perfil_colunas_categoricas(dados, categoricas)
# perfil_categorico.show(n = 400, truncate = False)

# -----------------------------------------
#
#                TREINO\TESTE
#
# -----------------------------------------

(dados_treino, dados_teste) = dados.randomSplit([0.7, 0.3], seed=123)

# -----------------------------------------
# PIPELINE, GRID SEARCH E MODELO (XGBOOST)
# -----------------------------------------

# 1. ETAPAS DE PRÉ-PROCESSAMENTO (somente categóricas)

# Etapa 1: Indexar colunas categóricas
output_col_indexadas = [f"{col}_indexada" for col in categoricas_v2]
string_indexer = StringIndexer(
    inputCols=categoricas_v2, 
    outputCols=output_col_indexadas, 
    handleInvalid="keep"
)

# Etapa 2: Vetorizar as features
todas_features = output_col_indexadas  # só há categóricas
vector_assembler = VectorAssembler(
    inputCols=todas_features,
    outputCol="features"
)

# Etapa 3: Modelo XGBoost
xgb_classifier = SparkXGBClassifier(
    features_col="features",
    label_col="target",
    seed=123
)

# Montar o pipeline
pipeline = Pipeline(stages=[
    string_indexer,
    vector_assembler,
    xgb_classifier
])

# 2. GRADE DE HIPERPARÂMETROS
paramGrid = ParamGridBuilder() \
    .addGrid(xgb_classifier.max_depth, [3, 5]) \
    .addGrid(xgb_classifier.n_estimators, [50, 100]) \
    .addGrid(xgb_classifier.learning_rate, [0.1, 0.05]) \
    .build()

# 3. AVALIADOR
evaluator = BinaryClassificationEvaluator(
    rawPredictionCol="rawPrediction", 
    labelCol="target", 
    metricName="areaUnderROC"
)

# 4. CROSSVALIDATOR
crossval = CrossValidator(
    estimator=pipeline,
    estimatorParamMaps=paramGrid,
    evaluator=evaluator,
    numFolds=3,
    parallelism=2,
    seed=123
)

# 5. TREINAMENTO
print("Iniciando o treinamento com Cross-Validation (XGBoost)...")
cv_model = crossval.fit(dados_treino)
print("Treinamento concluído.")

# 6. APLIQUE O MELHOR MODELO NOS DADOS DE TESTE
print("Fazendo previsões nos dados de teste com o melhor modelo XGBoost...")
previsoes_teste = cv_model.bestModel.transform(dados_teste)
print("Previsões concluídas.")

# 7. AVALIE E MOSTRE OS RESULTADOS
auc = evaluator.evaluate(previsoes_teste)
ks_value = calcular_ks(previsoes_teste, 'probability', 'target')

# Extrair os melhores parâmetros do modelo XGBoost
best_xgb_model = cv_model.bestModel.stages[-1]
best_params = best_xgb_model.extractParamMap()

print("\n------------------ RESULTADOS XGBOOST ------------------\n")
print("Melhores Parâmetros encontrados:")
print(f"  - max_depth: {best_xgb_model.getMaxDepth()}")
print(f"  - n_estimators: {best_xgb_model.getNEstimators()}")
print(f"  - learning_rate: {best_xgb_model.getLearningRate()}\n")

print(" MÉTRICAS DE PERFORMANCE NO CONJUNTO DE TESTE:")
print(f"   - Área Sob a Curva ROC (AUC): {auc:.4f}")
print(f"   - Kolmogorov-Smirnov (KS):   {ks_value:.4f}")
print("\n---------------------------------------------------------\n")

# --- GERAÇÃO E SALVAMENTO DOS GRÁFICOS ---
caminho_saida_imagens = f"{REPORTS_DIR}/09_modelagem/graficos_xgboost"
os.makedirs(caminho_saida_imagens, exist_ok=True)

# Gerar e salvar gráfico da curva ROC
plotar_e_salvar_roc(previsoes_teste, evaluator, caminho_saida_imagens)

# Gerar e salvar o gráfico KS de teste (sua função original)
plotar_e_salvar_ks(previsoes_teste, 'probability', 'target', caminho_saida_imagens)

# Gerar e salvar o gráfico de distribuição de scores
plotar_distribuicao_scores(previsoes_teste, 'probability', 'target', caminho_saida_imagens)

# 8. IMPORTÂNCIA DAS FEATURES DO MODELO
print("\n IMPORTÂNCIA DAS FEATURES (FEATURE IMPORTANCE)\n")
# Em modelos de árvore, analisamos a importância das features em vez dos coeficientes.

# 1. Extrair o melhor modelo XGBoost do Pipeline
best_xgb_model = cv_model.bestModel.stages[-1]

# 2. Extrair o assembler para obter os nomes das features
assembler_stage = cv_model.bestModel.stages[-2]
feature_names = assembler_stage.getInputCols()

# 3. Obter o dicionário de importâncias
importances = best_xgb_model.getFeatureImportances()

importance_df = pd.DataFrame(
    list(zip(feature_names, importances.values())),
    columns=["Variável (Feature)", "Importância"]
).sort_values(by="Importância", ascending=False)

print("Importância das variáveis (ordenadas pela contribuição ao modelo):")
pd.set_option('display.float_format', '{:.4f}'.format)
print(importance_df.to_string(index=False))

print("\n---------------------------------------------------------\n")
print("Processo finalizado com sucesso.")


# --------------------------------------------------------------------------
# 6. RESULTADOS
# --------------------------------------------------------------------------

# print("\nDataFrame Transformado (colunas selecionadas):")
# # Seleciona algumas colunas para facilitar a visualização
# columns_to_show = ["id"] + categoricas + [f"{c}_ohe" for c in categoricas] + ["features"]
# df_transformed.select(columns_to_show).show(truncate=False)

# print("\nSchema do DataFrame Transformado:")
# df_transformed.printSchema()

# print("\n ------------------ \n Exportando arquivo \n ------------------ \n ")

# caminho_saida = f"{PROCESSED_DIR}/09_xgboost"

# df_transformed.write.parquet(caminho_saida, mode="overwrite")

# print("\n Arquivo exportado \n  ")
