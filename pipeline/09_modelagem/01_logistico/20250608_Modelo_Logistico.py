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
from pyspark.sql.types import (StringType,IntegerType,LongType,FloatType,DoubleType,NumericType,ShortType,
ByteType,BooleanType,DecimalType,DateType,TimestampType,StructType,StructField,)

from pyspark.ml import Pipeline, PipelineModel
from pyspark.ml.classification import (DecisionTreeClassifier,LogisticRegression,)
from pyspark.ml.evaluation import (RegressionEvaluator,BinaryClassificationEvaluator,)
from pyspark.ml.feature import (VectorAssembler,StandardScaler,Imputer,StringIndexer,OneHotEncoder,)
from pyspark.ml.regression import (LinearRegression,GeneralizedLinearRegression,GBTRegressor,RandomForestRegressor,)
from pyspark.ml.stat import (Correlation,Summarizer,ChiSquareTest,KolmogorovSmirnovTest,)
from pyspark.ml.tuning import (ParamGridBuilder,CrossValidator,)

# from optbinning import OptimalBinning
from xgboost.spark import SparkXGBClassifier
from tgb.config import BASE_MODELAGEM_TRATADA, DADOS_COM_SCORE, REPORTS_DIR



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
    Prepara os dados, plota e salva o gráfico da estatística KS,
    assumindo que target=1 são os 'maus' e target=0 são os 'bons'.
    """
    # Extrai a probabilidade da classe positiva (assumida como 'mau pagador')
    extract_prob_udf = F.udf(lambda v: float(v[1]), T.FloatType())
    previsoes_com_prob = previsoes.withColumn("prob_mau", extract_prob_udf(probabilidade_col))

    # Converte para Pandas APENAS as colunas necessárias para a plotagem
    df_pandas = previsoes_com_prob.select("prob_mau", target_col).toPandas()
    
    # Ordena por score (probabilidade de ser mau) em ordem decrescente
    # Os indivíduos com maior risco (score mais alto) ficam no topo.
    df_pandas = df_pandas.sort_values(by="prob_mau", ascending=False).reset_index(drop=True)

    # Contagem total de maus e bons pagadores
    total_maus = (df_pandas[target_col] == 1).sum()
    total_bons = (df_pandas[target_col] == 0).sum()

    if total_maus == 0 or total_bons == 0:
        print("AVISO: Não foi possível gerar o gráfico KS pois não há amostras de uma das classes.")
        return

    # Calcula as curvas cumulativas
    # acum_maus: % de maus pagadores capturados ao percorrer a população ordenada por risco
    # acum_bons: % de bons pagadores capturados ao percorrer a população ordenada por risco
    df_pandas['acum_maus'] = (df_pandas[target_col] == 1).cumsum() / total_maus
    df_pandas['acum_bons'] = (df_pandas[target_col] == 0).cumsum() / total_bons
    
    # Calcula a estatística KS em cada ponto (diferença entre as curvas)
    df_pandas['ks'] = df_pandas['acum_maus'] - df_pandas['acum_bons']

    # Encontra o valor máximo de KS e o ponto onde ele ocorre
    ks_max = df_pandas['ks'].max()
    ponto_ks = df_pandas['ks'].idxmax()
    
    # --- Plotagem do Gráfico ---
    plt.figure(figsize=(10, 7))
    
    # A curva dos maus pagadores (target=1) deve subir rápido
    plt.plot(df_pandas.index / len(df_pandas), df_pandas['acum_maus'], label='Acum. de Maus Pagadores (target=1)')
    
    # A curva dos bons pagadores (target=0) deve subir lentamente
    plt.plot(df_pandas.index / len(df_pandas), df_pandas['acum_bons'], label='Acum. de Bons Pagadores (target=0)')
    
    # Linha vertical que representa o valor máximo do KS
    plt.plot([ponto_ks / len(df_pandas), ponto_ks / len(df_pandas)], 
             [df_pandas['acum_bons'][ponto_ks], df_pandas['acum_maus'][ponto_ks]], 
             'k--', label=f'KS = {ks_max:.4f}')

    plt.title('Gráfico de Kolmogorov-Smirnov (KS) - Dados de Teste')
    plt.xlabel('Percentil da População (ordenado por score)')
    plt.ylabel('Percentual Acumulado')
    plt.legend(loc='lower right')
    plt.grid(True)
    
    # Salva a figura
    nome_arquivo = "grafico_ks_teste.png"
    caminho_completo = os.path.join(caminho_saida, nome_arquivo)
    plt.savefig(caminho_completo)
    print(f"\nGráfico KS de teste foi salvo em: {caminho_completo}")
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
#
#       PIPELINE, GRID SEARCH E MODELO (APENAS CATEGÓRICAS)
#
# ----------------------------------------

# 1. DEFINA AS ETAPAS DE PRÉ-PROCESSAMENTO
# ----------------------------------------------------------------

# Nomes das colunas categóricas a serem processadas
colunas_categoricas = categoricas_v2 

# Definindo nomes intermediários e finais
nomes_indexados = [f"{col}_indexada" for col in colunas_categoricas] # Saída do Indexer
nomes_vetorizados = [f"{col}_ohe" for col in colunas_categoricas]    # Saída do OHE

# Etapa 1: Converter String -> Índice Numérico
# Gera colunas com final "_indexada"
string_indexer = StringIndexer(
    inputCols=colunas_categoricas, 
    outputCols=nomes_indexados, 
    handleInvalid="keep"
)

# Etapa 1.2: Converter Índice -> Vetor Binário (Dummy)
# inputCols deve ser IGUAL ao outputCols do passo anterior (nomes_indexados)
one_hot_encoder = OneHotEncoder(
    inputCols=nomes_indexados,       # CORREÇÃO AQUI: Usar a lista correta
    outputCols=nomes_vetorizados,    # Gera colunas com final "_ohe"
    dropLast=True 
)

# Etapa 2: Juntar os vetores binários em um único vetor de features
# inputCols deve ser IGUAL ao outputCols do OneHotEncoder (nomes_vetorizados)
vector_assembler = VectorAssembler(
    inputCols=nomes_vetorizados, 
    outputCol="features"
)
# Etapa 3: Definir o modelo de Regressão Logística (ainda não treinado)
# lr_custom = LogisticRegression(featuresCol="features", labelCol="target")

# lr_custom = LogisticRegression(
#     featuresCol="features", 
#     labelCol="target", 
#     elasticNetParam=0
# )

lr_custom = LogisticRegression(
    featuresCol="features", 
    labelCol="target", 
    regParam=0.001,       # <--- VALOR FIXO
    elasticNetParam=0.0,  # <--- VALOR FIXO
    family="binomial"
)

# Montar o pipeline simplificado
# pipeline = Pipeline(stages=[
#     string_indexer, 
#     vector_assembler, 
#     lr_custom
# ])

pipeline = Pipeline(stages=[
    string_indexer, 
    one_hot_encoder, # Adicionado aqui
    vector_assembler, 
    lr_custom
])


# 2. DEFINA A GRADE DE HIPERPARÂMETROS PARA A BUSCA
# ----------------------------------------------------------------

# paramGrid = ParamGridBuilder() \
#     .addGrid(lr_custom.regParam, [0.1, 0.01, 0.001]) \
#     .addGrid(lr_custom.elasticNetParam, [0.0, 0.5, 1.0]) \
#     .build()

paramGrid = ParamGridBuilder() \
    .addGrid(lr_custom.regParam, [0.001, 0.01, 0.1, 1.0, 10.0]) \
    .build()


# 3. DEFINA O AVALIADOR
# ----------------------------------------------------------------
evaluator = BinaryClassificationEvaluator(
    rawPredictionCol="rawPrediction", 
    labelCol="target", 
    metricName="areaUnderROC"
)


# 4. CONFIGURE O CROSSVALIDATOR
# ----------------------------------------------------------------
# O CrossValidator usará o pipeline simplificado.
crossval = CrossValidator(
    estimator=pipeline,
    estimatorParamMaps=paramGrid,
    evaluator=evaluator,
    numFolds=3,
    parallelism=2,
    seed=123
)


# 5. TREINE O MODELO USANDO O CROSSVALIDATOR
# ----------------------------------------------------------------

# print("Iniciando o treinamento com Cross-Validation (apenas features categóricas)...")
# cv_model = crossval.fit(dados_treino)
# print("Treinamento concluído.")


# 5.1 TREINE O MODELO USANDO O CROSSVALIDATOR
# ----------------------------------------------------------------

print("Iniciando o treinamento direto do modelo final (Pipeline)...")
modelo_final = pipeline.fit(dados_treino)


# 6. APLIQUE O MELHOR MODELO ENCONTRADO NOS DADOS DE TESTE
# ----------------------------------------------------------------

print("Fazendo previsões nos dados de teste com o melhor modelo...")
#previsoes_teste = modelo_final.bestModel.transform(dados_teste)
previsoes_teste = modelo_final.transform(dados_teste)
print("Previsões concluídas.")


# 7. AVALIE E MOSTRE OS RESULTADOS
# ----------------------------------------------------------------
auc = evaluator.evaluate(previsoes_teste)

ks_value = calcular_ks(previsoes_teste, 'probability', 'target')

# Extrair os melhores parâmetros encontrados do melhor modelo
#best_lr_model = modelo_final.bestModel.stages[-1]
best_lr_model = modelo_final.stages[-1]
best_regParam = best_lr_model.getRegParam()
best_elasticNetParam = best_lr_model.getElasticNetParam()

print("\n------------------ RESULTADOS ------------------\n")
print(f"Melhor Parâmetro 'regParam' encontrado: {best_regParam}")
print(f"Melhor Parâmetro 'elasticNetParam' encontrado: {best_elasticNetParam}\n")
print("📊 MÉTRICAS DE PERFORMANCE NO CONJUNTO DE TESTE:")
print(f"  - Área Sob a Curva ROC (AUC): {auc:.4f}")
print(f"  - Kolmogorov-Smirnov (KS):   {ks_value:.4f}")
print("\n------------------------------------------------\n")


# # --- GERAÇÃO E SALVAMENTO DOS GRÁFICOS ---
# caminho_saida_imagens = f"{REPORTS_DIR}/09_modelagem/graficos"
# os.makedirs(caminho_saida_imagens, exist_ok=True)

# # Gerar e salvar o gráfico da curva ROC (código original)
# if hasattr(best_lr_model, 'summary'):
#     trainingSummary = best_lr_model.summary
#     roc_df_treino = trainingSummary.roc.toPandas()
    
#     plt.figure(figsize=(8, 6))
#     plt.plot(roc_df_treino['FPR'], roc_df_treino['TPR'], marker='o', label=f"Curva ROC de Treino (AUC = {trainingSummary.areaUnderROC:.3f})")
#     plt.plot([0, 1], [0, 1], 'k--', label="Classificador Aleatório")
#     plt.xlabel('Taxa de Falsos Positivos (FPR)')
#     plt.ylabel('Taxa de Verdadeiros Positivos (TPR)')
#     plt.title('Visualização da Curva ROC (Dados de Treino)')
#     plt.legend()
#     plt.grid(True)
    
#     caminho_completo = os.path.join(caminho_saida_imagens, "curva_roc_treino.png")
#     plt.savefig(caminho_completo)
#     print(f"Gráfico da curva ROC de treino foi salvo em: {caminho_completo}")
#     plt.close()

# # Gerar e salvar o gráfico KS de teste
# plotar_e_salvar_ks(previsoes_teste, 'probability', 'target', caminho_saida_imagens)

# ----------------------------------------------------------------
# 8. COEFICIENTES E VARIÁVEIS DO MODELO (CORRIGIDO)
# ----------------------------------------------------------------

print("\n🔍 ANÁLISE DOS COEFICIENTES DO MODELO FINAL\n")

# 1. Extrair o melhor modelo e dados
#best_lr_model = modelo_final.bestModel.stages[-1]
best_lr_model = modelo_final.stages[-1]
coefficients = best_lr_model.coefficients
intercept = best_lr_model.intercept

print(f"Intercepto (Referência Base): {intercept:.4f}\n")

# 2. Obter metadados da coluna 'features'
features_col_name = best_lr_model.getFeaturesCol()
feature_metadata = previsoes_teste.schema[features_col_name].metadata

try:
    # Acessa os atributos (attrs). O Spark divide em 'numeric', 'binary', 'nominal'
    attrs = feature_metadata['ml_attr']['attrs']
    
    # Dicionário para mapear {indice: nome_da_variavel}
    idx_to_name = {}

    # Varre todos os tipos de atributos (binary, numeric, nominal)
    for attr_type, attr_list in attrs.items():
        for attr in attr_list:
            idx_to_name[attr['idx']] = attr['name']
    
    # Ordena os nomes pelo índice para bater com o vetor de coeficientes
    feature_names = [idx_to_name[i] for i in range(len(coefficients))]

    # 3. Criar DataFrame Pandas
    coefs_df = pd.DataFrame(
        zip(feature_names, coefficients.toArray()),
        columns=["Variável", "Coeficiente"]
    )
    
    # Criar colunas auxiliares para interpretação
    coefs_df["Efeito"] = coefs_df["Coeficiente"].apply(lambda x: "Aumenta Risco" if x > 0 else "Diminui Risco")
    coefs_df["Coeficiente_Abs"] = coefs_df["Coeficiente"].abs()
    
    # Ordenar por importância (magnitude absoluta)
    coefs_df_sorted = coefs_df.sort_values(by="Coeficiente_Abs", ascending=False).drop(columns="Coeficiente_Abs")

    print("Top 20 Variáveis mais impactantes:")
    pd.set_option('display.max_rows', None)
    pd.set_option('display.float_format', '{:.4f}'.format)
    print(coefs_df_sorted.head(20).to_string(index=False))

    # Salvar tabela completa em CSV para você analisar com calma
    caminho_saida_imagens = f"{REPORTS_DIR}/09_modelagem/logistico" 
    caminho_csv = os.path.join(caminho_saida_imagens, "coeficientes_modelo.csv")
    coefs_df_sorted.to_csv(caminho_csv, index=False, sep=";")
    print(f"\n📄 Tabela completa de coeficientes salva em: {caminho_csv}")

except Exception as e:
    print(f"Erro ao extrair metadados: {e}")
    print("Coeficientes brutos:")
    print(coefficients)

print("\n------------------------------------------------\n")

# --------------------------------------------------------------------------
# 6. RESULTADOS
# --------------------------------------------------------------------------

# --------------------------------------------------------------------------
#
#           EXPORTAÇÃO DA BASE COM PREDIÇÕES PARA ALINHAMENTO DE SCORE
#
# --------------------------------------------------------------------------

# print("\n🚀 INICIANDO A EXPORTAÇÃO DA BASE DE DADOS COM AS PREDIÇÕES...")

# print("   - Aplicando o pipeline de transformação e o modelo em toda a base de dados...")
# base_com_previsoes = cv_model.bestModel.transform(dados)

# print("   - Criando a coluna 'score' com a probabilidade da classe positiva...")
# extract_prob_udf = F.udf(lambda v: float(v[1]) if v is not None else None, T.FloatType())

# base_com_score = base_com_previsoes.withColumn(
#     "score", 
#     extract_prob_udf(F.col("probability"))
# )

# print("   - Selecionando as colunas finais para a exportação...")
# colunas_para_exportar = [
#     "case_id",
#     "date_decision",
#     "target",
#     "prediction",
#     "probability",
#     "score"
# ]

# df_final_export = base_com_score.select(colunas_para_exportar)

# caminho_saida = str(DADOS_COM_SCORE)

# print(f"   - Salvando os resultados em formato Parquet no caminho: {caminho_saida}")
# df_final_export.write.parquet(caminho_saida, mode="overwrite")

# print("\n✅ EXPORTAÇÃO CONCLUÍDA COM SUCESSO!")
# print("A base de dados com as probabilidades está pronta para a próxima etapa de alinhamento de score.\n")

# print("Amostra do arquivo final gerado:")
# df_final_export.show(10, truncate=False)

