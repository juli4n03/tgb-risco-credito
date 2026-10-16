# Databricks notebook source
# MAGIC %md
# MAGIC
# MAGIC # Importando pacotes

# COMMAND ----------

# Imports essenciais do PySpark
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.functions import count, col, sum, round, when
from pyspark.sql.functions import expr, array, struct, col, explode, regexp_extract
from pyspark.sql import DataFrame 
from pyspark.sql.window import Window
from datetime import datetime, date
from pyspark.sql.types import (StructType, StructField, StringType, IntegerType, 
                              LongType, FloatType, DoubleType, DecimalType, 
                              DateType, TimestampType, NumericType, BooleanType)

# Imports para manipulação de arquivos e paths
from pathlib import Path
import os
import glob

# Imports para visualização e análise de dados
import pandas as pd
import matplotlib.pyplot as plt

from typing import List, Dict, Optional, Union, Tuple

# Configurações gerais
import logging
import warnings
import re
import sys

from functools import reduce

# COMMAND ----------

# MAGIC %md
# MAGIC #  Iniciando Spark 

# COMMAND ----------

spark = SparkSession.builder \
    .appName("Data_Profile") \
    .config("spark.driver.memory", "8g") \
    .config("spark.executor.memory", "8g") \
    .config("spark.sql.files.maxPartitionBytes", "128MB") \
    .config("spark.sql.shuffle.partitions", "200") \
    .config("spark.driver.maxResultSize", "2g") \
    .config("spark.network.timeout", "800s") \
    .config("spark.executor.heartbeatInterval", "60s") \
    .config("spark.driver.port", "50001") \
    .config("spark.driver.host", "localhost") \
    .config("spark.dynamicAllocation.enabled", "false") \
    .getOrCreate()


# COMMAND ----------

# MAGIC %md
# MAGIC # Funções

# COMMAND ----------

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import StructType, StructField, StringType, DoubleType

def mapear_colunas_agg(colunas):
    grupos = {"numericas": [], "categoricas": [], "datas": [], "outras": []}
    
    regras = {
        'P': 'numericas', 'A': 'numericas', 'T': 'numericas',
        'D': 'datas',
        'M': 'categoricas', 'L': 'categoricas'
    }
    
    for col in colunas:
        # Usamos uma expressão regular para encontrar a letra NPL (letra maiúscula isolada)
        # Ela procura uma letra maiúscula que venha antes de um número ou sublinhado
        match = re.search(r'([PADTML])(_|$)', col)
        
        if match:
            letra_npl = match.group(1)
            tipo = regras.get(letra_npl, "outras")
            grupos[tipo].append(col)
        else:
            grupos["outras"].append(col)
            
    return grupos

from pyspark.sql import DataFrame
from pyspark.sql import functions as F
from pyspark.sql.types import (StructType, StructField, StringType, DoubleType, 
                                LongType, BooleanType, IntegerType)
from typing import List

def perfil_colunas_numericas(df: DataFrame, colunas: List[str], precision: int = 20) -> DataFrame:
    """
    Gera perfil estatístico para colunas numéricas com tratamento de segurança 
    para valores nulos e erros de casting.
    """
    schema = StructType([
        StructField("coluna", StringType(), False),
        StructField("contagem", DoubleType(), True),
        StructField("media", DoubleType(), True),
        StructField("desvio", DoubleType(), True),
        StructField("variancia", DoubleType(), True),
        StructField("min", DoubleType(), True),
        StructField("max", DoubleType(), True),
        StructField("nulls", DoubleType(), True),
        StructField("perc_nulos", DoubleType(), True),
        StructField("p5", DoubleType(), True),
        StructField("p10", DoubleType(), True),
        StructField("q1", DoubleType(), True),
        StructField("median", DoubleType(), True),
        StructField("q3", DoubleType(), True),
        StructField("p90", DoubleType(), True),
        StructField("p95", DoubleType(), True),
        StructField("IQR", DoubleType(), True),
        StructField("lim_inf", DoubleType(), True),
        StructField("lim_sup", DoubleType(), True),
        StructField("qtd_outlier_inf", LongType(), True),
        StructField("qtd_outlier_sup", LongType(), True),
        StructField("variabilidade", BooleanType(), True),
        StructField("flag_perc_nulo", IntegerType(), True),
        StructField("variavel_eleita", StringType(), True)
    ])

    final_result = []
    
    for coluna in colunas:
        # Expressão para percentis
        percentiles_expr = F.expr(f"percentile_approx({coluna}, array(0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95), {precision})")
        
        # Coleta de estatísticas básicas com tratamento de erro
        stats = df.select(
            F.count(coluna).cast("double").alias("contagem"),
            F.count(F.when(F.col(coluna).isNull(), True)).cast("double").alias("nulls"),
            F.mean(coluna).alias("media"),
            F.stddev(coluna).alias("desvio"),
            F.variance(coluna).alias("variancia"),
            F.min(coluna).cast("double").alias("min"),
            F.max(coluna).cast("double").alias("max"),
            percentiles_expr.alias("percentiles")
        ).first()

        # --- Tratamento de Segurança (Evita o erro de NoneType) ---
        # Se stats for None (DF vazio) ou contagem for 0, usamos valores padrão
        if not stats or stats["contagem"] == 0:
            res_percentiles = [0.0] * 7
            contagem = 0.0
            nulls = float(stats["nulls"]) if stats else 0.0
            media, desvio, variancia, v_min, v_max = 0.0, 0.0, 0.0, 0.0, 0.0
        else:
            # Caso a coluna exista mas os percentis falhem (ex: tudo null)
            res_percentiles = stats["percentiles"] if stats["percentiles"] is not None else [0.0] * 7
            contagem = float(stats["contagem"])
            nulls = float(stats["nulls"])
            media = float(stats["media"] or 0.0)
            desvio = float(stats["desvio"] or 0.0)
            variancia = float(stats["variancia"] or 0.0)
            v_min = float(stats["min"] or 0.0)
            v_max = float(stats["max"] or 0.0)

        # Desempacotamento seguro
        p5, p10, q1, median, q3, p90, p95 = res_percentiles

        # Cálculos de métricas derivadas
        total = contagem + nulls
        perc_nulos = (nulls / total * 100) if total > 0 else 0.0
        
        iqr = q3 - q1
        lim_inf = q1 - (1.5 * iqr)
        lim_sup = q3 + (1.5 * iqr)

        # Cálculo de Outliers apenas se houver dados
        if contagem > 0:
            outliers = df.select(
                F.sum(F.when(
                    (F.col(coluna).isNotNull()) & 
                    ((F.col(coluna) < lim_inf) | (F.col(coluna) > lim_sup)), 
                    1
                ).otherwise(0)).alias('total_outliers'),
                F.sum(F.when(
                    (F.col(coluna).isNotNull()) & (F.col(coluna) < lim_inf), 
                    1
                ).otherwise(0)).alias('qtd_outlier_inf')
            ).first()
            
            total_outliers = int(outliers["total_outliers"] or 0)
            qtd_outlier_inf = int(outliers["qtd_outlier_inf"] or 0)
            qtd_outlier_sup = total_outliers - qtd_outlier_inf
        else:
            qtd_outlier_inf, qtd_outlier_sup = 0, 0
        
        # Variabilidade e Flags
        variabilidade = (desvio / media > 0.1) if media != 0 else False
        flag_perc_nulo = 1 if perc_nulos > 5 else 0
        variavel_eleita = "Eleita" if variabilidade and flag_perc_nulo == 0 else "Não Eleita"

        metrics_dict = {
            "coluna": coluna,
            "contagem": contagem,
            "media": media,
            "desvio": desvio,
            "variancia": variancia,
            "min": v_min,
            "max": v_max,
            "nulls": nulls,
            "perc_nulos": perc_nulos,
            "p5": float(p5 or 0.0),
            "p10": float(p10 or 0.0),
            "q1": float(q1 or 0.0),
            "median": float(median or 0.0),
            "q3": float(q3 or 0.0),
            "p90": float(p90 or 0.0),
            "p95": float(p95 or 0.0),
            "IQR": float(iqr),
            "lim_inf": float(lim_inf),
            "lim_sup": float(lim_sup),
            "qtd_outlier_inf": qtd_outlier_inf,
            "qtd_outlier_sup": qtd_outlier_sup,
            "variabilidade": variabilidade,
            "flag_perc_nulo": flag_perc_nulo,
            "variavel_eleita": variavel_eleita
        }
        final_result.append(metrics_dict)

    return df.sparkSession.createDataFrame(final_result, schema=schema)

def perfil_colunas_numericas_otimizado(df: DataFrame, colunas: List[str], batch_size: int = 25) -> DataFrame:
    # Definimos o schema explicitamente para evitar o erro de merge de tipos
    schema_saida = StructType([
        StructField("coluna", StringType(), False),
        StructField("contagem", DoubleType(), True),
        StructField("media", DoubleType(), True),
        StructField("desvio", DoubleType(), True),
        StructField("min", DoubleType(), True),
        StructField("max", DoubleType(), True),
        StructField("nulls", DoubleType(), True),
        StructField("perc_nulos", DoubleType(), True),
        StructField("p5", DoubleType(), True),
        StructField("p10", DoubleType(), True),
        StructField("q1", DoubleType(), True),
        StructField("median", DoubleType(), True),
        StructField("q3", DoubleType(), True),
        StructField("p90", DoubleType(), True),
        StructField("p95", DoubleType(), True),
        StructField("IQR", DoubleType(), True),
        StructField("lim_inf", DoubleType(), True),
        StructField("lim_sup", DoubleType(), True),
        StructField("variabilidade", BooleanType(), True),
        StructField("flag_perc_nulo", IntegerType(), True),
        StructField("variavel_eleita", StringType(), True)
    ])

    final_results = []
    
    for i in range(0, len(colunas), batch_size):
        lote = colunas[i:i + batch_size]
        print(f"Processando lote: {i} até {i + len(lote)}...")
        
        exprs_estatisticas = []
        for c in lote:
            c_safe = F.expr(f"try_cast({c} as double)")
            exprs_estatisticas.extend([
                F.count(c).alias(f"{c}_count"),
                F.count(F.when(F.col(c).isNull(), True)).alias(f"{c}_nulls"),
                F.mean(c_safe).alias(f"{c}_mean"),
                F.stddev(c_safe).alias(f"{c}_stddev"),
                F.min(c_safe).alias(f"{c}_min"),
                F.max(c_safe).alias(f"{c}_max"),
                F.expr(f"percentile_approx({c}, array(0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95))").alias(f"{c}_percentiles")
            ])
            
        res_lote = df.select(exprs_estatisticas).first().asDict()
        
        for c in lote:
            # Forçamos todos os valores numéricos para float
            count = float(res_lote[f"{c}_count"] or 0.0)
            nulls = float(res_lote[f"{c}_nulls"] or 0.0)
            media = float(res_lote[f"{c}_mean"] or 0.0)
            desvio = float(res_lote[f"{c}_stddev"] or 0.0)
            v_min = float(res_lote[f"{c}_min"] or 0.0)
            v_max = float(res_lote[f"{c}_max"] or 0.0)
            
            percentis = res_lote[f"{c}_percentiles"]
            if not percentis or len(percentis) < 7:
                percentis = [0.0] * 7
            
            # Garantimos que cada percentil seja float
            p5, p10, q1, median, q3, p90, p95 = [float(p or 0.0) for p in percentis]
            
            iqr = q3 - q1
            lim_inf = q1 - (1.5 * iqr)
            lim_sup = q3 + (1.5 * iqr)
            
            total = count + nulls
            perc_nulos = (nulls / total * 100) if total > 0 else 0.0
            variabilidade = (desvio / media > 0.1) if media != 0 else False
            flag_perc_nulo = 1 if perc_nulos > 5 else 0
            
            final_results.append({
                "coluna": c, "contagem": count, "media": media, "desvio": desvio,
                "min": v_min, "max": v_max, "nulls": nulls, "perc_nulos": perc_nulos,
                "p5": p5, "p10": p10, "q1": q1, "median": median, "q3": q3, 
                "p90": p90, "p95": p95, "IQR": iqr, "lim_inf": lim_inf, "lim_sup": lim_sup,
                "variabilidade": variabilidade, "flag_perc_nulo": int(flag_perc_nulo),
                "variavel_eleita": "Eleita" if variabilidade and flag_perc_nulo == 0 else "Não Eleita"
            })

    # Ao criar o DataFrame, passamos o schema explicitamente
    return spark.createDataFrame(final_results, schema=schema_saida)
    
def perfil_colunas_categoricas_otimizado(df: DataFrame, colunas: List[str], batch_size: int = 25) -> DataFrame:
    schema_saida = StructType([
        StructField("Coluna", StringType(), False),
        StructField("contagem", DoubleType(), True),
        StructField("Count_unic", DoubleType(), True),
        StructField("nulls", DoubleType(), True),
        StructField("percentual_nulos", DoubleType(), True),
        StructField("vazios", DoubleType(), True),
        StructField("Tamanho_max", DoubleType(), True),
        StructField("Tamanho_min", DoubleType(), True),
        StructField("Constante", StringType(), True),
        StructField("Variavel_Eleita", StringType(), True)
    ])

    final_results = []
    
    for i in range(0, len(colunas), batch_size):
        lote = colunas[i:i + batch_size]
        print(f"Processando Categóricas: {i} até {i + len(lote)}...")
        
        exprs = []
        for c in lote:
            exprs.extend([
                F.count(c).alias(f"{c}_count"),
                F.approx_count_distinct(c).alias(f"{c}_dist"),
                F.sum(F.when(F.col(c).isNull(), 1).otherwise(0)).alias(f"{c}_nulls"),
                F.sum(F.when(F.col(c) == "", 1).otherwise(0)).alias(f"{c}_empty"),
                F.max(F.length(F.col(c))).alias(f"{c}_max_len"),
                F.min(F.length(F.col(c))).alias(f"{c}_min_len")
            ])
            
        res_lote = df.select(exprs).first().asDict()
        
        for c in lote:
            cnt = float(res_lote[f"{c}_count"] or 0.0)
            nls = float(res_lote[f"{c}_nulls"] or 0.0)
            total = cnt + nls
            perc_nulo = (nls / total) if total > 0 else 0.0
            unicos = float(res_lote[f"{c}_dist"] or 0.0)
            
            final_results.append({
                "Coluna": c,
                "contagem": cnt,
                "Count_unic": unicos,
                "nulls": nls,
                "percentual_nulos": perc_nulo,
                "vazios": float(res_lote[f"{c}_empty"] or 0.0),
                "Tamanho_max": float(res_lote[f"{c}_max_len"] or 0.0),
                "Tamanho_min": float(res_lote[f"{c}_min_len"] or 0.0),
                "Constante": "TRUE" if unicos == 1 else "FALSE",
                "Variavel_Eleita": "Eleita" if (perc_nulo < 0.05 and unicos > 1) else "Não Eleita"
            })

    return spark.createDataFrame(final_results, schema=schema_saida)

def perfil_colunas_data_otimizado(df: DataFrame, colunas: List[str], batch_size: int = 25) -> DataFrame:
    schema_saida = StructType([
        StructField("Coluna", StringType(), False),
        StructField("Min_Data", StringType(), True),
        StructField("Max_Data", StringType(), True),
        StructField("Total_Registros", DoubleType(), True),
        StructField("Nulls", DoubleType(), True),
        StructField("Perc_Nulo", DoubleType(), True),
        StructField("Diferenca_Dias", DoubleType(), True)
    ])

    final_results = []
    
    for i in range(0, len(colunas), batch_size):
        lote = colunas[i:i + batch_size]
        print(f"Processando Datas: {i} até {i + len(lote)}...")
        
        exprs = []
        for c in lote:
            exprs.extend([
                F.min(c).alias(f"{c}_min"),
                F.max(c).alias(f"{c}_max"),
                F.count("*").alias(f"{c}_total"),
                F.sum(F.when(F.col(c).isNull(), 1).otherwise(0)).alias(f"{c}_nulls")
            ])
            
        res_lote = df.select(exprs).first().asDict()
        
        for c in lote:
            min_d = res_lote[f"{c}_min"]
            max_d = res_lote[f"{c}_max"]
            total = float(res_lote[f"{c}_total"] or 0.0)
            nls = float(res_lote[f"{c}_nulls"] or 0.0)
            
            # Cálculo de diferença de dias se as datas existirem
            dif_dias = 0.0
            if min_d and max_d:
                dif_dias = float((max_d - min_d).days)

            final_results.append({
                "Coluna": c,
                "Min_Data": str(min_d) if min_d else None,
                "Max_Data": str(max_d) if max_d else None,
                "Total_Registros": total,
                "Nulls": nls,
                "Perc_Nulo": (nls / total) if total > 0 else 0.0,
                "Diferenca_Dias": dif_dias
            })

    return spark.createDataFrame(final_results, schema=schema_saida)
    

# COMMAND ----------

# MAGIC %md
# MAGIC # Dados

# COMMAND ----------

Data_Train_VF = spark.read.format("delta").load(
    "/Volumes/workspace/00_dados/v2_projeto/parquet_files/Tab_Joins/tab_join_12/"
)

Data_Train_VF = Data_Train_VF.withColumn("target", col("target").cast("double"))

print(f"Linhas: {Data_Train_VF.count()}, Colunas: {len(Data_Train_VF.columns)}\n")

grupos_agg = mapear_colunas_agg(Data_Train_VF.columns)

if 'target' not in grupos_agg['numericas']:
    grupos_agg['numericas'].append('target')

if 'target' in grupos_agg['outras']:
    grupos_agg['outras'].remove('target')

print(f"Variáveis Númericas: {len(grupos_agg['numericas'])}\n")
#print(f"{grupos_agg['numericas']}\n")

print(f"Variáveis Categóricas: {len(grupos_agg['categoricas'])}\n")
#print(f"{grupos_agg['categoricas']}\n")

print(f"Variáveis de Data: {len(grupos_agg['datas'])}\n")
#print(f"{grupos_agg['datas']}\n")

print(f"Variáveis Outras: {len(grupos_agg['outras'])}\n")
# print(f"{grupos_agg['outras']}\n")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Inferindo tipo

# COMMAND ----------

def inferir_tipos_colunas(df: DataFrame, colunas_ignoradas: List[str] = []) -> Dict[str, List[str]]:
    """
    Infere o tipo de cada coluna baseando-se no schema do Spark e 
    as separa em grupos (numericas, categoricas, datas).
    """
    grupos = {
        "numericas": [],
        "categoricas": [],
        "datas": [],
        "outras": []
    }
    
    # Mapeamento de tipos internos do Spark
    for campo in df.schema.fields:
        nome = campo.name
        tipo = campo.dataType
        
        # Pular colunas que você não quer analisar (como case_id ou target)
        if nome in colunas_ignoradas:
            continue
            
        if isinstance(tipo, (DoubleType, FloatType, LongType, IntegerType, DecimalType)):
            grupos["numericas"].append(nome)
        elif isinstance(tipo, (StringType, BooleanType)):
            grupos["categoricas"].append(nome)
        elif isinstance(tipo, (DateType, TimestampType)):
            grupos["datas"].append(nome)
        else:
            grupos["outras"].append(nome)
            
    return grupos


# 1. Defina o que deve ser ignorado no perfil (IDs e Target)
excluir = ['case_id', 'target', 'class_weight']

# 2. Infira os tipos reais
meus_grupos = inferir_tipos_colunas(Data_Train_VF, colunas_ignoradas=excluir)

# COMMAND ----------

# MAGIC %md
# MAGIC # Data Profile

# COMMAND ----------



grupos = {
    "numericas": [f.name for f in Data_Train_VF.schema.fields if isinstance(f.dataType, (NumericType, DoubleType, FloatType, IntegerType, LongType))],
    "categoricas": [f.name for f in Data_Train_VF.schema.fields if isinstance(f.dataType, StringType)]
}

# 2. Filtrar IDs e Target
colunas_num = [c for c in grupos["numericas"] if c not in ['case_id', 'target']]

df_perfil_num = perfil_colunas_numericas_otimizado(Data_Train_VF, colunas_num, batch_size=30)

# COMMAND ----------

display(df_perfil_num)

# COMMAND ----------

meus_grupos = inferir_tipos_colunas(Data_Train_VF, colunas_ignoradas=['case_id', 'target'])

df_perfil_cat = perfil_colunas_categoricas_otimizado(Data_Train_VF, meus_grupos['categoricas'], batch_size=30)


# COMMAND ----------

df_perfil_date = perfil_colunas_data_otimizado(Data_Train_VF, meus_grupos['datas'], batch_size=50)