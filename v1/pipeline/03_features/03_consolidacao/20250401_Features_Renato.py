#################################################
#                                               #
#           Pacotes e Iniciando Spark           #
#                                               #
#################################################

from pyspark.sql import SparkSession
from pyspark.sql.functions import lit
import os
from pyspark.storagelevel import StorageLevel
from tgb.config import FEATURES_FOTO, TEMP_DIR

spark = SparkSession.builder \
    .appName("FeatureEngineering_Batched") \
    .config("spark.sql.shuffle.partitions", 100) \
    .config("spark.default.parallelism", 100) \
    .config("spark.memory.fraction", 0.8) \
    .config("spark.executor.memory", "8g") \
    .config("spark.driver.memory", "4g") \
    .config("spark.sql.adaptive.enabled", "true") \
    .config("spark.sql.adaptive.coalescePartitions.enabled", "true") \
    .config("spark.dynamicAllocation.enabled", "true") \
    .getOrCreate()

spark.conf.set("spark.sql.autoBroadcastJoinThreshold", -1)

#################################################
#                                               #
#              Features Numéricas               #
#                                               #
#################################################

lista_foto = [
    '2019-06-30',
    '2019-07-31',
    '2019-08-31',
    '2019-09-30',
    '2019-10-31',
    '2019-11-30',
    '2019-12-31',
    '2020-01-31',
    '2020-02-29',
]

for foto in lista_foto:
    #
    # Features 3M
    #
    
    status_219L1M = spark.read.parquet(f"{TEMP_DIR}/features_categoricas_temp/{foto}/status_219L3.0M")
    rejectreason_755M1M = spark.read.parquet(f"{TEMP_DIR}/features_categoricas_temp/{foto}/rejectreason_755M3.0M")
    profession_152M1M = spark.read.parquet(f"{TEMP_DIR}/features_categoricas_temp/{foto}/profession_152M3.0M")
    postype_4733339M1M = spark.read.parquet(f"{TEMP_DIR}/features_categoricas_temp/{foto}/postype_4733339M3.0M")
    isbidproduct_390L1M = spark.read.parquet(f"{TEMP_DIR}/features_categoricas_temp/{foto}/isbidproduct_390L3.0M")
    inittransactioncode_279L1M = spark.read.parquet(f"{TEMP_DIR}/features_categoricas_temp/{foto}/inittransactioncode_279L3.0M")
    education_1138M1M = spark.read.parquet(f"{TEMP_DIR}/features_categoricas_temp/{foto}/education_1138M3.0M")
    district_544M1M = spark.read.parquet(f"{TEMP_DIR}/features_categoricas_temp/{foto}/district_544M3.0M")
    cancelreason_3545846M1M = spark.read.parquet(f"{TEMP_DIR}/features_categoricas_temp/{foto}/cancelreason_3545846M3.0M")
    credtype_587L1M = spark.read.parquet(f"{TEMP_DIR}/features_categoricas_temp/{foto}/credtype_587L3.0M")
      
    features_categoricas_1M = status_219L1M.join(
                              rejectreason_755M1M, on=["case_id", "Data_referencia"], how="left").join(
                              profession_152M1M, on=["case_id", "Data_referencia"], how="left").join(
                              postype_4733339M1M, on=["case_id", "Data_referencia"], how="left").join(
                              isbidproduct_390L1M, on=["case_id", "Data_referencia"], how="left").join(
                              inittransactioncode_279L1M, on=["case_id", "Data_referencia"], how="left").join(
                              education_1138M1M, on=["case_id", "Data_referencia"], how="left").join(
                              district_544M1M, on=["case_id", "Data_referencia"], how="left").join(
                              cancelreason_3545846M1M, on=["case_id", "Data_referencia"], how="left").join(
                              credtype_587L1M, on=["case_id", "Data_referencia"], how="left")

    features_categoricas_1M.persist(StorageLevel.DISK_ONLY) #Não guardar o resultado na memória

    features_categoricas_1M.write.mode("overwrite").parquet(f"{FEATURES_FOTO}/applrev/Features_Cat_1M/applrev_{foto}/")