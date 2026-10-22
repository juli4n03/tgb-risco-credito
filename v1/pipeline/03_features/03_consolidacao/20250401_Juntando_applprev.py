#################################################
#                                               #
#           Pacotes e Iniciando Spark           #
#                                               #
#################################################

from pyspark.sql import SparkSession
from pyspark.sql.functions import lit
import os
from pyspark.storagelevel import StorageLevel
from tgb.config import FEATURES_COMPLETAS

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

applrev_num = spark.read.parquet(f"{FEATURES_COMPLETAS}/applrev/applrev_numericas")


#################################################
#                                               #
#              Features Categoricas             #
#                                               #
#################################################

applrev_cat = spark.read.parquet(f"{FEATURES_COMPLETAS}/applrev/applrev_categoricas")


applrev_categoricas = applrev_num.join(
                          applrev_cat, on=["case_id", "Data_referencia"], how="left")

applrev_categoricas.write.mode("overwrite").parquet(f"{FEATURES_COMPLETAS}/applrev/applrev_completa/")