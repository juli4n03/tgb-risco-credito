import gc
import json
from logging import Logger
from pathlib import Path, PosixPath
from pprint import pprint
from typing import Iterable
from datetime import date, datetime
from pyspark.sql import SparkSession, DataFrame, Window
from pyspark.sql import functions as F
from pyspark.sql import types as T
from pydantic import BaseModel, ValidationError, ConfigDict


raw_dir = Path(
    "/home/rfileto/Portfolio/DataProcessingSH/dados/home-credit/parquet/train"
)
bronze_dir = Path("/home/rfileto/Portfolio/DataProcessingSH/data/bronze")


def combina_arquivos_por_prefixo(spark_session: SparkSession, file_list: list[Path]):
    prefix_groups = {}

    for filename in sorted(file_list):
        preffix_components = len(filename.__str__().rsplit("_", 1)[0].split("_"))
        if preffix_components < 3:
            parts = [filename.__str__().split(".")[0]]
        else:
            parts = filename.__str__().rsplit("_", 1)

        if len(parts) > 1:
            prefix = parts[0]
        else:
            prefix = filename.__str__()

        if prefix not in prefix_groups:
            prefix_groups[prefix] = []
        prefix_groups[prefix].append(filename)

    for prefix, files_to_combine in prefix_groups.items():
        if len(files_to_combine) > 1:
            output_dir = bronze_dir.joinpath(prefix.split("/")[-1])
            print(f"Gerando tabela delta: {output_dir}")
            for input_filename in files_to_combine:
                try:
                    # print(f"{input_filename.__str__()}")
                    df = spark_session.read.parquet(f"{input_filename.__str__()}")
                    df = df.coalesce(25)
                    df.write.format("delta").mode("append").save(f"{output_dir}")
                    del df
                except FileNotFoundError as e:
                    print(f"Erro: {e}")

        else:
            output_dir = bronze_dir.joinpath(
                files_to_combine[0].__str__().split(".")[0].split("/")[-1]
            )

            print(f"Gerando tabela delta {output_dir}")
            df = spark_session.read.parquet(f"{files_to_combine[0]}").coalesce(10)
            df.write.format("delta").mode("overwrite").save(output_dir.__str__())


class LevelMetrics(BaseModel):
    model_config = ConfigDict()
    LevelFound: str | None
    LevelCollection: dict[int | str, int] | None

    model_config = ConfigDict(
        json_encoders={
            Path: lambda v: str(v),
            PosixPath: lambda v: str(v),
        }
    )

    


def evaluate_tables_level(
    spark_session: SparkSession,
    file_path: Path,
    logger: Logger,
    level_definitions: list[str] = ["num_group1", "num_group2"],
    threshold: int = 10,
    rule: str | None = None
) -> LevelMetrics:
    
    level_metrics = LevelMetrics(
                LevelFound=None,
                LevelCollection=None,
            )
    df = spark_session.read.format("delta").load(file_path.__str__())
    total_count = df.count()

    levels_found = [col for col in level_definitions if col in df.columns]
    print(f"{file_path} contains {len(levels_found)}: {', '.join(levels_found)}")
    
    if not levels_found:
        return level_metrics

    compound_level_name = "_".join(levels_found) if len(levels_found) > 1 else None
    levels_to_process = [compound_level_name] if compound_level_name else levels_found

    for level in levels_to_process:
        if compound_level_name:
            group_cols = levels_found
            effective_threshold = 2 * threshold
        else:
            group_cols = [level]
            effective_threshold = threshold

        df_agg = (
            df.select(*group_cols)
            .groupBy(*group_cols)
            .count()
            .withColumn("pct_level", F.round(100 * F.col("count") / total_count, 4))
            .orderBy(F.desc("pct_level"))
            .limit(effective_threshold)
            .cache()
        )
        F.broadcast(df_agg)
        row_collection = df_agg.collect()

        level_collection = {}
        for row in row_collection:
            key = "_".join([str(row[col]) for col in group_cols])
            level_collection[key] = row["count"]

        try:
            level_metrics = LevelMetrics(
                LevelFound=level,
                LevelCollection=level_collection,
            )
        except ValidationError as e:
            logger.error("Saída inválida")
            raise e
        finally:
            logger.info("Coleta de informações sobre os níveis da base finalizada")

    return level_metrics



def summarize_table(df: DataFrame, exclude_cols: list[str]) -> DataFrame:
    total_count = df.count()
    dtype_map = dict(df.dtypes)
    
    cols = [c for c in df.columns if c not in exclude_cols]

    numeric_types = {"int", "bigint", "double", "float", "decimal", "long", "short"}
    date_types = {"date", "timestamp"}

    agg_exprs = []

    for col in cols:
        dtype = dtype_map[col].lower()
        null_expr = (F.sum(F.col(col).isNull().cast("int")) / F.lit(total_count)).alias(f"{col}_null_pct")
        agg_exprs.append(null_expr)

        if dtype in numeric_types:
            agg_exprs += [
                F.min(col).alias(f"{col}_min"),
                F.max(col).alias(f"{col}_max"),
                F.approx_percentile(col, 0.25).alias(f"{col}_p25"),
                F.approx_percentile(col, 0.75).alias(f"{col}_p75"),
                F.approx_percentile(col, 0.5).alias(f"{col}_p50"),
                F.approx_percentile(col, 0.025).alias(f"{col}_p025"),
                F.approx_percentile(col, 0.975).alias(f"{col}_p975"),
                F.mean(col).alias(f"{col}_mean"),
                F.sum(col).alias(f"{col}_sum"),
                F.stddev(col).alias(f"{col}_stddev"),
                (F.stddev(col)/F.mean(col)).alias(f"{col}_coefvar"),
                F.count(col).alias(f"{col}_count"),
                F.countDistinct(col).alias(f"{col}_count_distinct"),
                (F.max(col).alias(f"{col}_max") - F.min(col).alias(f"{col}_min")).alias(f"{col}_range"),
                F.first(col).alias(f"{col}_first"),
                F.last(col).alias(f"{col}_last")
            ]
        elif dtype in date_types:
            agg_exprs += [
                F.min(col).alias(f"{col}_min"),
                F.max(col).alias(f"{col}_max"),
                F.count(col).alias(f"{col}_count"),
                F.countDistinct(col).alias(f"{col}_count_distinct"),
                F.first(col).alias(f"{col}_first"),
                F.last(col).alias(f"{col}_last"),
                F.date_diff(F.lit(date.today()), F.col(col)).alias(f"{col}_difffromtoday")
            ]
        else:  
            agg_exprs += [
                F.min(col).alias(f"{col}_min"),
                F.max(col).alias(f"{col}_max"),
                F.count(col).alias(f"{col}_count"),
                F.countDistinct(col).alias(f"{col}_count_distinct"),
                F.first(col).alias(f"{col}_first"),
                F.last(col).alias(f"{col}_last")
            ]

    return df.groupBy(exclude_cols).agg(*agg_exprs)

def convert_table_level(spark_session: SparkSession, file_path: Iterable[Path], key_columns: list[str], logger: Logger, output_path: Path):
    for file in file_path:
        logger.info(f"Processing file: {file}")
        level_metrics = evaluate_tables_level(spark_session, file, logger)
        dataframe = spark_session.read.format("delta").load(str(file))
        if level_metrics.LevelFound:
            dataframe = summarize_table(dataframe, exclude_cols=key_columns)
        out_path = str(output_path.joinpath(file.stem + "_summary"))       
        dataframe.write.format("delta").mode("overwrite").save(out_path)
    
        

def timeliness_check(spark_session: SparkSession, file_list: list[Path]):
    pass


def validity_check(spark_session: SparkSession, file_list: list[Path]):
    pass


def uniqueness_check_file(spark_session: SparkSession, file_path: Path):
    df = spark.read.format("delta").load(file_path.__str__())
    pass


def uniqueness_check(spark_session: SparkSession, file_list: list[Path]):
    pass


def completeness_check(spark_session: SparkSession, file_list: list[Path]):
    pass


def conformity_check(spark_session: SparkSession, file_list: list[Path]):
    pass


def consistency_check(spark_session: SparkSession, file_list: list[Path]):
    pass


def data_quality_checks(spark_session: SparkSession, file_list: list[Path]):
    pass


spark = (
    SparkSession.builder.appName("LocalLakehouseDelta")
    .master("local[*]")
    .config("spark.driver.memory", "8g")
    .config("spark.executor.memory", "3g")
    .config("spark.sql.extensions", "io.delta.sql.DeltaSparkSessionExtension")
    .config(
        "spark.sql.catalog.spark_catalog",
        "org.apache.spark.sql.delta.catalog.DeltaCatalog",
    )
    .getOrCreate()
)
sc = spark.sparkContext
sc.setLogLevel("WARN")
logger = Logger("Rotinas engenharia")
silver_path = Path("/home/rfileto/Portfolio/DataProcessingSH/data/silver")
sc.setJobDescription("Converte dataframe histórico para dataframe nivel 0")
df = convert_table_level(spark, bronze_dir.iterdir(), ['case_id'], logger, silver_path)

