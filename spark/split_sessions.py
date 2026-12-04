from google.cloud.dataproc_spark_connect import DataprocSparkSession
from google.cloud.dataproc_v1 import Session
from pyspark.sql import functions as F

PROJECT = "shopping-behavior-514902"
DATASET = "shopping"

spark = (
    DataprocSparkSession.builder
    .appName("ShoppingBehaviorSplit")
    .dataprocSessionConfig(Session())
    .getOrCreate()
)

full_df = (
    spark.read
    .format("bigquery")
    .option(
        "table",
        f"{PROJECT}.{DATASET}.session_features_train_v2"
    )
    .load()
)

session_ids = full_df.select("session_id").distinct()

train_ids, val_ids = session_ids.randomSplit(
    [0.8, 0.2],
    seed=123
)

# Add labels identifying each split
train_ids = train_ids.withColumn(
    "data_split", F.lit("train")
)

val_ids = val_ids.withColumn(
    "data_split", F.lit("validation")
)

splits_df = train_ids.unionByName(val_ids)

(
    splits_df.write
    .format("bigquery")
    .option(
        "table",
        f"{PROJECT}.{DATASET}.session_splits"
    )
    .mode("overwrite")
    .save()
)

spark.stop()