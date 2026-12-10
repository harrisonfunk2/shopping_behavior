from google.cloud.dataproc_spark_connect import DataprocSparkSession
from google.cloud.dataproc_v1 import Session
from pyspark.sql import functions as F

PROJECT = 'shopping-behavior-514902'
DATASET = 'shopping'

spark = (
    DataprocSparkSession.builder
    .appName('ShoppingBehaviorSplit')
    .dataprocSessionConfig(Session())
    .getOrCreate()
)


features = (
    spark.read
    .format('bigquery')
    .option(
        'table',
        f'{PROJECT}.{DATASET}.session_features_train_v2'
    )
    .load()
)

train_split = (
    spark.read
    .format('bigquery')
    .option(
        'table',
        f'{PROJECT}.{DATASET}.session_splits'   
    )
    .load()
)

train_features = features.join(
    train_split,
    on='session_id',
    how='inner'
).filter(F.col('data_split') == 'train')



