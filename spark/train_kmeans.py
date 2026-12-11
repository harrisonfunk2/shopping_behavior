from google.cloud.dataproc_spark_connect import DataprocSparkSession
from google.cloud.dataproc_v1 import Session
from pyspark.sql import functions as F
from pyspark.ml.feature import VectorAssembler, StandardScaler
from pyspark.ml.clustering import KMeans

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

feature_col = [
    'total_events',
    'total_clicks',
    'total_carts',
    'total_orders',
    'unique_products',
    'duration_minutes',
    'repeat_interactions'
]

assember = VectorAssembler(
    inputCols=feature_col,
    outputCol='features'
)

scalar = StandardScaler(
    inputCol='features',
    outputCol='scaled_features',
    withMean=True,
    withStd=True
)

kmeans = KMeans(
    k=4,
    featuresCol='scaled_features',
    predictionCol='cluster_label',
    seed=123
)

pipeline = Pipeline(stages=[assember, scalar, kmeans])

model = pipeline.fit(train_features)

train_results = model.transform(train_features)