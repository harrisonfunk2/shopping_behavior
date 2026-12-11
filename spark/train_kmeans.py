from pyspark.sql import SparkSession, functions as F
from pyspark.ml import Pipeline
from pyspark.ml.feature import VectorAssembler, StandardScaler
from pyspark.ml.clustering import KMeans

PROJECT = 'shopping-behavior-514902'
DATASET = 'shopping'

spark = (
    SparkSession.builder
    .appName('ShoppingBehaviorKMeans')
    .getOrCreate()
)

features = (
    spark.read
    .format('bigquery')
    .load(f'{PROJECT}.{DATASET}.session_features_train_v2')
)

splits = (
    spark.read
    .format('bigquery')
    .load(f'{PROJECT}.{DATASET}.session_splits')
)

df = features.join(splits, on='session_id', how='inner')


count_cols = [
    "total_clicks",
    "total_carts",
    "total_orders",
    "unique_clicked_products",
    "unique_carted_products"
]

for col_name in count_cols:
    df = df.withColumn(
        f'log_{col_name}',
        F.log1p(F.col(col_name))
    )

feature_cols = [
    "log_total_clicks",
    "log_total_carts",
    "log_total_orders",
    "log_unique_clicked_products",
    "log_unique_carted_products",
    "click_ratio"
]

df = df.dropna(subset=feature_cols)


train_df = df.filter(F.col('data_split') == 'train')
val_df = df.filter(F.col('data_split') == 'validation')

# inital sample
train_sample = train_df.sample(False, 0.01, seed=123)
val_sample = val_df.sample(False, 0.01, seed=123)

assembler = VectorAssembler(
    inputCols=feature_cols,
    outputCol='raw_features'
)

scaler = StandardScaler(
    inputCol='raw_features',
    outputCol='scaled_features',
    withMean=True,
    withStd=True
)

kmeans = KMeans(
    k=4,
    seed=123,
    featuresCol='scaled_features',
    predictionCol='cluster_label'
)

pipeline = Pipeline(
    stages=[assembler, scaler, kmeans]
)

model = pipeline.fit(train_sample)

train_results = model.transform(train_sample)
val_results = model.transform(val_sample)

print('Training clusters:')
train_results.groupBy('cluster_label').count().show()

print('Validation clusters:')
val_results.groupBy('cluster_label').count().show()

# cluster characteristics:
val_results.groupBy('cluster_label').agg(
    F.count('*').alias('sessions'),
    F.avg('total_clicks').alias('avg_clicks'),
    F.avg('total_carts').alias('avg_carts'),
    F.avg('unique_clicked_products').alias('avg_unique_clicked'),
    F.avg('has_order').alias('order_session_rate')
).orderBy('cluster_label').show()

spark.stop()