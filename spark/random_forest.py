from pyspark.sql import SparkSession, functions as F

PROJECT = 'shopping-behavior-514902'
DATASET = 'shopping'

spark = (
    SparkSession.builder
    .appName('ShoppingBehaviorRandomForest')
    .getOrCreate()
)

first3_df = (
    spark.read
    .format('bigquery')
    .load(f'{PROJECT}.{DATASET}.session_features_first3_v2')
)

first3_df = first3_df.filter(
    F.col('total_events') == 3
)

labels_df = (
    spark.read
    .format('bigquery')
    .load(f'{PROJECT}.{DATASET}.session_cluster_labels')
)

rf_df = first3_df.join(labels_df, on='session_id', how='inner')

train_df = rf_df.filter(F.col('data_split') == 'train')
val_df = rf_df.filter(F.col('data_split') == 'validation')
