from google.cloud.dataproc_spark_connect import DataprocSparkSession
from google.cloud.dataproc_v1 import Session
from pyspark.sql import functions as F

session = Session()

spark = (
    DataprocSparkSession.builder
    .appName("ShoppingBehavior")
    .dataprocSessionConfig(session)
    .getOrCreate()
)

events_flat_df = (
    spark.read
    .format("bigquery")
    .option(
        "table",
        "shopping-behavior-514902.shopping.events_flat_train"
    )
    .load()
)

full_features = (events_flat_df.
                 groupby('session_id').
                 agg(
                     F.count('*').alias('total_events'),

                     F.sum(
                         F.when(
                             F.col('event_type') == 'clicks', 1).
                         otherwise(0)).alias('total_clicks'),

                     F.sum(
                         F.when(
                             F.col('event_type') == 'carts', 1).
                         otherwise(0)).alias('total_carts'),
                     F.sum(
                         F.when(
                             F.col('event_type') == 'orders', 1).
                         otherwise(0)).alias('total_orders'),
                     F.countDistinct('product_id').alias('unique_products'),

                     F.min('event_timestamp').alias('start_time'),
                     F.max('event_timestamp').alias('end_time')
                 ))
full_features = full_features.withColumn(
    'duration_minutes',
    (F.unix_millis('end_time') - F.unix_millis('start_time')) / 60000.0
)

# Save to bigquery
 full_features.write.format('bigquery').option(
     'table', 'shopping-behavior-514902.shopping.session_features_train'
     ).mode("errorifexists").save()

spark.stop()