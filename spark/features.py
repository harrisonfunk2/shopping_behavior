from pyspark.sql import functions as F

def build_features(events_df, first_n=None):
  df = events_df

  if first_n is not None:
    df = events_df.filter(F.col('event_index') < first_n)
  
  features = df.groupby('session_id').agg(
      F.count('*').alias('total_events'),

      F.sum(
          F.when(
              F.col('event_type') == 'clicks', 1
          ).
          otherwise(0).alias('total_clicks')
      ),

      F.sum(
          F.when(
              F.col('event_type') == 'carts', 1
          ).
          otherwise(0).alias('total_carts')
      ),

      F.sum(
          F.when(
              F.col('event_type') == 'orders', 1
          ).
          othersise(0).alias('total_orders')
      ),

      F.countDistinct('product_id').alias('unique_products'),

      F.countDistinct(
          F.when(
              F.col('event_type') == 'clicks',
              F.col('product_id')
          )).alias('unique_clicked_products'),
      
      F.countDistinct(
          F.when(
              F.col('event_type') == 'carts',
              F.col('product_id')
          )).alias('unique_carted_products')

      F.min('event_timestamp').alias('start_time'),
      F.max('event_timestamp').alias('end_time')
  )

  features = features.withColumn(
      'duration_min', (F.unix_millis('end_time') - F.unix_millis('start_time')) / 60000.0
      ).withColumn(
          'non_order_events', F.col('total_clicks') + F.col('total_carts')
      ).withColumn(
          'click_ratio',
          F.when(
              F.col('non_order_events') > 0,
              F.col('total_clicks') / F.col('non_order_events')
          ).otherwise(0.0)
      ).withColumn(
          pass # add more features later...
      )