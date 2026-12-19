from pyspark.sql import SparkSession, functions as F
from pyspark.ml import Pipeline
from pyspark.ml.classification import RandomForestClassifier
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.evaluation import BinaryClassificationEvaluator, MulticlassClassificationEvaluator


PROJECT = 'shopping-behavior-514902'
DATASET = 'shopping'

spark = (
    SparkSession.builder
    .appName('ShoppingBehaviorRandomForest')
    .getOrCreate()
)

first5_df = (
    spark.read
    .format('bigquery')
    .load(f'{PROJECT}.{DATASET}.session_features_first5_v2')
)

outcomes_df = (
    spark.read.format('bigquery')
    .load(
        f'{PROJECT}.{DATASET}.future_order_first5_7d_train'
    )
)

splits_df = (
    spark.read.format('bigquery')
    .load(f'{PROJECT}.{DATASET}.session_splits')
)

rf_df = (
    first5_df
    .join(
        outcomes_df.select('session_id', 'future_order'),
        on='session_id',
        how='inner'
    )
    .join(
        splits_df,
        on='session_id',
        how='inner'
    )
)

feature_cols = [
    'total_clicks',
    'total_carts',
    'total_orders',
    'unique_products',
    'unique_clicked_products',
    'unique_carted_products',
    'repeat_interactions',
    'click_ratio',
    'duration_min'
]

rf_df = rf_df.dropna(
    subset=feature_cols + ['future_order']
)

assembler = VectorAssembler(
    inputCols=feature_cols,
    outputCol='features'
)

rf = RandomForestClassifier(
    featuresCol='features',
    labelCol='future_order',
    predictionCol='prediction',
    numTrees=100,
    maxDepth=8,
    seed=123
)

pipeline = Pipeline(
    stages=[assembler, rf]
)

train_df = rf_df.filter(
    F.col('data_split') == 'train'
)

val_df = rf_df.filter(
    F.col('data_split') == 'validation'
)


train_sample = train_df
val_sample = val_df

model = pipeline.fit(train_sample)
val_results = model.transform(val_sample)


# test different throsholds
# --------------------------


from pyspark.ml.functions import vector_to_array

# probability of a future order
scored_df = val_results.withColumn(
    'purchase_probability',
    vector_to_array('probability')[1]
).cache()

# different probability thresholds
for threshold in [0.15, 0.20, 0.25, 0.30, 0.40, 0.50]:

    predictions = scored_df.withColumn(
        'predicted_order',
        (F.col('purchase_probability') >= threshold).cast('int')
    )

    counts = predictions.agg(
        F.sum(
            ((F.col('future_order') == 1) &
             (F.col('predicted_order') == 1)).cast('int')
        ).alias('tp'),

        F.sum(
            ((F.col('future_order') == 0) &
             (F.col('predicted_order') == 1)).cast('int')
        ).alias('fp'),

        F.sum(
            ((F.col('future_order') == 1) &
             (F.col('predicted_order') == 0)).cast('int')
        ).alias('fn')
    ).first()

    tp, fp, fn = counts['tp'], counts['fp'], counts['fn']

    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / (tp + fn) if tp + fn else 0

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0
    )

    print(
        f'Threshold={threshold:.2f} | '
        f'Precision={precision:.4f} | '
        f'Recall={recall:.4f} | '
        f'F1={f1:.4f}'
    )

scored_df.unpersist()




# Precision @ 20%
# Find approximately the 80th percentile
cutoff = scored_df.approxQuantile(
    'purchase_probability',
    [0.80],
    0.001
)[0]

# Select the highest-scoring ~20% of sessions
top_20 = scored_df.filter(
    F.col('purchase_probability') >= cutoff
)

# Actual future-order rates
overall_rate = scored_df.agg(
    F.avg('future_order')
).first()[0]

top_20_rate = top_20.agg(
    F.avg('future_order')
).first()[0]

# Calculate lift
lift = top_20_rate / overall_rate

print(f'Overall Purchase Rate: {overall_rate:.4f}')
print(f'Top 20% Purchase Rate: {top_20_rate:.4f}')
print(f'Lift@20%: {lift:.2f}x')
print(f'Sessions Selected: {top_20.count()}')
print(f'Total Sessions: {scored_df.count()}')


# --------------------------------------


binary_evaluator = BinaryClassificationEvaluator(
    labelCol='future_order',
    rawPredictionCol='rawPrediction'
)

pr_auc = binary_evaluator.evaluate(
    val_results,
    {binary_evaluator.metricName: 'areaUnderPR'}
)

roc_auc = binary_evaluator.evaluate(
    val_results,
    {binary_evaluator.metricName: 'areaUnderROC'}
)

classification_evaluator = MulticlassClassificationEvaluator(
    labelCol='future_order',
    predictionCol='prediction'
)

def evaluate_metric(name, label=None):
    params = {
        classification_evaluator.metricName: name
    }

    if label is not None:
        params[classification_evaluator.metricLabel] = float(label)

    return classification_evaluator.evaluate(
        val_results, params
    )

precision = evaluate_metric('precisionByLabel', 1)
recall = evaluate_metric('recallByLabel', 1)
f1 = evaluate_metric('fMeasureByLabel', 1)

print(f'PR-AUC:    {pr_auc:.4f}')
print(f'ROC-AUC:   {roc_auc:.4f}')
print(f'Precision: {precision:.4f}')
print(f'Recall:    {recall:.4f}')
print(f'F1:        {f1:.4f}')

# confusion matrix
(
    val_results
    .groupBy('future_order')
    .pivot('prediction', [0.0, 1.0])
    .count()
    .fillna(0)
    .orderBy('future_order')
    .show()
)


predictions_df = scored_df

predictions_df = predictions_df.withColumn(
    'predicted_order',
    (F.col('purchase_probability') >= 0.25).cast('int')
)

predictions_df = predictions_df.select(
    'session_id',
    'future_order',
    'purchase_probability',
    'predicted_order'
)

(
    predictions_df.write
    .format('bigquery')
    .option('writeMethod', 'direct')
    .mode('overwrite')
    .save(
        f'{PROJECT}.{DATASET}.purchase_predictions_validation'
    )
)

spark.stop()