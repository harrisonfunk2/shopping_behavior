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


train_sample = train_df.sample(False, 0.05, seed=123)
val_sample = val_df.sample(False, 0.05, seed=123)

model = pipeline.fit(train_sample)
val_results = model.transform(val_sample)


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


spark.stop()