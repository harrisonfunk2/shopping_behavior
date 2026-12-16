from pyspark.sql import SparkSession, functions as F
from pyspark.ml import Pipeline
from pyspark.ml.classification import RandomForestClassifier
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.evaluation import MulticlassClassificationEvaluator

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
    .load(f'{PROJECT}.{DATASET}.session_features_first10_v2')
)

first3_df = first3_df.filter(
    F.col('total_events') == 10
)

labels_df = (
    spark.read
    .format('bigquery')
    .load(f'{PROJECT}.{DATASET}.session_cluster_labels')
)

rf_df = first3_df.join(labels_df, on='session_id', how='inner')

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
    subset=feature_cols + ['cluster_label']
)

train_df = rf_df.filter(F.col('data_split') == 'train')
val_df = rf_df.filter(F.col('data_split') == 'validation')

train_df = train_df.sample(False, 0.05, seed=123)
val_df = val_df.sample(False, 0.05, seed=123)


assembler = VectorAssembler(
    inputCols=feature_cols,
    outputCol='features'
)

rf = RandomForestClassifier(
    featuresCol='features',
    labelCol='cluster_label',
    predictionCol='prediction',
    probabilityCol='probability',
    rawPredictionCol='rawPrediction',
    numTrees=50,
    maxDepth=8,
    seed=123
)

pipeline = Pipeline(
    stages=[assembler, rf]
)

model = pipeline.fit(train_df)

# train_results = model.transform(train_df)
val_results = model.transform(val_df)


evaluator = MulticlassClassificationEvaluator(
    labelCol='cluster_label',
    predictionCol='prediction'
)

def evaluate_metric(metric_name, label=None):
    params = {evaluator.metricName: metric_name}

    if label is not None:
        params[evaluator.metricLabel] = float(label)

    return evaluator.evaluate(val_results, params)


accuracy = evaluate_metric('accuracy')
weighted_f1 = evaluate_metric('f1')
weighted_precision = evaluate_metric('weightedPrecision')
weighted_recall = evaluate_metric('weightedRecall')

print(f'Accuracy:           {accuracy:.4f}')
print(f'Weighted Precision: {weighted_precision:.4f}')
print(f'Weighted Recall:    {weighted_recall:.4f}')
print(f'Weighted F1:        {weighted_f1:.4f}')

# Individual cluster F1 scores
cluster_scores = []

for cluster in range(4):
    f1 = evaluate_metric(
        'fMeasureByLabel',
        label=cluster
    )

    cluster_scores.append(f1)

    print(f'Cluster {cluster} F1: {f1:.4f}')

# macro F1
macro_f1 = sum(cluster_scores) / len(cluster_scores)

print(f'Macro F1: {macro_f1:.4f}')



print('\nConfusion Matrix:')

confusion_matrix = (
    val_results
    .groupBy('cluster_label')
    .pivot('prediction', [0.0, 1.0, 2.0, 3.0])
    .count()
    .fillna(0)
    .orderBy('cluster_label')
)

confusion_matrix.show(truncate=False)



spark.stop()