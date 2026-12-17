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

rf_df = rf_df.withColumn(
    'broad_label',
    F.when(
        F.col('cluster_label').isin(1, 2), 1
    ).otherwise(0)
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
    subset=feature_cols + ['cluster_label'] + ['broad_label']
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
    # labelCol='cluster_label',
    labelCol='broad_label',     # binary rf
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
    labelCol='broad_label',  
    predictionCol='prediction'
)

def evaluate_metric(metric_name, label=None):
    params = {evaluator.metricName: metric_name}

    if label is not None:
        params[evaluator.metricLabel] = float(label)

    return evaluator.evaluate(val_results, params)

'''
accuracy = evaluate_metric('accuracy')
weighted_f1 = evaluate_metric('f1')
weighted_precision = evaluate_metric('weightedPrecision')
weighted_recall = evaluate_metric('weightedRecall')

print(f'Accuracy:           {accuracy:.4f}')
print(f'Weighted Precision: {weighted_precision:.4f}')
print(f'Weighted Recall:    {weighted_recall:.4f}')
print(f'Weighted F1:        {weighted_f1:.4f}')
'''

# Individual group metrics
group_scores = []

for group in range(2):
    precision = evaluate_metric('precisionByLabel', group)
    recall = evaluate_metric('recallByLabel', group)
    f1 = evaluate_metric('fMeasureByLabel', group)

    group_scores.append(f1)

    print(
        f'Group {group}: '
        f'Precision={precision:.4f}, '
        f'Recall={recall:.4f}, '
        f'F1={f1:.4f}'
    )

macro_f1 = sum(group_scores) / len(group_scores)

print(f'Macro F1: {macro_f1:.4f}')


confusion_matrix = (
    val_results
    .groupBy('broad_label')
    .pivot('prediction', [0.0, 1.0])
    .count()
    .fillna(0)
    .orderBy('broad_label')
)

confusion_matrix.show(truncate=False)



spark.stop()