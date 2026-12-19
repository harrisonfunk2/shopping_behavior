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

first10_df = (
    spark.read
    .format('bigquery')
    .load(f'{PROJECT}.{DATASET}.session_features_first10_v2')
)

first3_df = first10_df.filter(
    F.col('total_events') == 10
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

train_results = model.transform(train_df)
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




# Hirearchical random forest

# Browsing group: original clusters 0 -> 0 and 3 -> 1
browse_train = (
    train_df
    .filter(F.col('cluster_label').isin(0, 3))
    .withColumn(
        'branch_label',
        F.when(F.col('cluster_label') == 3, 1.0)
         .otherwise(0.0)
    )
)

# Purchasing group: original clusters 1 -> 0 and 2->1
purchase_train = (
    train_df
    .filter(F.col('cluster_label').isin(1, 2))
    .withColumn(
        'branch_label',
        F.when(F.col('cluster_label') == 2, 1.0)
         .otherwise(0.0)
    )
)


# Function to create specialized classifiers
def create_branch_pipeline():
    branch_rf = RandomForestClassifier(
        featuresCol='features',
        labelCol='branch_label',
        predictionCol='branch_prediction',
        probabilityCol='branch_probability',
        rawPredictionCol='branch_raw',
        numTrees=50,
        maxDepth=8,
        seed=123
    )

    return Pipeline(stages=[assembler, branch_rf])


browse_model = create_branch_pipeline().fit(browse_train)
purchase_model = create_branch_pipeline().fit(purchase_train)


# predicted browsing oriented
browse_val = val_results.filter(F.col('prediction') == 0)

# predicted as purchase oriented
purchase_val = val_results.filter(F.col('prediction') == 1)

browse_results = browse_model.stages[-1].transform(browse_val)
purchase_results = purchase_model.stages[-1].transform(purchase_val)


# convert back to original kmeans clusters
# Browsing branch: 0 -> 0, 1 -> 3
browse_results = browse_results.withColumn(
    'final_prediction',
    F.when(
        F.col('branch_prediction') == 0,
        F.lit(0.0)
    ).otherwise(F.lit(3.0))
)

# Purchasing branch: 0 -> 1, 1 -> 2
purchase_results = purchase_results.withColumn(
    'final_prediction',
    F.when(
        F.col('branch_prediction') == 0,
        F.lit(1.0)
    ).otherwise(F.lit(2.0))
)

# Combine predictions from both branches
final_results = (
    browse_results
    .select('session_id', 'cluster_label', 'final_prediction')
    .unionByName(
        purchase_results.select(
            'session_id',
            'cluster_label',
            'final_prediction'
        )
    )
)


final_evaluator = MulticlassClassificationEvaluator(
    labelCol='cluster_label',
    predictionCol='final_prediction'
)

accuracy = final_evaluator.evaluate(
    final_results,
    {final_evaluator.metricName: 'accuracy'}
)

f1_scores = []

for cluster in range(4):
    f1 = final_evaluator.evaluate(
        final_results,
        {
            final_evaluator.metricName: 'fMeasureByLabel',
            final_evaluator.metricLabel: float(cluster)
        }
    )

    f1_scores.append(f1)
    print(f'Cluster {cluster} F1: {f1:.4f}')

macro_f1 = sum(f1_scores) / len(f1_scores)

print('\nFinal Hierarchical Model:')
print(f'Accuracy: {accuracy:.4f}')
print(f'Macro F1: {macro_f1:.4f}')


confusion = (
    final_results
    .groupBy('cluster_label')
    .pivot('final_prediction', [0.0, 1.0, 2.0, 3.0])
    .count()
    .fillna(0)
    .orderBy('cluster_label')
)

print('\nFinal Confusion Matrix:')
confusion.show(truncate=False)

spark.stop()


'''
Confusion Matrix Results from GCP first 10 events:

+-------------+---+----+----+-----+
|cluster_label|0.0|1.0 |2.0 |3.0  |
+-------------+---+----+----+-----+
|0            |202|11  |13  |951  |
|1            |12 |5315|2058|4185 |
|2            |17 |3388|3568|883  |
|3            |99 |2317|680 |22911|
+-------------+---+----+----+-----+

Final Hierarchical Model:
Accuracy: 0.6865
Macro F1: 0.5190
'''