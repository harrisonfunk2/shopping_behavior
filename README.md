#  Shopping Behavior & Purchase Prediction

mMachine learning project analyzing 216.7 million online shopping events across 12.9 million shopping sessions from the OTTO dataset on kaggle.

The project uses K-Means clustering to identify shopping behavior patterns with Random Forest classification to predict future purchases based on a session's first five interactions.

## Technologies Used

- Python & PySpark: Feature engineering, distributed data processing, and machine learning with Spark MLlib.
- SQL & Google BigQuery: Data transformation, validation, purchase labeling, and analytical queries.
- Google Cloud Platform: Cloud Storage for raw data and Dataproc for running Spark workloads.
- Tableau Public: Dashboard visualizing shopping segments, purchasing behavior, and model performance.

## Project Workflow

1. Data Processing: Flattened raw shopping events using BigQuery SQL and generated features using PySpark.
2. Behavioral Segmentation: Used K-Means clustering (K=4) to identify distinct shopping groups based on clicks, carts, orders, and product interactions.
3. Purchase Prediction: Trained a binary Random Forest classifier to predict whether a session would contain an order within seven days after its first five interactions.
4. Evaluation & Visualization: Evaluated classification performance and purchase probability rankings, then created a Tableau dashboard to explore the findings.

## Repository Files

| File | Description |
|---|---|
| `sql/train_flatten.sql` | Converts shopping events into a flattened BigQuery table. |
| `sql/future_order_labels.sql` | Creates future purchase labels for supervised learning. |
| `sql/dashboard_predictions.sql` | Joins purchase predictions with K-Means segments. |
| `sql/validation.sql` | Validates engineered feature tables. |
| `sql/tableau/` | SQL queries for Tableau analysis. |
| `spark/features.ipynb` | Engineers full session and first N interaction features. |
| `spark/full_features.py` | Initial feature engineering script. |
| `spark/split_sessions.py` | Creates training and validation partitions. |
| `spark/train_kmeans.py` | Trains and evaluates the K-Means segmentation model. |
| `spark/random_forest_v2.py` | Trains and evaluates the final binary purchase prediction model. |
| `spark/random_forest.py` | Earlier hierarchical classification experiments. |
| `notebooks/` | Initial exploratory data analysis. |

## Key Findings

- Identified four shopping behavior segments: Low Activity, Heavy Browsing, Purchase Oriented, and High Engagement Purchasers.
- Random Forest achieved 0.7228 ROC-AUC and 0.3688 PR-AUC on validation data.
- The top ranked 20% of sessions had an approximately 39.2% future-purchase rate, compared with a 16.2% overall, representing 2.42× purchase rate lift.
- Developed an interactive Tableau dashboard to compare segment characteristics, purchasing activity, and prediction performance.

## Tableau Dashboard

**Interactive Dashboard:** [https://public.tableau.com/app/profile/harrison.funk/viz/shopping-behavior-tableau/ShoppingBehaviorDashboard?publish=yes]