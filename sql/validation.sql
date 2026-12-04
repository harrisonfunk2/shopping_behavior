SELECT
  'first3' AS dataset,
  COUNT(*) AS row_counts,
  COUNT(DISTINCT session_id) AS unique_sessions,
  COUNTIF(total_events != 3) AS invalid_rows
FROM `shopping-behavior-514902.shopping.session_features_first3_v2`

UNION ALL

SELECT
  'first5',
  COUNT(*),
  COUNT(DISTINCT session_id),
  COUNTIF(total_events != 5)
FROM `shopping-behavior-514902.shopping.session_features_first5_v2`

UNION ALL

SELECT
  'first10',
  COUNT(*),
  COUNT(DISTINCT session_id),
  COUNTIF(total_events != 10)
FROM `shopping-behavior-514902.shopping.session_features_first10_v2`;
