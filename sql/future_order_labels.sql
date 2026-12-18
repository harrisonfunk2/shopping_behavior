CREATE OR REPLACE TABLE
  `shopping-behavior-514902.shopping.future_order_first5_7d_train`
AS

WITH data_bounds AS (
  -- end of recorded dataset
  SELECT
    MAX(event_timestamp) AS data_end
  FROM `shopping-behavior-514902.shopping.events_flat_train`
),

fifth_events AS (
  -- when each session completed its fifth event
  SELECT
    session_id,
    MAX(event_timestamp) AS prediction_time
  FROM `shopping-behavior-514902.shopping.events_flat_train`
  WHERE event_index = 4
  GROUP BY session_id
),

eligible_sessions AS (
  -- Require a complete 7 day future observation window
  SELECT
    f.session_id,
    f.prediction_time
  FROM fifth_events AS f
  CROSS JOIN data_bounds AS b
  WHERE TIMESTAMP_ADD(
    f.prediction_time, INTERVAL 7 DAY
  ) <= b.data_end
),

future_orders AS (
  -- sessions containing an order after event 5 within 7 days
  SELECT DISTINCT
    e.session_id
  FROM `shopping-behavior-514902.shopping.events_flat_train` AS e
  INNER JOIN eligible_sessions AS s
    ON e.session_id = s.session_id
  WHERE
    e.event_index >= 5
    AND e.event_type = 'orders'
    AND e.event_timestamp >= s.prediction_time
    AND e.event_timestamp < TIMESTAMP_ADD(
      s.prediction_time, INTERVAL 7 DAY
    )
)

SELECT
  s.session_id,
  s.prediction_time,

  CASE
    WHEN o.session_id IS NOT NULL THEN 1
    ELSE 0
  END AS future_order

FROM eligible_sessions AS s
LEFT JOIN future_orders AS o
  ON s.session_id = o.session_id;