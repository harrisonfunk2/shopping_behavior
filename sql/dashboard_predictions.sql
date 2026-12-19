
CREATE OR REPLACE VIEW
  `shopping-behavior-514902.shopping.dashboard_predictions`
AS

SELECT
    p.session_id,
    k.cluster_label,
    p.future_order,
    p.purchase_probability,
    p.predicted_order

FROM
    `shopping-behavior-514902.shopping.purchase_predictions_validation` AS p

LEFT JOIN
    `shopping-behavior-514902.shopping.session_cluster_labels` AS k

ON
    p.session_id = k.session_id;
