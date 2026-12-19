SELECT
    cluster_label,
    COUNT(*) AS total_sessions,
    ROUND(AVG(future_order) * 100, 2) AS purchase_rate,
    ROUND(AVG(purchase_probability) * 100, 2)
        AS avg_predicted_probability

FROM `shopping-behavior-514902.shopping.dashboard_predictions`

GROUP BY cluster_label
ORDER BY cluster_label;