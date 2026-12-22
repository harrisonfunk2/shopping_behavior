SELECT
    k.cluster_label,
    COUNT(*) AS total_sessions,

    ROUND(AVG(f.total_clicks), 2) AS avg_clicks,
    ROUND(AVG(f.total_carts), 2) AS avg_carts,
    ROUND(AVG(f.total_orders), 2) AS avg_orders,
    ROUND(AVG(f.unique_clicked_products), 2) AS avg_unique_products

FROM
    `shopping-behavior-514902.shopping.session_cluster_labels` AS k

JOIN
    `shopping-behavior-514902.shopping.session_features_train_v2` AS f

ON k.session_id = f.session_id

WHERE k.data_split = 'validation'

GROUP BY k.cluster_label
ORDER BY k.cluster_label;