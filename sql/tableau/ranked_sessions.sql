WITH ranked_sessions AS (
    SELECT
        session_id,
        future_order,
        purchase_probability,

        NTILE(5) OVER (
            ORDER BY purchase_probability DESC, session_id
        ) AS score_group

    FROM
        `shopping-behavior-514902.shopping.purchase_predictions_validation`
)

SELECT
    score_group,
    COUNT(*) AS total_sessions,
    COUNTIF(future_order = 1) AS future_orders,

    ROUND(AVG(future_order) * 100, 2)
        AS purchase_rate,

    ROUND(AVG(purchase_probability) * 100, 2)
        AS avg_predicted_probability

FROM ranked_sessions

GROUP BY score_group
ORDER BY score_group;