-- One row per transaction, using only what was known about the card BEFORE that moment.
CREATE OR REPLACE TABLE features AS
WITH tx AS (
    SELECT cc_num AS card, trans_date_trans_time::TIMESTAMP AS ts, merchant, category, amt,
           city_pop, is_fraud, trans_num, filename LIKE '%Test%' AS is_test
    FROM read_csv('data/fraud*.csv', filename = true)
    -- 91 simulated cards contain only fraud. Real cards do not, and they make the task too easy.
    QUALIFY min(is_fraud) OVER (PARTITION BY cc_num) = 0
)
SELECT card, ts, is_test, is_fraud, amt, category, city_pop,
       hour(ts) AS hour,
       dayofweek(ts) AS weekday,
       count(*) OVER last_hour AS tx_last_hour,
       count(*) OVER last_day AS tx_last_day,
       coalesce(round(sum(amt) OVER last_day, 2), 0) AS spend_last_day,
       round(amt / avg(amt) OVER last_month, 4) AS amt_vs_card_avg,
       round(amt / avg(amt) OVER same_category, 4) AS amt_vs_category_avg,
       date_diff('minute', lag(ts) OVER (PARTITION BY card ORDER BY ts, trans_num), ts) AS minutes_since_last,
       (row_number() OVER (PARTITION BY card, merchant ORDER BY ts, trans_num) = 1)::INT AS new_merchant
FROM tx
WINDOW
    last_hour AS (PARTITION BY card ORDER BY ts
        RANGE BETWEEN INTERVAL 1 HOUR PRECEDING AND INTERVAL 1 MICROSECOND PRECEDING),
    last_day AS (PARTITION BY card ORDER BY ts
        RANGE BETWEEN INTERVAL 1 DAY PRECEDING AND INTERVAL 1 MICROSECOND PRECEDING),
    last_month AS (PARTITION BY card ORDER BY ts
        RANGE BETWEEN INTERVAL 30 DAY PRECEDING AND INTERVAL 1 MICROSECOND PRECEDING),
    same_category AS (PARTITION BY card, category ORDER BY ts, trans_num
        ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING)
ORDER BY ts, trans_num;  -- a fixed order makes training repeatable
