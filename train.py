"""Train and compare fraud models.

python train.py          choose the model and cutoff on validation data (Apr-Jun 2020)
python train.py final    score the held-back data (Jun-Dec 2020): run once, at the end
"""
import sys

import duckdb
import lightgbm as lgb
import numpy as np
from sklearn.compose import make_column_transformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

REVIEW_COST = 5  # assumed cost in dollars of checking one flagged payment
BASIC = ["amt", "category", "city_pop", "hour", "weekday"]
HISTORY = ["tx_last_hour", "tx_last_day", "spend_last_day", "amt_vs_card_avg",
           "amt_vs_category_avg", "minutes_since_last", "new_merchant"]


def load():
    con = duckdb.connect()
    con.execute(open("features.sql").read())
    df = con.table("features").df()
    df["category"] = df["category"].astype("category")
    train = df[df.ts < "2020-04-01"]
    valid = df[(df.ts >= "2020-04-01") & ~df.is_test]
    return train, valid, df[df.is_test]


def cost(df, flagged):
    """Dollars lost to missed fraud, plus the cost of reviewing every flagged payment."""
    return df.amt[(df.is_fraud == 1) & ~flagged].sum() + REVIEW_COST * flagged.sum()


def best_cutoff(df, score):
    options = np.unique(np.quantile(score, np.linspace(0.9, 0.9999, 400)))
    return min(options, key=lambda c: cost(df, score >= c))


def report(name, df, score, cutoff):
    flagged = score >= cutoff
    caught = (flagged & (df.is_fraud == 1)).sum()
    print(f"{name:34} PR-AUC {average_precision_score(df.is_fraud, score):.3f}  "
          f"precision {caught / flagged.sum():.0%}  recall {caught / df.is_fraud.sum():.0%}  "
          f"flagged {flagged.sum():6,}  cost ${cost(df, flagged):9,.0f}")


def fit_lightgbm(train, valid, columns):
    model = lgb.LGBMClassifier(n_estimators=1000, learning_rate=0.05, num_leaves=63,
                               min_child_samples=100, random_state=0, deterministic=True,
                               force_row_wise=True, verbose=-1)
    return model.fit(train[columns], train.is_fraud, eval_metric="average_precision",
                     eval_X=valid[columns], eval_y=valid.is_fraud,
                     callbacks=[lgb.early_stopping(50, first_metric_only=True, verbose=False)])


def fit_logistic(train):
    numbers = [c for c in BASIC + HISTORY if c != "category"]
    prepare = make_column_transformer((StandardScaler(), numbers), (OneHotEncoder(), ["category"]))
    model = make_pipeline(prepare, LogisticRegression(max_iter=500))
    return model.fit(train[BASIC + HISTORY].fillna(0), train.is_fraud)


def main(final=False):
    train, valid, test = load()
    logistic = fit_logistic(train)
    basic = fit_lightgbm(train, valid, BASIC)
    full = fit_lightgbm(train, valid, BASIC + HISTORY)
    scorers = {
        "Rule: flag large amounts": lambda d: d.amt.to_numpy(),
        "Logistic regression": lambda d: logistic.predict_proba(d[BASIC + HISTORY].fillna(0))[:, 1],
        "LightGBM, no card history": lambda d: basic.predict_proba(d[BASIC])[:, 1],
        "LightGBM + SQL card history": lambda d: full.predict_proba(d[BASIC + HISTORY])[:, 1],
    }
    df = test if final else valid
    print(f"{len(df):,} payments, {df.is_fraud.sum():,} fraud, "
          f"cost with no checks ${df.amt[df.is_fraud == 1].sum():,.0f}")
    for name, scorer in scorers.items():
        cutoff = best_cutoff(valid, scorer(valid))
        report(name, df, scorer(df), cutoff)
    report("  same model, usual 0.5 cutoff", df, scorer(df), 0.5)
    print("Most used features:", ", ".join(np.array(BASIC + HISTORY)[
        np.argsort(-full.booster_.feature_importance("gain"))][:6]))
    if final:
        rule = scorers["Rule: flag large amounts"]
        out = df[["card", "ts", "amt", "category", "is_fraud", "amt_vs_card_avg",
                  "tx_last_day"]].assign(score=scorer(df))
        out["card"] = out.card.factorize()[0]
        out.astype({"score": "float32", "amt_vs_card_avg": "float32"}).to_parquet(
            "test_scores.parquet", index=False, compression="zstd")
        with open("cutoffs.txt", "w") as f:
            f.write(f"{best_cutoff(valid, rule(valid))} {cutoff}")


if __name__ == "__main__":
    main(final="final" in sys.argv)
