"""Simulated A/B test on the held-back payments: amount rule (A) against the model (B).

Cards, not payments, are split at random, because one card's payments are related.
"""
import numpy as np
import pandas as pd
from scipy import stats

from train import REVIEW_COST


def card_costs(df, flagged):
    """Cost per card: missed fraud plus reviews."""
    missed = df.amt * ((df.is_fraud == 1) & ~flagged)
    return (missed + REVIEW_COST * flagged).groupby(df.card).sum().to_numpy()


def split(n, rng):
    return rng.permutation(n) < n // 2


if __name__ == "__main__":
    df = pd.read_parquet("test_scores.parquet")
    rule_cutoff, model_cutoff = map(float, open("cutoffs.txt").read().split())
    rule = card_costs(df, df.amt >= rule_cutoff)
    model = card_costs(df, df.score >= model_cutoff)
    rng = np.random.default_rng(0)

    in_a = split(len(rule), rng)
    test = stats.ttest_ind(model[~in_a], rule[in_a], equal_var=False)
    low, high = test.confidence_interval()
    print(f"A (rule):  {in_a.sum()} cards, ${rule[in_a].mean():.2f} per card")
    print(f"B (model): {(~in_a).sum()} cards, ${model[~in_a].mean():.2f} per card")
    print(f"Difference ${model[~in_a].mean() - rule[in_a].mean():.2f}, "
          f"95% interval ${low:.2f} to ${high:.2f}, p = {test.pvalue:.2g}")

    ab, aa = [], []
    for _ in range(2000):
        in_a = split(len(rule), rng)
        ab.append(stats.ttest_ind(model[~in_a], rule[in_a], equal_var=False).pvalue < 0.05)
        aa.append(stats.ttest_ind(rule[~in_a], rule[in_a], equal_var=False).pvalue < 0.05)
    print(f"Repeated 2,000 times: finds the difference in {np.mean(ab):.0%} of splits (power); "
          f"false alarms when both groups use the rule: {np.mean(aa):.1%}")
