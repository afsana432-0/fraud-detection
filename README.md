# Card fraud detection with SQL features and a cost-based cutoff

Finds fraud in 1.85 million simulated card payments, and picks who to check by **money saved**,
not accuracy. Accuracy is misleading here: 99.6% of the test payments are honest.

**[Try the live dashboard](https://fraud-detection-eukiazo5xtewg5tmsyfyns.streamlit.app/)**

![Dashboard comparing the model with a simple amount rule](screenshot.png)

## Results on held-back data

Trained on January 2019 to March 2020. Model and cutoff chosen on April to June 2020.
Tested on 555,556 later payments (June to December 2020, 1,982 of them fraud).

| Method | PR-AUC | Fraud caught | Checks that find fraud | Total cost |
|---|---|---|---|---|
| No checks | | 0% | | $1,025,425 |
| Rule: check large amounts | 0.124 | 73% | 10% | $97,266 |
| Logistic regression | 0.339 | 72% | 14% | $190,804 |
| LightGBM, no card history | 0.776 | 92% | 24% | $53,984 |
| **LightGBM + SQL card history** | **0.953** | **97%** | **59%** | **$35,623** |
| Same model, usual 0.5 cutoff | 0.953 | 85% | 94% | $125,616 |

Total cost is the amount of missed fraud plus $5 for each payment checked. The $5 is my assumption.

I ran the held-back test again after fixing the row order so that training repeats exactly. No
choice was made from these scores. The model's cost was between $32,599 and $35,623 across those
runs, and the table shows the final, repeatable one.

**A fixed daily limit costs more.** The model's cutoff averages 17 checks a day, but fraud comes in
bursts, so it needs up to 44 on busy days. The dashboard and screenshot show a strict limit instead: at
17 checks every day, the model catches 85% of fraud and costs $149,752. The rule catches 37% and costs
$355,297.

**Simulated A/B test:** cards split at random between the rule and the model. The model cost
$71.01 less per card (95% interval $55.77 to $86.26). Giving both groups the rule raised a false
alarm in 5.0% of 2,000 repeats, as expected.

## What made the difference

- **SQL window functions** (`features.sql`) describe each card's past: payments in the last hour
  and day, spending in the last day, and the amount compared with that card's usual.
  They cut the cost by 34% compared with the same model without them.
- **No looking ahead.** Each feature uses only earlier payments. I recomputed 300 rows a second way
  and all matched.
- **A cutoff based on cost.** The usual 0.5 cutoff misses more fraud and costs 3.5 times more.

## Where it fails

- **The data is simulated,** so real fraud would be harder. I removed 91 cards that contained only
  fraud, because they made the task unrealistically easy.
- **Small payments slip through.** It missed 69 frauds, and 43% of them were under $30.
- **December is harder.** Payments double and fraud is rarer, so only 46% of checks find fraud.
- **The cost is simplified.** It assumes every checked fraud is stopped in full, and ignores
  annoyed customers.
- **Logistic regression was not tuned,** so treat it as a rough baseline.

## Run it

```
pip install -r requirements.txt
streamlit run app.py          # dashboard, uses the saved scores
python download.py            # full data, about 500 MB
python train.py               # compare models on validation data
python train.py final         # score the held-back data
python ab_test.py
```

Data: [Sparkov simulated transactions](https://www.kaggle.com/datasets/kartik2112/fraud-detection)
(CC0). Code written with AI help.
