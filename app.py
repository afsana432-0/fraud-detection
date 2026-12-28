"""Fraud dashboard. Run: streamlit run app.py"""
import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

REVIEW_COST = 5
COLORS = {"Model": "#257de0", "Amount rule": "#f47230"}


@st.cache_data
def load():
    df = pd.read_parquet("test_scores.parquet")
    day = df.ts.dt.date
    days = day.nunique()
    n = np.arange(1, 101) * days
    fraud_amt = df.amt * df.is_fraud
    total = fraud_amt.sum()
    curves = []
    for name, column in (("Model", "score"), ("Amount rule", "amt")):
        # Rank within each day, so the limit holds every day and not just on average
        df[name] = df.groupby(day)[column].rank(method="first", ascending=False)
        caught = df.is_fraud.groupby(df[name]).sum().cumsum().to_numpy()[:100]
        saved = fraud_amt.groupby(df[name]).sum().cumsum().to_numpy()[:100]
        curves.append(pd.DataFrame({
            "Method": name, "Payments checked per day": n // days,
            "Fraud caught": caught / df.is_fraud.sum(), "Checks that find fraud": caught / n,
            "Total cost": total - saved + REVIEW_COST * n}))
    return df, days, pd.concat(curves)


df, days, curves = load()
cutoff = float(open("cutoffs.txt").read().split()[1])
flagged = df.score >= cutoff
per_day = flagged.groupby(df.ts.dt.date).sum()
planned = round(per_day.mean())

st.title("Card fraud detection")
st.caption(f"{len(df):,} simulated card payments the model never saw in training, "
           f"{df.ts.min():%b %Y} to {df.ts.max():%b %Y}. Checking a payment is assumed to cost "
           f"${REVIEW_COST}; missed fraud costs its full amount.")

checks = st.slider("How many payments can the team check per day?", 1, 100, planned)
picked = curves[curves["Payments checked per day"] == checks].set_index("Method")
model, rule = picked.loc["Model"], picked.loc["Amount rule"]
a, b, c = st.columns(3)
for box, name, style in ((a, "Fraud caught", "{:.0%}"), (b, "Checks that find fraud", "{:.0%}"),
                         (c, "Total cost", "${:,.0f}")):
    box.metric(f"{name} (model)", style.format(model[name]))
    box.caption(f"Amount rule: {style.format(rule[name])}")

no_limit = df.amt[(df.is_fraud == 1) & ~flagged].sum() + REVIEW_COST * flagged.sum()
st.caption(f"Without a daily limit, the model's own cutoff averages {planned} checks a day, but up to "
           f"{per_day.max()} on busy days. It catches {df.is_fraud[flagged].sum() / df.is_fraud.sum():.0%} "
           f"of fraud and costs ${no_limit:,.0f}.")

st.subheader("Total cost by number of checks")
base = alt.Chart(curves).encode(
    x=alt.X("Payments checked per day", axis=alt.Axis(grid=False)),
    y=alt.Y("Total cost", axis=alt.Axis(format="$,.0f", tickCount=5)),
    color=alt.Color("Method", scale=alt.Scale(domain=list(COLORS), range=list(COLORS.values())),
                    legend=alt.Legend(orient="top", title=None)))
hover = alt.selection_point(on="pointerover", nearest=True, empty=False,
                            fields=["Payments checked per day"])
points = base.mark_point(size=80, filled=True).encode(
    opacity=alt.condition(hover, alt.value(1), alt.value(0)),
    tooltip=["Method", "Payments checked per day", alt.Tooltip("Total cost", format="$,.0f"),
             alt.Tooltip("Fraud caught", format=".0%")]).add_params(hover)
marker = alt.Chart(pd.DataFrame({"Payments checked per day": [checks]})).mark_rule(
    strokeDash=[4, 4], color="gray").encode(x="Payments checked per day")
st.altair_chart(marker + base.mark_line(strokeWidth=2) + points, width="stretch")
st.caption("The dashed line is your choice above.")

with st.expander("Show the numbers"):
    st.dataframe(curves, hide_index=True)

st.subheader("Highest-risk payments")
top = df[df["Model"] <= checks].nlargest(200, "score")
st.dataframe(pd.DataFrame({
    "Time": top.ts, "Amount": top.amt, "Category": top.category,
    "Times usual amount": top.amt_vs_card_avg.round(1), "Payments in last day": top.tx_last_day,
    "Really fraud": top.is_fraud == 1}), hide_index=True)
