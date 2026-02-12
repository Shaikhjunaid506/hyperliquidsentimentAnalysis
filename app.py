import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

st.set_page_config(layout="wide")
st.title("📊 Hyperliquid Sentiment Intelligence Dashboard")


# LOAD DATA


@st.cache_data
def load_data():
    trades = pd.read_csv("data/historical_data.csv")
    sentiment = pd.read_csv("data/fear_greed_index.csv")

    trades.columns = trades.columns.str.strip().str.lower().str.replace(" ", "_")
    sentiment.columns = sentiment.columns.str.strip().str.lower()

    trades['timestamp_ist'] = pd.to_datetime(trades['timestamp_ist'], errors='coerce')
    trades = trades.dropna(subset=['timestamp_ist'])
    trades['date'] = trades['timestamp_ist'].dt.date

    sentiment['date'] = pd.to_datetime(sentiment['date'], errors='coerce').dt.date

    merged = trades.merge(sentiment[['date','classification']], on='date', how='inner')

    merged['win'] = (merged['closed_pnl'] > 0).astype(int)

    daily = merged.groupby(['date','classification']).agg({
        'closed_pnl':'sum',
        'account':'count',
        'size_usd':'mean',
        'win':'mean'
    }).reset_index()

    daily.rename(columns={
        'account':'trade_count',
        'size_usd':'avg_size',
        'win':'win_rate'
    }, inplace=True)

    return merged, daily

merged, daily = load_data()

# SIDEBAR CONTROLS

st.sidebar.header("Controls")

sentiment_options = daily['classification'].unique()
selected_sentiment = st.sidebar.selectbox(
    "Select Sentiment Regime",
    options=["All"] + list(sentiment_options)
)

# Filter
if selected_sentiment != "All":
    filtered = daily[daily['classification'] == selected_sentiment]
else:
    filtered = daily.copy()

# KPI METRICS

st.subheader("📌 Key Metrics")

col1, col2, col3, col4 = st.columns(4)

col1.metric("Avg Daily PnL", f"{filtered['closed_pnl'].mean():,.2f}")
col2.metric("Win Rate", f"{filtered['win_rate'].mean():.2%}")
col3.metric("Avg Trades / Day", f"{filtered['trade_count'].mean():,.1f}")
col4.metric("Avg Trade Size", f"{filtered['avg_size'].mean():,.2f}")

# RISK METRICS

st.subheader("⚠ Risk Analysis")

volatility = filtered['closed_pnl'].std()
risk_adjusted = filtered['closed_pnl'].mean() / (volatility + 1e-6)
tail_risk = filtered['closed_pnl'].quantile(0.05)

col1, col2, col3 = st.columns(3)
col1.metric("Volatility (Std Dev)", f"{volatility:,.2f}")
col2.metric("Risk-Adjusted Return", f"{risk_adjusted:,.3f}")
col3.metric("5% Worst Day", f"{tail_risk:,.2f}")

# PNL TREND

st.subheader("📈 Daily PnL Trend")

fig = plt.figure(figsize=(10,4))
plt.plot(filtered['date'], filtered['closed_pnl'])
plt.xticks(rotation=45)
plt.title("Daily PnL")
st.pyplot(fig)

# CUMULATIVE PNL

st.subheader("📊 Cumulative PnL")

filtered_sorted = filtered.sort_values("date").copy()
filtered_sorted['cumulative_pnl'] = filtered_sorted['closed_pnl'].cumsum()

fig2 = plt.figure(figsize=(10,4))
plt.plot(filtered_sorted['date'], filtered_sorted['cumulative_pnl'])
plt.xticks(rotation=45)
plt.title("Cumulative PnL")
st.pyplot(fig2)

# DISTRIBUTION

st.subheader("📉 PnL Distribution")

fig3 = plt.figure()
plt.hist(filtered['closed_pnl'], bins=30)
plt.title("PnL Distribution")
st.pyplot(fig3)


# BEHAVIORAL RELATIONSHIPS

st.subheader("🔎 Behavioral Analysis")

fig4 = plt.figure()
plt.scatter(filtered['trade_count'], filtered['closed_pnl'])
plt.xlabel("Trade Count")
plt.ylabel("Daily PnL")
plt.title("Trade Count vs PnL")
st.pyplot(fig4)

fig5 = plt.figure()
plt.scatter(filtered['avg_size'], filtered['closed_pnl'])
plt.xlabel("Average Trade Size")
plt.ylabel("Daily PnL")
plt.title("Avg Trade Size vs PnL")
st.pyplot(fig5)


# REGIME COMPARISON TABLE

st.subheader("📋 Regime Comparison Summary")

summary = daily.groupby('classification').agg({
    'closed_pnl':['mean','std'],
    'trade_count':'mean',
    'avg_size':'mean',
    'win_rate':'mean'
})

st.dataframe(summary)

st.markdown("---")
st.markdown("Built for behavioral regime analysis and predictive research.")
