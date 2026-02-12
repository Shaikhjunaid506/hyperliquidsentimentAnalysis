# Hyperliquid Sentiment Analysis

This project explores how Bitcoin Fear and Greed sentiment connects with
trader behavior and performance on Hyperliquid.

The goal was to understand whether market mood changes trader behavior
and whether that behavior translates into measurable differences in
profitability and risk.

------------------------------------------------------------------------

## How to Run the Notebook

Install required libraries:

pip install -r requirements.txt

Launch Jupyter:

jupyter notebook

Open the notebook and run all cells.

------------------------------------------------------------------------

## How to Run the Dashboard

From the project folder run:

streamlit run app.py

This opens an interactive dashboard to explore profitability, risk
metrics, and regime patterns.

------------------------------------------------------------------------

## Project Structure

analysis_notebook.ipynb\
Main analysis notebook with EDA, regime comparison, modeling, and risk
study

app.py\
Streamlit dashboard

data/\
Trader and sentiment datasets

requirements.txt\
Required Python libraries

------------------------------------------------------------------------

## What I Did

Merged Hyperliquid trade data with the Bitcoin Fear and Greed index
using daily timestamps.

Created daily behavioral metrics: - Total daily PnL - Trade count -
Average trade size - Win rate - Profitability indicator

Analyzed regime-based differences in performance and behavior.

Included: 
- Risk-adjusted returns
- Confidence intervals
- Tail risk analysis
- Drawdown evaluation
- Regime transition effects

Built a next-day profitability prediction model using sentiment and
behavioral features. Also tested volatility prediction since volatility
forecasting is often more stable than return forecasting.

------------------------------------------------------------------------

## Patterns and Findings

Profitability tends to increase during Fear regimes, while volatility also
rises.

The heightened volatility attracts more trader activity and is thereby suggestive of behavioral
Adaptation.

Risk-adjusted performance contrasts with raw returns to show that

Volatility matters. Not on its own, sentiment is not a powerful predictive signal, but in combination with Behavioral features it provides, offer a moderate predictive power.

Volatility prediction seems to be much more stable compared to pure return prediction.

------------------------------------------------------------------------

## Strategy Ideas

Increase disciplined activity during Fear regimes while controlling
size.

Reduce exposure during Greed regimes to manage drawdowns.

Use sentiment for volatility-aware risk adjustment rather than direct
return prediction.

Combine behavioral momentum features with sentiment for stronger signal.

------------------------------------------------------------------------
