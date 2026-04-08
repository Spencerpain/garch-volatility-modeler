# GARCH Volatility Modeling Suite

A professional volatility forecasting and risk modeling tool built in Python.
Implements GARCH(1,1), GJR-GARCH, EGARCH, DCC-GARCH, and a full VaR backtesting framework.

**Live app:** [garch-volatility-modeler.streamlit.app](https://garch-volatility-modeler-atpkkck8d2ophlv9p9myhf.streamlit.app/)

---

## What This Is

Standard financial models assume **constant volatility** — but real equity returns don't behave that way.
Volatility **clusters**: high-volatility periods are followed by more high-volatility, and calm periods persist.
Volatility also **mean-reverts**: after a shock, it eventually returns to a long-run average.

**GARCH (Generalized Autoregressive Conditional Heteroskedasticity)** captures both of these facts with a simple idea:

> Today's variance depends on yesterday's squared return (the news/shock) and yesterday's variance (the persistence).

GARCH is the workhorse model for volatility forecasting in risk departments, prop desks, and academic finance. It comes up constantly in quant interviews.

---

## Models

### GARCH(1,1)
The standard symmetric model. Three parameters:

| Parameter | Meaning |
|-----------|---------|
| **ω (omega)** | Long-run variance floor |
| **α (alpha)** | Shock sensitivity — how much yesterday's news impacts today's vol |
| **β (beta)** | Persistence — how much yesterday's variance carries forward |

**Stationarity condition:** α + β < 1. If violated, variance is explosive. The model checks this automatically.

**Long-run volatility:** σ∞ = √(ω / (1 − α − β) × 252)

### GJR-GARCH (Asymmetric)
Adds a γ term that lets negative return shocks increase variance *more* than positive shocks of the same size. This is the **leverage effect** — empirically well-documented in equity markets. One extra parameter, significant conceptual upgrade.

### EGARCH
Models **log(variance)** instead of variance directly. No non-negativity constraints needed on parameters. Naturally captures asymmetric responses to shocks.

### DCC-GARCH (Dynamic Conditional Correlation)
Fits individual GARCH models per asset, extracts standardised residuals, then estimates **time-varying correlations** using the Engle (2002) DCC algorithm. Correlations spike during crises and compress during calm markets — something a static covariance matrix completely misses. These dynamic correlations can replace the static cov matrix in a Monte Carlo simulation engine.

---

## Features

- **Volatility clustering visualization** — motivates the model visually before fitting
- **Model fitting + parameter interpretation** — ω, α, β with stationarity check and half-life
- **AIC/BIC model comparison** — choose models via information criteria, not intuition
- **Multi-step ahead forecasting** — see vol forecasts converge to the long-run level
- **Realized vol comparison** — GARCH conditional vol vs rolling realized vol, RMSE/MAE
- **Rolling VaR backtest** — refit GARCH periodically, generate out-of-sample VaR, track exceedances
- **Kupiec test** — statistical test of whether exceedance rate matches the confidence level
- **DCC-GARCH** — time-varying correlation matrix across multiple assets

---

## Tech Stack

- `arch` — GARCH model fitting (Sheppard)
- `yfinance` — live equity data
- `numpy` / `pandas` / `scipy` — computation and statistics
- `matplotlib` — visualization
- `streamlit` — web interface

## Installation (Local)

```bash
git clone https://github.com/Spencerpain/garch-volatility-modeler.git
cd garch-volatility-modeler
pip install -r requirements.txt
streamlit run app.py
```

## File Structure

```
├── data.py          # Data fetching — log returns from Yahoo Finance
├── models.py        # GARCH(1,1), GJR-GARCH, EGARCH — fitting, Greeks, forecasting
├── backtesting.py   # Realized vol, rolling VaR backtest, Kupiec test
├── dcc.py           # DCC-GARCH — dynamic correlations across multiple assets
├── app.py           # Streamlit web app
└── requirements.txt
```
