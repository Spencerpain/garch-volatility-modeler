import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import warnings
import datetime
warnings.filterwarnings('ignore')

from data import fetch_returns, fetch_multi_returns
from models import (fit_garch, fit_gjr_garch, fit_egarch, compare_models,
                    interpret_garch, conditional_vol, annualised_vol, forecast_vol)
from backtesting import realized_vol, forecast_errors, rolling_var_backtest, kupiec_test
from dcc import DCC

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(page_title="GARCH Volatility Modeler", page_icon="📉", layout="wide")
st.title("GARCH Volatility Modeling Suite")
st.markdown(
    "Fit GARCH(1,1), GJR-GARCH, and EGARCH models to equity returns. "
    "Forecast volatility, backtest VaR, and estimate dynamic correlations via DCC-GARCH."
)

# ── Sidebar ───────────────────────────────────────────────────────────────────
st.sidebar.title("⚙️ Settings")

with st.sidebar.expander("Data", expanded=True):
    ticker    = st.text_input("Ticker", value="SPY")
    end_date  = datetime.date.today()
    start_date = st.date_input("Start Date", value=end_date - datetime.timedelta(days=5*365))
    end_date   = st.date_input("End Date",   value=end_date)

with st.sidebar.expander("Backtest Settings"):
    confidence  = st.slider("VaR Confidence", 0.90, 0.99, 0.95, step=0.01)
    train_window = st.number_input("Training Window (days)", value=500, step=50)
    refit_every  = st.number_input("Refit Every N Days", value=21, step=5)
    rv_window    = st.number_input("Realized Vol Window (days)", value=21, step=5)

with st.sidebar.expander("DCC — Multi-Asset"):
    dcc_tickers_raw = st.text_input("Tickers (comma-separated)", "SPY, QQQ, GLD, TLT")
    dcc_tickers = [t.strip().upper() for t in dcc_tickers_raw.split(",") if t.strip()]
    dcc_a = st.number_input("DCC α", value=0.05, step=0.01, format="%.3f")
    dcc_b = st.number_input("DCC β", value=0.93, step=0.01, format="%.3f")

# ── Load data ─────────────────────────────────────────────────────────────────
@st.cache_data
def load(ticker, start, end):
    return fetch_returns(ticker, str(start), str(end))

with st.spinner(f"Downloading {ticker} data…"):
    try:
        returns = load(ticker, start_date, end_date)
    except Exception as e:
        st.error(f"Could not fetch data: {e}")
        st.stop()

# ── Fit models ────────────────────────────────────────────────────────────────
@st.cache_resource
def fit_all(ticker, start, end):
    rets = fetch_returns(ticker, str(start), str(end))
    results, comparison, best_aic, best_bic = compare_models(rets)
    return rets, results, comparison, best_aic, best_bic

with st.spinner("Fitting GARCH models…"):
    returns, model_results, comparison, best_aic, best_bic = fit_all(ticker, start_date, end_date)

garch_result = model_results['GARCH(1,1)']
params       = interpret_garch(garch_result)

# ── Tabs ──────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "📈 Data & Returns",
    "🔧 GARCH(1,1) Fit",
    "⚖️ Model Comparison",
    "🔮 Forecasting",
    "📊 Realized Vol",
    "🧪 VaR Backtest",
])

# ════════════════════════════════════════════════════════════
# Tab 1 — Data & Returns
# ════════════════════════════════════════════════════════════
with tab1:
    st.subheader(f"{ticker} Log Returns")

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Observations", f"{len(returns):,}")
    m2.metric("Mean Daily Return", f"{returns.mean():.4f}%")
    m3.metric("Daily Std Dev", f"{returns.std():.4f}%")
    m4.metric("Ann. Volatility", f"{returns.std() * np.sqrt(252):.2f}%")

    fig, axes = plt.subplots(2, 1, figsize=(11, 6), sharex=False)

    # Returns series
    axes[0].plot(returns.index, returns.values, linewidth=0.7, color='steelblue')
    axes[0].set_title(f"{ticker} Daily Log Returns (%)")
    axes[0].set_ylabel("Return (%)")
    axes[0].axhline(0, color='black', linewidth=0.5)
    axes[0].grid(alpha=0.3)

    # Rolling vol — shows clustering visually
    roll_vol = returns.rolling(21).std() * np.sqrt(252)
    axes[1].fill_between(roll_vol.index, roll_vol.values, alpha=0.4, color='tomato')
    axes[1].plot(roll_vol.index, roll_vol.values, linewidth=0.8, color='tomato')
    axes[1].set_title("21-Day Rolling Annualised Volatility (%) — Clustering Visible")
    axes[1].set_ylabel("Volatility (%)")
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    st.info(
        "**Volatility clustering** is visible in both charts: large return swings cluster together, "
        "and calm periods persist. Standard models assume constant vol — GARCH captures this."
    )

    with st.expander("Return Distribution"):
        fig2, axes2 = plt.subplots(1, 2, figsize=(10, 4))
        axes2[0].hist(returns.values, bins=80, edgecolor='white', color='steelblue', alpha=0.8)
        axes2[0].set_title("Return Distribution")
        axes2[0].set_xlabel("Return (%)")

        from scipy import stats as scipy_stats
        scipy_stats.probplot(returns.values, plot=axes2[1])
        axes2[1].set_title("QQ Plot vs Normal")
        plt.tight_layout()
        st.pyplot(fig2)
        plt.close(fig2)

# ════════════════════════════════════════════════════════════
# Tab 2 — GARCH(1,1) Fit
# ════════════════════════════════════════════════════════════
with tab2:
    st.subheader("GARCH(1,1) Parameter Estimates")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("ω (omega)",  f"{params['omega']:.6f}",
              help="Long-run variance floor")
    c2.metric("α (alpha)",  f"{params['alpha']:.4f}",
              help="Shock coefficient — sensitivity to yesterday's news")
    c3.metric("β (beta)",   f"{params['beta']:.4f}",
              help="Persistence — how much yesterday's variance carries forward")
    c4.metric("α + β",      f"{params['alpha_plus_beta']:.4f}",
              delta="Stationary ✅" if params['stationary'] else "Non-stationary ❌")

    col1, col2 = st.columns(2)
    col1.metric("Long-Run Annualised Vol", f"{params['long_run_vol_annual']:.2f}%")
    col2.metric("Vol Half-Life", f"{params['half_life_days']:.1f} days")

    if params['stationary']:
        st.success("✅ α + β < 1 — stationarity condition satisfied. Volatility mean-reverts to the long-run level.")
    else:
        st.error("❌ α + β ≥ 1 — non-stationary. Variance process is explosive or random-walk.")

    st.divider()
    st.subheader("Conditional Volatility — GARCH(1,1) Fit")

    cond_vol_ann = annualised_vol(garch_result)

    fig, ax = plt.subplots(figsize=(11, 4))
    ax.plot(cond_vol_ann.index, cond_vol_ann.values,
            color='tomato', linewidth=1, label='GARCH(1,1) Conditional Vol (Ann.)')
    ax.axhline(params['long_run_vol_annual'], color='navy', linestyle='--',
               linewidth=1, label=f"Long-Run Vol = {params['long_run_vol_annual']:.1f}%")
    ax.set_title(f"{ticker} GARCH(1,1) Annualised Conditional Volatility (%)")
    ax.set_ylabel("Volatility (%)")
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    st.divider()
    with st.expander("Full Model Summary"):
        st.text(str(garch_result.summary()))

# ════════════════════════════════════════════════════════════
# Tab 3 — Model Comparison
# ════════════════════════════════════════════════════════════
with tab3:
    st.subheader("GARCH(1,1) vs GJR-GARCH vs EGARCH")
    st.write("Models compared on information criteria — lower AIC/BIC is better.")

    comp_display = comparison.copy()
    comp_display['Best AIC'] = comp_display.index == best_aic
    comp_display['Best BIC'] = comp_display.index == best_bic
    st.dataframe(comp_display.style.highlight_min(subset=['AIC', 'BIC'], color='#c8f7c5'),
                 use_container_width=True)

    st.info(f"**AIC selects:** {best_aic}  |  **BIC selects:** {best_bic}")

    st.divider()
    st.subheader("Conditional Volatility Comparison")

    fig, ax = plt.subplots(figsize=(11, 4.5))
    colors = {'GARCH(1,1)': 'steelblue', 'GJR-GARCH': 'tomato', 'EGARCH': 'mediumseagreen'}
    for name, res in model_results.items():
        vol = annualised_vol(res)
        ax.plot(vol.index, vol.values, label=name, linewidth=1,
                color=colors.get(name), alpha=0.85)
    ax.set_title(f"{ticker} — Annualised Conditional Volatility by Model (%)")
    ax.set_ylabel("Volatility (%)")
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    st.divider()
    st.subheader("GJR-GARCH Leverage Effect")
    gjr_params = model_results['GJR-GARCH'].params
    gamma_keys = [k for k in gjr_params.index if 'gamma' in k.lower()]
    if gamma_keys:
        gamma = gjr_params[gamma_keys[0]]
        if gamma > 0:
            st.success(f"γ (gamma) = {gamma:.4f} > 0 — **Leverage effect confirmed.** "
                       "Negative shocks increase variance more than positive shocks.")
        else:
            st.warning(f"γ = {gamma:.4f} — No significant leverage effect detected.")

# ════════════════════════════════════════════════════════════
# Tab 4 — Forecasting
# ════════════════════════════════════════════════════════════
with tab4:
    st.subheader("Multi-Step Ahead Volatility Forecast")

    horizon = st.slider("Forecast Horizon (days)", 5, 60, 10)
    fc_df   = forecast_vol(garch_result, horizon=horizon)

    col1, col2 = st.columns(2)
    with col1:
        st.dataframe(fc_df.style.format({
            'Variance (%)²':  '{:.6f}',
            'Daily Vol (%)':  '{:.4f}',
            'Annual Vol (%)': '{:.2f}',
        }), use_container_width=True)

    with col2:
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot(fc_df['Day Ahead'], fc_df['Annual Vol (%)'],
                'o-', color='tomato', linewidth=2, markersize=5)
        ax.axhline(params['long_run_vol_annual'], color='navy', linestyle='--',
                   linewidth=1, label=f"Long-run vol = {params['long_run_vol_annual']:.1f}%")
        ax.set_xlabel("Days Ahead")
        ax.set_ylabel("Annualised Vol (%)")
        ax.set_title(f"GARCH(1,1) {horizon}-Day Ahead Vol Forecast")
        ax.legend()
        ax.grid(alpha=0.3)
        st.pyplot(fig)
        plt.close(fig)

    st.info(
        "GARCH forecasts revert toward the long-run vol level as the horizon increases. "
        "The speed of reversion is governed by α + β — higher values mean slower reversion."
    )

    st.divider()
    st.subheader("Conditional Vol History + Forecast")

    cond_vol_ann = annualised_vol(garch_result)
    last_date    = cond_vol_ann.index[-1]
    fc_dates     = pd.date_range(last_date + pd.Timedelta(days=1), periods=horizon, freq='B')

    fig, ax = plt.subplots(figsize=(11, 4))
    ax.plot(cond_vol_ann.index[-252:], cond_vol_ann.values[-252:],
            color='steelblue', linewidth=1, label='Historical Conditional Vol')
    ax.plot(fc_dates, fc_df['Annual Vol (%)'].values,
            'o--', color='tomato', linewidth=2, markersize=5, label='Forecast')
    ax.axhline(params['long_run_vol_annual'], color='grey', linestyle=':', linewidth=1,
               label='Long-Run Vol')
    ax.set_ylabel("Annualised Vol (%)")
    ax.set_title(f"{ticker} Conditional Volatility + {horizon}-Day Forecast")
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

# ════════════════════════════════════════════════════════════
# Tab 5 — Realized Vol
# ════════════════════════════════════════════════════════════
with tab5:
    st.subheader("GARCH Conditional Vol vs Realized Volatility")

    rv = realized_vol(returns, window=int(rv_window))
    cv = annualised_vol(garch_result)
    errors = forecast_errors(cv, rv)

    c1, c2, c3 = st.columns(3)
    c1.metric("RMSE", f"{errors['RMSE']:.4f}%")
    c2.metric("MAE",  f"{errors['MAE']:.4f}%")
    c3.metric("Bias (GARCH − Realized)", f"{errors['Bias']:.4f}%")

    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.plot(cv.index,  cv.values,  color='tomato',    linewidth=1,   label='GARCH Conditional Vol (Ann.)', alpha=0.9)
    ax.plot(rv.index,  rv.values,  color='steelblue', linewidth=1.2, label=f'{int(rv_window)}-Day Realized Vol (Ann.)', alpha=0.8)
    ax.set_title(f"{ticker} — GARCH vs Realized Volatility (%)")
    ax.set_ylabel("Annualised Volatility (%)")
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    st.info(
        "GARCH conditional vol is a forward-looking estimate — it reacts quickly to shocks but smooths "
        "out noise. Realized vol is backward-looking. The gap between them is the **volatility risk premium**."
    )

# ════════════════════════════════════════════════════════════
# Tab 6 — VaR Backtest
# ════════════════════════════════════════════════════════════
with tab6:
    st.subheader("Rolling GARCH-VaR Backtest")
    st.write(
        f"Roll a {int(train_window)}-day training window, refit GARCH every {int(refit_every)} days, "
        f"and generate 1-day-ahead parametric VaR at {confidence:.0%} confidence."
    )
    st.write("**VaR formula:** VaR_t = −z × σ_t  where z = Φ⁻¹(1 − confidence)")

    if st.button("▶ Run Backtest"):
        with st.spinner("Running rolling backtest — this may take a minute…"):
            bt = rolling_var_backtest(
                returns,
                confidence=confidence,
                train_window=int(train_window),
                refit_every=int(refit_every),
            )
            kup = kupiec_test(bt['exceedance'], confidence)

        c1, c2, c3 = st.columns(3)
        c1.metric("Total Days", kup['Observations'])
        c2.metric("Expected Exceedances", kup['Expected Exceedances'])
        c3.metric("Actual Exceedances", kup['Actual Exceedances'])

        zone = kup['Traffic Light']
        if 'Green' in zone:
            st.success(zone)
        elif 'Yellow' in zone:
            st.warning(zone)
        else:
            st.error(zone)

        kupiec_df = pd.DataFrame(list(kup.items()), columns=['Metric', 'Value']).set_index('Metric')
        st.dataframe(kupiec_df, use_container_width=True)

        fig, ax = plt.subplots(figsize=(11, 4.5))
        ax.plot(bt.index, -bt['return'], color='steelblue', linewidth=0.7,
                label='Actual Loss', alpha=0.7)
        ax.plot(bt.index, bt['var'], color='tomato', linewidth=1.2,
                label=f'{confidence:.0%} GARCH VaR')
        exc = bt[bt['exceedance']]
        ax.scatter(exc.index, -exc['return'], color='red', s=12, zorder=5,
                   label=f'Exceedances (n={len(exc)})')
        ax.set_ylabel("Loss / VaR (%)")
        ax.set_title(f"{ticker} GARCH VaR Backtest ({confidence:.0%} Confidence)")
        ax.legend()
        ax.grid(alpha=0.3)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    st.divider()
    st.subheader("DCC-GARCH — Dynamic Correlations")
    st.write(f"Fit individual GARCH(1,1) per asset, then estimate time-varying correlations via DCC. Assets: {', '.join(dcc_tickers)}")

    if st.button("▶ Run DCC-GARCH"):
        with st.spinner(f"Fitting DCC-GARCH for {', '.join(dcc_tickers)}…"):
            try:
                multi_rets = fetch_multi_returns(dcc_tickers, str(start_date), str(end_date))
                if multi_rets.shape[1] < 2:
                    st.error("Need at least 2 assets with overlapping data.")
                else:
                    dcc = DCC(a=dcc_a, b=dcc_b)
                    dcc.fit(multi_rets)

                    st.subheader("Individual GARCH Fits")
                    st.dataframe(dcc.summary().style.format("{:.4f}"), use_container_width=True)

                    st.subheader("Latest Correlation Matrix")
                    latest_corr = dcc.latest_correlation_matrix()
                    st.dataframe(latest_corr.style.format("{:.4f}").background_gradient(
                        cmap='RdYlGn', vmin=-1, vmax=1), use_container_width=True)

                    st.subheader("Time-Varying Correlations")
                    pairs = [(dcc_tickers[i], dcc_tickers[j])
                             for i in range(len(dcc_tickers))
                             for j in range(i + 1, len(dcc_tickers))]

                    fig, axes = plt.subplots(len(pairs), 1,
                                             figsize=(11, 3 * len(pairs)), sharex=True)
                    if len(pairs) == 1:
                        axes = [axes]

                    for ax, (a1, a2) in zip(axes, pairs):
                        corr = dcc.get_correlation(a1, a2)
                        ax.plot(corr.index, corr.values, linewidth=1, color='steelblue')
                        ax.axhline(corr.mean(), color='tomato', linestyle='--',
                                   linewidth=0.8, label=f'Mean = {corr.mean():.3f}')
                        ax.set_ylabel(f"ρ({a1},{a2})")
                        ax.set_title(f"DCC Correlation: {a1} vs {a2}")
                        ax.legend(fontsize=8)
                        ax.grid(alpha=0.3)

                    plt.tight_layout()
                    st.pyplot(fig)
                    plt.close(fig)

                    st.info(
                        "DCC correlations are time-varying — they spike during crises (correlations go to 1) "
                        "and compress during calm markets. A static covariance matrix misses this entirely. "
                        "These time-varying sigmas can replace the static cov matrix in the Monte Carlo engine."
                    )

            except Exception as e:
                st.error(f"DCC failed: {e}")
