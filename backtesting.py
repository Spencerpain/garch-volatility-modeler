import numpy as np
import pandas as pd
from arch import arch_model
from scipy import stats


# ── Realized volatility ───────────────────────────────────────────────────────

def realized_vol(returns: pd.Series, window: int = 21) -> pd.Series:
    """
    Rolling realized volatility: std of log returns over a trailing window.
    Annualised by sqrt(252). In percent units to match GARCH output.
    """
    return returns.rolling(window).std() * np.sqrt(252)


def forecast_errors(garch_vol: pd.Series, realised_vol: pd.Series) -> dict:
    """
    Compute RMSE and MAE between GARCH conditional vol and realized vol.
    Both series should be annualised and in the same units.
    """
    common = garch_vol.dropna().align(realised_vol.dropna(), join='inner')[0].index
    g = garch_vol.loc[common]
    r = realised_vol.loc[common]
    errors = g - r
    return {
        'RMSE': float(np.sqrt((errors ** 2).mean())),
        'MAE':  float(errors.abs().mean()),
        'Bias': float(errors.mean()),
    }


# ── Rolling VaR backtest ──────────────────────────────────────────────────────

def rolling_var_backtest(
    returns: pd.Series,
    confidence: float = 0.95,
    train_window: int = 500,
    refit_every: int = 21,
) -> pd.DataFrame:
    """
    Roll a training window forward, refit GARCH every `refit_every` days,
    and generate 1-day-ahead parametric VaR forecasts.

    VaR_t = -z * sigma_t   where z = norm.ppf(1 - confidence)

    Returns a DataFrame with columns:
        return     : actual return
        var        : VaR estimate (positive number = potential loss)
        exceedance : True when actual loss > VaR
    """
    z = stats.norm.ppf(1 - confidence)  # e.g. -1.645 for 95%

    dates, vars_, returns_ = [], [], []
    last_sigma = np.nan

    for i in range(train_window, len(returns)):
        window_rets = returns.iloc[i - train_window:i]

        # Refit periodically to avoid refitting every single day (expensive)
        if (i - train_window) % refit_every == 0:
            try:
                m = arch_model(window_rets, vol='Garch', p=1, q=1,
                               dist='normal', rescale=False)
                res = m.fit(disp='off')
                fc  = res.forecast(horizon=1, reindex=False)
                last_sigma = float(np.sqrt(fc.variance.iloc[-1, 0]))
            except Exception:
                pass  # keep last sigma if fit fails

        var_t = -z * last_sigma if not np.isnan(last_sigma) else np.nan
        dates.append(returns.index[i])
        vars_.append(var_t)
        returns_.append(float(returns.iloc[i]))

    df = pd.DataFrame({
        'return':     returns_,
        'var':        vars_,
    }, index=dates)

    df['exceedance'] = -df['return'] > df['var']
    return df.dropna()


# ── Kupiec test ───────────────────────────────────────────────────────────────

def kupiec_test(exceedances: pd.Series, confidence: float) -> dict:
    """
    Kupiec Proportion of Failures (POF) test.
    Tests whether the actual exceedance rate is statistically consistent
    with the model's confidence level.
    """
    n      = len(exceedances)
    n_exc  = int(exceedances.sum())
    p_exp  = 1 - confidence
    p_act  = n_exc / n if n > 0 else 0.0

    # Log-likelihood ratio test statistic
    if n_exc == 0 or n_exc == n:
        lr_stat = np.nan
        p_value = np.nan
    else:
        lr_stat = -2 * (
            n_exc * np.log(p_exp / p_act) +
            (n - n_exc) * np.log((1 - p_exp) / (1 - p_act))
        )
        p_value = float(1 - stats.chi2.cdf(lr_stat, df=1))

    # Traffic light
    ratio = p_act / p_exp if p_exp > 0 else np.inf
    if ratio <= 1.5:
        zone = '🟢 Green — Model OK'
    elif ratio <= 2.5:
        zone = '🟡 Yellow — Under Review'
    else:
        zone = '🔴 Red — Model Rejected'

    return {
        'Observations':        n,
        'Expected Exceedances': int(round(p_exp * n)),
        'Actual Exceedances':   n_exc,
        'Expected Rate':        f'{p_exp:.1%}',
        'Actual Rate':          f'{p_act:.1%}',
        'LR Statistic':         round(lr_stat, 4) if not np.isnan(lr_stat) else 'N/A',
        'p-value':              round(p_value, 4)  if not np.isnan(p_value) else 'N/A',
        'Traffic Light':        zone,
    }
