import numpy as np
import pandas as pd
from arch import arch_model


# ── Individual model fitters ──────────────────────────────────────────────────

def fit_garch(returns: pd.Series, p: int = 1, q: int = 1):
    """GARCH(p,q) — standard symmetric model."""
    model = arch_model(returns, vol='Garch', p=p, q=q, dist='normal', rescale=False)
    return model.fit(disp='off')


def fit_gjr_garch(returns: pd.Series):
    """
    GJR-GARCH(1,1,1) — asymmetric model.
    The extra 'o=1' term captures the leverage effect:
    negative shocks increase variance more than positive shocks of the same size.
    """
    model = arch_model(returns, vol='Garch', p=1, o=1, q=1, dist='normal', rescale=False)
    return model.fit(disp='off')


def fit_egarch(returns: pd.Series):
    """
    EGARCH(1,1) — models log(variance), so variance is always positive
    without needing parameter sign constraints.
    """
    model = arch_model(returns, vol='EGarch', p=1, q=1, dist='normal', rescale=False)
    return model.fit(disp='off')


# ── Model comparison ──────────────────────────────────────────────────────────

def compare_models(returns: pd.Series) -> tuple:
    """
    Fit GARCH(1,1), GJR-GARCH, and EGARCH.
    Return fitted results and an AIC/BIC comparison table.
    Choosing a model via information criteria rather than intuition alone
    is a mark of statistical discipline.
    """
    results = {
        'GARCH(1,1)': fit_garch(returns),
        'GJR-GARCH':  fit_gjr_garch(returns),
        'EGARCH':     fit_egarch(returns),
    }

    comparison = pd.DataFrame({
        name: {
            'Log-Likelihood': round(r.loglikelihood, 2),
            'AIC':            round(r.aic, 2),
            'BIC':            round(r.bic, 2),
            'Params':         len(r.params),
        }
        for name, r in results.items()
    }).T

    best_aic = comparison['AIC'].idxmin()
    best_bic = comparison['BIC'].idxmin()

    return results, comparison, best_aic, best_bic


# ── Parameter interpretation ──────────────────────────────────────────────────

def interpret_garch(result) -> dict:
    """
    Extract and label GARCH(1,1) parameters.

    omega : long-run variance component (unconditional variance floor)
    alpha : shock coefficient — how much yesterday's news impacts today's vol
    beta  : persistence — how much yesterday's variance carries forward

    Stationarity requires alpha + beta < 1.
    Long-run annualised vol = sqrt(omega / (1 - alpha - beta) * 252)
    """
    params = result.params
    p = {}

    # Handle different arch naming conventions
    p['omega'] = params.get('omega', params.get('Const', np.nan))
    alpha_keys = [k for k in params.index if 'alpha' in k.lower()]
    beta_keys  = [k for k in params.index if 'beta'  in k.lower()]
    gamma_keys = [k for k in params.index if 'gamma' in k.lower()]

    p['alpha'] = params[alpha_keys[0]] if alpha_keys else np.nan
    p['beta']  = params[beta_keys[0]]  if beta_keys  else np.nan
    p['gamma'] = params[gamma_keys[0]] if gamma_keys else None  # GJR only

    p['alpha_plus_beta'] = p['alpha'] + p['beta']
    p['stationary']      = p['alpha_plus_beta'] < 1.0
    p['half_life_days']  = np.log(0.5) / np.log(p['alpha_plus_beta']) if p['alpha_plus_beta'] < 1 else np.inf

    if p['stationary']:
        long_run_var = p['omega'] / (1 - p['alpha_plus_beta'])
        p['long_run_vol_annual'] = np.sqrt(long_run_var * 252)
    else:
        p['long_run_vol_annual'] = np.nan

    return p


# ── Volatility extraction ─────────────────────────────────────────────────────

def conditional_vol(result) -> pd.Series:
    """
    Extract fitted conditional volatility (daily %) from a fitted arch model.
    Annualise by multiplying by sqrt(252).
    """
    return result.conditional_volatility  # daily %, same index as returns


def annualised_vol(result) -> pd.Series:
    """Annualised conditional volatility (%)."""
    return conditional_vol(result) * np.sqrt(252)


# ── Multi-step forecast ───────────────────────────────────────────────────────

def forecast_vol(result, horizon: int = 10) -> pd.DataFrame:
    """
    Generate multi-step ahead conditional variance forecasts.
    Returns a DataFrame with columns: h.1 … h.{horizon}
    Variance is in (%)^2 units — take sqrt to get vol, multiply by sqrt(252) to annualise.
    """
    fc = result.forecast(horizon=horizon, reindex=False)
    var_df = fc.variance.iloc[-1]  # last row = forecasts from today

    result_df = pd.DataFrame({
        'Day Ahead':           range(1, horizon + 1),
        'Variance (%)²':       var_df.values,
        'Daily Vol (%)':       np.sqrt(var_df.values),
        'Annual Vol (%)':      np.sqrt(var_df.values * 252),
    })
    return result_df
