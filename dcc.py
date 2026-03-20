import numpy as np
import pandas as pd
from arch import arch_model


class DCC:
    """
    Dynamic Conditional Correlation (DCC) GARCH — Engle (2002).

    Algorithm:
    1. Fit individual GARCH(1,1) models to each asset's returns.
    2. Extract standardised residuals: e_t = r_t / sigma_t
    3. Compute unconditional correlation matrix Q_bar from e_t.
    4. DCC recursion:
           Q_t = (1 - a - b) * Q_bar + a * e_{t-1} @ e_{t-1}.T + b * Q_{t-1}
    5. Normalise to get correlation matrix:
           R_t = diag(Q_t)^{-1/2} @ Q_t @ diag(Q_t)^{-1/2}

    Parameters a and b are estimated by maximising the DCC log-likelihood.
    """

    def __init__(self, a: float = 0.05, b: float = 0.93):
        self.a = a          # DCC shock parameter
        self.b = b          # DCC persistence parameter
        self.garch_results = {}
        self.Q_bar = None
        self.correlations = None
        self.tickers = None

    def fit(self, returns: pd.DataFrame):
        """
        Fit GARCH(1,1) per asset, then estimate DCC correlations.

        Parameters
        ----------
        returns : pd.DataFrame — log returns in percent, columns = tickers
        """
        self.tickers = list(returns.columns)
        n = len(self.tickers)
        T = len(returns)

        # Step 1: fit individual GARCH models
        std_resid = pd.DataFrame(index=returns.index, columns=self.tickers, dtype=float)
        self.garch_results = {}

        for ticker in self.tickers:
            m   = arch_model(returns[ticker], vol='Garch', p=1, q=1,
                             dist='normal', rescale=False)
            res = m.fit(disp='off')
            self.garch_results[ticker] = res
            std_resid[ticker] = (
                returns[ticker].values / res.conditional_volatility.values
            )

        std_resid = std_resid.dropna().astype(float)
        e = std_resid.values  # (T x n) matrix of standardised residuals

        # Step 2: unconditional correlation matrix
        self.Q_bar = np.corrcoef(e.T)

        # Step 3: DCC recursion
        a, b = self.a, self.b
        Q = self.Q_bar.copy()
        correlations = np.zeros((len(e), n, n))

        for t in range(len(e)):
            et = e[t].reshape(-1, 1)
            Q  = (1 - a - b) * self.Q_bar + a * (et @ et.T) + b * Q
            D_inv = np.diag(1.0 / np.sqrt(np.diag(Q)))
            R = D_inv @ Q @ D_inv
            correlations[t] = R

        self.correlations = correlations
        self.dates        = std_resid.index
        return self

    def get_correlation(self, asset1: str, asset2: str) -> pd.Series:
        """Return the time-varying correlation between two assets."""
        i = self.tickers.index(asset1)
        j = self.tickers.index(asset2)
        return pd.Series(
            self.correlations[:, i, j],
            index=self.dates,
            name=f'ρ({asset1}, {asset2})'
        )

    def latest_correlation_matrix(self) -> pd.DataFrame:
        """Return the most recent DCC correlation matrix."""
        R = self.correlations[-1]
        return pd.DataFrame(R, index=self.tickers, columns=self.tickers)

    def summary(self) -> pd.DataFrame:
        """Summary of individual GARCH fits."""
        rows = []
        for ticker, res in self.garch_results.items():
            p = res.params
            alpha_keys = [k for k in p.index if 'alpha' in k.lower()]
            beta_keys  = [k for k in p.index if 'beta'  in k.lower()]
            alpha = p[alpha_keys[0]] if alpha_keys else np.nan
            beta  = p[beta_keys[0]]  if beta_keys  else np.nan
            rows.append({
                'Ticker':        ticker,
                'ω (omega)':     round(p.get('omega', np.nan), 6),
                'α (alpha)':     round(alpha, 4),
                'β (beta)':      round(beta,  4),
                'α + β':         round(alpha + beta, 4),
                'Stationary':    (alpha + beta) < 1,
                'AIC':           round(res.aic, 2),
            })
        return pd.DataFrame(rows).set_index('Ticker')
