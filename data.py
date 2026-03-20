import numpy as np
import pandas as pd
import yfinance as yf


def fetch_returns(ticker: str, start: str, end: str) -> pd.Series:
    """
    Download adjusted close prices and compute log returns in percent.
    The arch library expects returns in percentage terms (e.g. 1.5 not 0.015).
    """
    raw = yf.download(ticker, start=start, end=end,
                      auto_adjust=True, progress=False)

    if isinstance(raw.columns, pd.MultiIndex):
        prices = raw['Close'][ticker] if ticker in raw['Close'].columns else raw['Close'].iloc[:, 0]
    else:
        prices = raw['Close']

    prices = prices.dropna()
    returns = np.log(prices / prices.shift(1)).dropna() * 100  # percent log returns
    returns.name = ticker
    return returns


def fetch_multi_returns(tickers: list, start: str, end: str) -> pd.DataFrame:
    """
    Fetch log returns for multiple tickers, aligned on common trading days.
    """
    series = {}
    for t in tickers:
        try:
            series[t] = fetch_returns(t, start, end)
        except Exception:
            pass
    df = pd.DataFrame(series).dropna()
    return df
