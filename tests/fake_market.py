"""Deterministic fake downloads for the custom-portfolio builder (no network in tests).

These are SYNTHETIC prices, used only to exercise the code paths.
"""

from __future__ import annotations

import zlib

import numpy as np
import pandas as pd

from cpb import universe as u
from cpb.bonds import CurveData

USD_TICKERS = {"AAPL", "MSFT", "USX"}
STOCKS = {"ENI.MI", "ISP.MI", "NEWCO.MI"} | USD_TICKERS
LATE_START = {"NEWCO.MI": "2021-01-04"}
FAILING = {"BAD"}


def fake_history(ticker: str) -> u.PriceHistory:
    """Synthetic daily history; stocks pay a 1% dividend every March and September."""
    if ticker in FAILING:
        raise u.DownloadError(f"{ticker}: nessun prezzo disponibile su Yahoo Finance")
    seed = zlib.crc32(ticker.encode())
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(LATE_START.get(ticker, "2012-01-02"), "2024-12-31")
    vol = 0.05 + (seed % 20) / 100.0
    rets = rng.normal(0.06 / 252, vol / np.sqrt(252), len(dates))
    rets[0] = 0.0
    close = pd.Series(100.0 * np.exp(np.cumsum(rets)), index=dates)
    is_stock = ticker in STOCKS
    dividends = pd.Series(dtype=float)
    if is_stock:
        ex = [d for d in dates if d.month in (3, 9) and d.day <= 7 and d.weekday() == 0]
        dividends = close.reindex(ex) * 0.01
    return u.PriceHistory(
        ticker=ticker,
        adj_close=close,
        close=close,
        dividends=dividends.dropna(),
        currency="USD" if ticker in USD_TICKERS else "EUR",
        name=f"Fake {ticker}",
        quote_type="EQUITY" if is_stock else "ETF",
        exchange="NMS" if ticker in USD_TICKERS else "MIL",
    )


def fake_fx(iso: str) -> pd.Series:
    """Synthetic EUR/<iso> rate oscillating around 1.1."""
    dates = pd.bdate_range("2010-01-01", "2025-01-31")
    t = np.arange(len(dates))
    return pd.Series(1.1 + 0.05 * np.sin(t / 200.0), index=dates)


def fake_search(query: str, max_results: int = 12) -> list[u.SearchHit]:
    """Two fixed results whatever the query."""
    return [
        u.SearchHit("ENI.MI", "Fake Eni", "EQUITY", "MIL", "Milan"),
        u.SearchHit("SWDA.MI", "Fake World ETF", "ETF", "MIL", "Milan"),
    ]


def fake_curve(
    rate_pct: float = 3.0, country_pct: float = 3.5, aaa_pct: float | None = 2.7
) -> CurveData:
    """Flat synthetic ECB curves (2010-2024) with flat 10-year yields for IT, DE, FR, ES.

    ``aaa_pct=None`` leaves out the AAA curve (snapshots of the earlier flat-spread model).
    """
    idx = pd.bdate_range("2010-01-04", "2024-12-31")

    def flat(rate: float) -> pd.DataFrame:
        return pd.DataFrame(
            {"BETA0": rate, "BETA1": 0.0, "BETA2": 0.0, "BETA3": 0.0, "TAU1": 1.0, "TAU2": 5.0},
            index=idx,
        )

    months = pd.date_range("2010-01-01", "2024-12-01", freq="MS")
    country = pd.DataFrame({c: country_pct for c in ("IT", "DE", "FR", "ES")}, index=months)
    return CurveData(
        params=flat(rate_pct),
        country_10y=country,
        updated_at="2024-12-31",
        aaa_params=None if aaa_pct is None else flat(aaa_pct),
    )
