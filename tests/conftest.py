"""Shared pytest fixtures."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from cpb import config
from cpb.data import MarketData, build_market_data, generate_synthetic_prices, synthetic_metadata


@pytest.fixture(scope="session")
def synthetic_market() -> MarketData:
    """Synthetic market data (deterministic) for engine tests."""
    return build_market_data(generate_synthetic_prices(), synthetic_metadata())


@pytest.fixture()
def two_asset_prices() -> pd.DataFrame:
    """Small deterministic daily price panel for hand-checked backtests."""
    dates = pd.bdate_range("2020-01-01", "2020-12-31")
    n = len(dates)
    a = 100.0 * np.cumprod(np.r_[1.0, np.full(n - 1, 1.001)])
    b = 100.0 * np.cumprod(np.r_[1.0, np.full(n - 1, 0.9995)])
    return pd.DataFrame({config.EQ_GLOBAL: a, config.BOND_GOV: b}, index=dates)
