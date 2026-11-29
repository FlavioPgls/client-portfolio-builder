"""Tests for performance and risk metrics, using values computed by hand."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from cpb import metrics as m


def _monthly(values: list[float], start: str = "2020-01-31") -> pd.Series:
    return pd.Series(values, index=pd.date_range(start, periods=len(values), freq="ME"))


def _daily(values: list[float], start: str = "2020-01-01") -> pd.Series:
    return pd.Series(values, index=pd.date_range(start, periods=len(values), freq="D"))


def test_periodic_rate() -> None:
    assert m.periodic_rate(0.12682503013196977, 12) == pytest.approx(0.01)
    assert m.periodic_rate(0.0) == 0.0


def test_total_return() -> None:
    assert m.total_return(_daily([100, 90, 125])) == pytest.approx(0.25)
    assert math.isnan(m.total_return(_daily([100])))


def test_cagr_from_values_ten_years_doubling() -> None:
    values = pd.Series([100.0, 200.0], index=pd.to_datetime(["2000-01-01", "2010-01-01"]))
    # 2 ** (1/10) - 1 = 7.177%  (3653 calendar days ~ 10.001 years)
    assert m.cagr(values) == pytest.approx(0.071773, abs=1e-4)


def test_cagr_from_returns_constant_one_percent() -> None:
    # (1.01 ** 12) - 1 = 12.6825%
    assert m.cagr_from_returns(_monthly([0.01] * 12)) == pytest.approx(0.126825, abs=1e-6)
    assert m.cagr_from_returns(_monthly([0.01] * 24)) == pytest.approx(0.126825, abs=1e-6)


def test_cagr_total_loss() -> None:
    assert m.cagr_from_returns(_monthly([-1.0, 0.1])) == -1.0


def test_annualized_volatility() -> None:
    # std (ddof=1) of [1%, -1%, 1%, -1%] = 1.1547%; x sqrt(12) = 4%
    r = _monthly([0.01, -0.01, 0.01, -0.01])
    assert m.annualized_volatility(r) == pytest.approx(0.04)


def test_sharpe_ratio() -> None:
    # mean 1%, std 1.1547% -> 0.866 x sqrt(12) = 3.0
    r = _monthly([0.02, 0.0, 0.02, 0.0])
    assert m.sharpe_ratio(r, rf_annual=0.0) == pytest.approx(3.0)


def test_sharpe_ratio_with_risk_free() -> None:
    rf = (1.01**12) - 1  # 1% per month
    r = _monthly([0.03, 0.01, 0.03, 0.01])  # excess = [2%, 0%, 2%, 0%]
    assert m.sharpe_ratio(r, rf_annual=rf) == pytest.approx(3.0)


def test_sharpe_zero_volatility_is_nan() -> None:
    assert math.isnan(m.sharpe_ratio(_monthly([0.01] * 5)))


def test_sortino_ratio() -> None:
    # mean 0.5% -> 6% p.a.; downside dev sqrt(mean([0,1e-4,0,1e-4])) = 0.7071% -> x sqrt(12)
    r = _monthly([0.02, -0.01, 0.02, -0.01])
    assert m.sortino_ratio(r, rf_annual=0.0) == pytest.approx(math.sqrt(6))


def test_sortino_without_losses_is_nan() -> None:
    assert math.isnan(m.sortino_ratio(_monthly([0.01, 0.02, 0.03])))


def test_max_drawdown_with_dates() -> None:
    values = _daily([100, 120, 90, 110, 130, 125])
    info = m.max_drawdown(values)
    assert info.max_drawdown == pytest.approx(-0.25)
    assert info.peak_date == pd.Timestamp("2020-01-02")
    assert info.trough_date == pd.Timestamp("2020-01-03")
    assert info.recovery_date == pd.Timestamp("2020-01-05")
    assert info.recovered
    assert info.decline_days == 1
    assert info.recovery_days == 2


def test_max_drawdown_not_recovered() -> None:
    info = m.max_drawdown(_daily([100, 80, 90]))
    assert info.max_drawdown == pytest.approx(-0.2)
    assert info.recovery_date is None
    assert not info.recovered
    assert info.recovery_days is None


def test_max_drawdown_monotonic_series() -> None:
    info = m.max_drawdown(_daily([100, 101, 102]))
    assert info.max_drawdown == 0.0
    assert info.peak_date is None
    assert info.decline_days is None


def test_drawdown_series() -> None:
    dd = m.drawdown_series(_daily([100, 50, 100, 75]))
    assert dd.tolist() == pytest.approx([0.0, -0.5, 0.0, -0.25])


def test_calmar_ratio() -> None:
    assert m.calmar_ratio(0.06, -0.20) == pytest.approx(0.3)
    assert math.isnan(m.calmar_ratio(0.06, 0.0))


def test_historical_var_and_cvar() -> None:
    # 20 observations; 5% quantile (linear) at position 0.95:
    # -0.10 + 0.95 * (-0.05 + 0.10) = -0.0525
    r = pd.Series([-0.10, -0.05] + [0.01] * 18)
    assert m.historical_var(r, 0.95) == pytest.approx(0.0525)
    assert m.historical_cvar(r, 0.95) == pytest.approx(0.10)
    assert m.historical_cvar(r, 0.95) >= m.historical_var(r, 0.95)


def test_var_empty_is_nan() -> None:
    assert math.isnan(m.historical_var(pd.Series([], dtype=float)))
    assert math.isnan(m.historical_cvar(pd.Series([], dtype=float)))


def test_calendar_year_returns_and_counts() -> None:
    r = _monthly([0.01] * 12 + [0.02] * 3, start="2020-01-31")
    years = m.calendar_year_returns(r)
    assert years.loc[2020] == pytest.approx(0.126825, abs=1e-6)
    assert years.loc[2021] == pytest.approx(1.02**3 - 1)
    counts = m.months_per_year(r)
    assert counts.loc[2020] == 12
    assert counts.loc[2021] == 3


def test_positive_share() -> None:
    assert m.positive_share(pd.Series([0.01, -0.01, 0.0, 0.02])) == 0.5


def test_rolling_returns() -> None:
    r = _monthly([0.01] * 48)
    one_year = m.rolling_returns(r, 12)
    three_years = m.rolling_returns(r, 36)
    assert len(one_year) == 37
    assert len(three_years) == 13
    assert one_year.iloc[0] == pytest.approx(0.126825, abs=1e-6)
    assert three_years.iloc[0] == pytest.approx(0.126825, abs=1e-6)  # annualised
    cumulative = m.rolling_returns(r, 36, annualize=False)
    assert cumulative.iloc[0] == pytest.approx(1.01**36 - 1)


def test_correlation_matrix() -> None:
    frame = pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0], "b": [2.0, 4.0, 6.0, 8.0]})
    corr = m.correlation_matrix(frame)
    assert corr.loc["a", "b"] == pytest.approx(1.0)


def test_money_weighted_return_single_flow() -> None:
    flows = pd.Series([100.0], index=[pd.Timestamp("2021-01-01")])
    irr = m.money_weighted_return(flows, 110.0, pd.Timestamp("2022-01-01"))
    assert irr == pytest.approx(1.1 ** (365.25 / 365) - 1, abs=1e-8)


def test_money_weighted_return_two_flows() -> None:
    # 100 invested twice, one year apart; 10% p.a. -> 100*1.21 + 100*1.1 = 231
    flows = pd.Series(
        [100.0, 100.0], index=[pd.Timestamp("2020-01-01"), pd.Timestamp("2020-12-31")]
    )
    irr = m.money_weighted_return(flows, 231.0, pd.Timestamp("2021-12-31"))
    assert irr == pytest.approx(0.10, abs=2e-3)


def test_money_weighted_return_invalid() -> None:
    assert math.isnan(m.money_weighted_return(pd.Series(dtype=float), 100.0, pd.Timestamp("2020")))


def test_summarize_on_simple_series() -> None:
    monthly = _monthly([0.02, -0.01] * 12, start="2020-01-31")
    index = (1 + monthly).cumprod() * 100
    index = pd.concat([pd.Series([100.0], index=[pd.Timestamp("2019-12-31")]), index])
    s = m.summarize(index, monthly, rf_annual=0.0)
    assert s.n_months == 24
    assert s.best_month == pytest.approx(0.02)
    assert s.worst_month == pytest.approx(-0.01)
    assert s.positive_months == pytest.approx(0.5)
    assert s.drawdown.max_drawdown == pytest.approx(-0.01)
    assert s.best_year_label in (2020, 2021)
    assert np.isfinite(s.sharpe) and np.isfinite(s.sortino) and np.isfinite(s.calmar)
    assert s.total_return == pytest.approx((1.02 * 0.99) ** 12 - 1)
