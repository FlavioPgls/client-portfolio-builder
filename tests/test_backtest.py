"""Tests for the backtest engine."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from cpb import config
from cpb import portfolio as pf
from cpb.backtest import (
    BacktestConfig,
    benchmark_weights,
    contribution_table,
    event_schedule,
    run_backtest,
)
from cpb.data import MarketData

TWO = {config.EQ_GLOBAL: 0.6, config.BOND_GOV: 0.4}


def _weights(mapping: dict[str, float]) -> pd.Series:
    return pf.weights_series(mapping)


def _naive_constant_mix(
    prices: pd.DataFrame, weights: pd.Series, rebalance_dates: set[pd.Timestamp], capital: float
) -> pd.Series:
    """Independent day-by-day implementation without costs (reference for tests)."""
    w = weights[weights > 0]
    px = prices[w.index]
    holdings = w.to_numpy() * capital
    values = [capital]
    for t in range(1, len(px)):
        holdings = holdings * (px.iloc[t].to_numpy() / px.iloc[t - 1].to_numpy())
        if px.index[t] in rebalance_dates:
            holdings = w.to_numpy() * holdings.sum()
        values.append(holdings.sum())
    return pd.Series(values, index=px.index)


def test_single_asset_buy_and_hold_tracks_price(two_asset_prices: pd.DataFrame) -> None:
    cfg = BacktestConfig(
        weights=_weights({config.EQ_GLOBAL: 1.0}),
        initial_capital=1000.0,
        rebalancing="none",
        transaction_cost_bps=0.0,
    )
    res = run_backtest(two_asset_prices, cfg)
    expected = (
        1000.0 * two_asset_prices[config.EQ_GLOBAL] / two_asset_prices[config.EQ_GLOBAL].iloc[0]
    )
    np.testing.assert_allclose(res.values.to_numpy(), expected.to_numpy())
    assert res.rebalance_dates == []
    assert res.total_costs == 0.0
    assert res.twr_index.iloc[-1] / 100 == pytest.approx(expected.iloc[-1] / 1000.0)


def test_weights_return_to_target_after_rebalancing(synthetic_market: MarketData) -> None:
    weights = pf.model_weights("Bilanciato")
    for tc in (0.0, 25.0):
        cfg = BacktestConfig(weights=weights, rebalancing="quarterly", transaction_cost_bps=tc)
        res = run_backtest(synthetic_market.prices, cfg)
        assert res.rebalance_dates
        for d in res.rebalance_dates:
            np.testing.assert_allclose(
                res.weights.loc[d].to_numpy(), weights.to_numpy(), atol=1e-12
            )
        # between rebalancing dates weights drift away from target
        drift = (res.weights - weights).abs().max(axis=1)
        assert drift.max() > 0.005


def test_zero_costs_match_naive_implementation(synthetic_market: MarketData) -> None:
    weights = pf.model_weights("Dinamico")
    cfg = BacktestConfig(weights=weights, rebalancing="annual", transaction_cost_bps=0.0)
    res = run_backtest(synthetic_market.prices, cfg)
    reference = _naive_constant_mix(
        synthetic_market.prices, weights, set(res.rebalance_dates), cfg.initial_capital
    )
    np.testing.assert_allclose(res.values.to_numpy(), reference.to_numpy(), rtol=1e-10)
    assert res.total_costs == 0.0
    assert res.total_fees == 0.0


def test_costs_reduce_final_value(synthetic_market: MarketData) -> None:
    weights = pf.model_weights("Bilanciato")
    base = run_backtest(
        synthetic_market.prices, BacktestConfig(weights=weights, transaction_cost_bps=0.0)
    )
    costly = run_backtest(
        synthetic_market.prices, BacktestConfig(weights=weights, transaction_cost_bps=50.0)
    )
    assert costly.final_value < base.final_value
    assert costly.total_costs > 0
    # the initial purchase is charged: 50 bps of the capital on day one
    assert costly.transaction_costs.iloc[0] == pytest.approx(0.005 * costly.config.initial_capital)


def test_accounting_identity_with_all_frictions(synthetic_market: MarketData) -> None:
    weights = pf.model_weights("Moderato")
    cfg = BacktestConfig(
        weights=weights,
        rebalancing="semiannual",
        transaction_cost_bps=15.0,
        apply_ter=True,
        extra_annual_fee=0.005,
        monthly_contribution=500.0,
    )
    res = run_backtest(synthetic_market.prices, cfg)
    reconstructed = res.total_invested - res.total_costs - res.total_fees + res.pnl_by_asset.sum()
    assert res.final_value == pytest.approx(reconstructed, rel=1e-10)
    table = contribution_table(res)
    assert table["Euro"].sum() == pytest.approx(res.final_value - res.total_invested, rel=1e-9)


def test_fees_accrue_pro_rata(two_asset_prices: pd.DataFrame) -> None:
    flat = two_asset_prices.copy()
    flat[:] = 100.0  # no market moves: only fees change the value
    cfg = BacktestConfig(
        weights=_weights({config.EQ_GLOBAL: 1.0}),
        initial_capital=10_000.0,
        rebalancing="none",
        transaction_cost_bps=0.0,
        extra_annual_fee=0.01,
    )
    res = run_backtest(flat, cfg)
    days = (flat.index[-1] - flat.index[0]).days
    day_gaps = flat.index.to_series().diff().dt.days.iloc[1:].to_numpy()
    expected_loss = 10_000.0 * (1 - np.prod(1 - 0.01 * day_gaps / 365.25))
    assert res.total_fees == pytest.approx(expected_loss, rel=1e-9)
    assert res.total_fees == pytest.approx(10_000.0 * 0.01 * days / 365.25, rel=0.01)


def test_ter_switch(synthetic_market: MarketData) -> None:
    weights = pf.model_weights("Aggressivo")
    off = run_backtest(synthetic_market.prices, BacktestConfig(weights=weights))
    on = run_backtest(synthetic_market.prices, BacktestConfig(weights=weights, apply_ter=True))
    assert off.total_fees == 0.0
    assert on.total_fees > 0.0
    assert on.final_value < off.final_value


def test_contributions_do_not_change_twr_single_asset(two_asset_prices: pd.DataFrame) -> None:
    weights = _weights({config.EQ_GLOBAL: 1.0})
    without = run_backtest(
        two_asset_prices,
        BacktestConfig(weights=weights, transaction_cost_bps=0.0, rebalancing="none"),
    )
    with_pac = run_backtest(
        two_asset_prices,
        BacktestConfig(
            weights=weights, transaction_cost_bps=0.0, rebalancing="none", monthly_contribution=200
        ),
    )
    np.testing.assert_allclose(with_pac.twr_index.to_numpy(), without.twr_index.to_numpy())
    n_contrib = int((with_pac.flows.iloc[1:] > 0).sum())
    assert n_contrib == 12  # 12 month ends after 1 Jan 2020 (Jan..Dec)
    assert with_pac.total_invested == pytest.approx(without.config.initial_capital + 12 * 200)
    assert with_pac.final_value > without.final_value


def test_event_schedule_annual_and_quarterly() -> None:
    dates = pd.bdate_range("2020-01-01", "2022-12-30")
    contrib, annual = event_schedule(dates, "annual")
    assert contrib.sum() == 36
    assert annual.sum() == 3
    assert list(dates[annual].month) == [12, 12, 12]
    _, quarterly = event_schedule(dates, "quarterly")
    assert quarterly.sum() == 12
    _, none = event_schedule(dates, "none")
    assert none.sum() == 0
    _, semi = event_schedule(dates, "semiannual")
    assert semi.sum() == 6


def test_monthly_returns_consistent_with_index(synthetic_market: MarketData) -> None:
    res = run_backtest(
        synthetic_market.prices, BacktestConfig(weights=pf.model_weights("Bilanciato"))
    )
    compounded = float(np.prod(1 + res.monthly_returns.to_numpy()))
    assert compounded == pytest.approx(res.twr_index.iloc[-1] / 100.0, rel=1e-10)
    assert len(res.monthly_returns) == len(synthetic_market.monthly_returns)


def test_invalid_configs() -> None:
    w = pf.model_weights("Prudente")
    with pytest.raises(ValueError):
        BacktestConfig(weights=w, rebalancing="weekly")
    with pytest.raises(ValueError):
        BacktestConfig(weights=w, initial_capital=0)
    with pytest.raises(ValueError):
        BacktestConfig(weights=w, monthly_contribution=-1)
    with pytest.raises(ValueError):
        BacktestConfig(weights=w * 0.5)
    with pytest.raises(ValueError):
        BacktestConfig(weights=w, transaction_cost_bps=-5)


def test_missing_prices_rejected(two_asset_prices: pd.DataFrame) -> None:
    cfg = BacktestConfig(weights=_weights({config.GOLD: 1.0}))
    with pytest.raises(ValueError, match="mancanti"):
        run_backtest(two_asset_prices, cfg)
    holes = two_asset_prices.copy()
    holes.iloc[5, 0] = np.nan
    with pytest.raises(ValueError):
        run_backtest(holes, BacktestConfig(weights=_weights(TWO)))
    with pytest.raises(ValueError):
        run_backtest(two_asset_prices.iloc[:1], BacktestConfig(weights=_weights(TWO)))


def test_benchmark_weights() -> None:
    for name in config.BENCHMARKS:
        assert benchmark_weights(name).sum() == pytest.approx(1.0)
    with pytest.raises(ValueError):
        benchmark_weights("S&P 500")


def test_turnover_positive_with_rebalancing(synthetic_market: MarketData) -> None:
    w = pf.model_weights("Bilanciato")
    bh = run_backtest(synthetic_market.prices, BacktestConfig(weights=w, rebalancing="none"))
    q = run_backtest(synthetic_market.prices, BacktestConfig(weights=w, rebalancing="quarterly"))
    assert bh.annual_turnover == 0.0
    assert q.annual_turnover > 0.0
