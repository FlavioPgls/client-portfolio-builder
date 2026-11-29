"""Tests for the simplified Italian tax rules and their use in the backtest."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from cpb import config, taxes
from cpb import portfolio as pf
from cpb.backtest import BacktestConfig, contribution_table, run_backtest
from cpb.data import MarketData


def test_rates() -> None:
    assert taxes.tax_rate(config.EQ_GLOBAL) == 0.26
    assert taxes.tax_rate(config.BOND_GOV) == 0.125
    assert taxes.tax_rate(config.GOLD) == 0.26
    blended = taxes.blended_rate({config.EQ_GLOBAL: 0.5, config.BOND_GOV: 0.5})
    assert blended == pytest.approx(0.1925)
    assert taxes.blended_rate({}) == 0.26


def test_etf_gains_are_not_offset_by_losses() -> None:
    ledger = taxes.TaxLedger()
    tax = ledger.tax_due({config.EQ_GLOBAL: 1000.0, config.BOND_CORP: -400.0}, 2020)
    assert tax == pytest.approx(260.0)  # ETF gain taxed in full (redditi di capitale)
    assert ledger.losses.total == pytest.approx(400.0)  # loss kept in the carry-forward


def test_etc_gains_use_the_loss_carryforward() -> None:
    ledger = taxes.TaxLedger()
    ledger.tax_due({config.EQ_EM: -300.0}, 2020)
    tax = ledger.tax_due({config.GOLD: 1000.0}, 2022)
    assert tax == pytest.approx(0.26 * 700.0)
    assert ledger.losses.total == pytest.approx(0.0)


def test_loss_carryforward_expires_after_four_years() -> None:
    ledger = taxes.TaxLedger()
    ledger.tax_due({config.EQ_EM: -300.0}, 2018)
    assert ledger.tax_due({config.GOLD: 100.0}, 2022, commit=False) == pytest.approx(0.0)
    assert ledger.tax_due({config.GOLD: 100.0}, 2023) == pytest.approx(26.0)  # expired


def test_govt_bond_reduced_rate_and_preview_does_not_mutate() -> None:
    ledger = taxes.TaxLedger()
    preview = ledger.tax_due({config.BOND_GOV: 1000.0, config.GOLD: -50.0}, 2021, commit=False)
    assert preview == pytest.approx(125.0)
    assert ledger.losses.total == 0.0 and ledger.paid == 0.0


def test_loss_bucket_fifo() -> None:
    bucket = taxes.LossCarryForward()
    bucket.add(2019, 100.0)
    bucket.add(2020, 50.0)
    assert bucket.use(2021, 120.0) == pytest.approx(120.0)
    assert bucket.total == pytest.approx(30.0)
    bucket.add(2020, -5.0)  # ignored
    assert bucket.total == pytest.approx(30.0)


# ---------------------------------------------------------------------------
# Backtest integration
# ---------------------------------------------------------------------------
def _trend_prices() -> pd.DataFrame:
    dates = pd.bdate_range("2019-01-01", "2022-12-30")
    n = len(dates)
    up = 100 * np.cumprod(np.r_[1.0, np.full(n - 1, 1.0008)])
    flat = np.full(n, 100.0)
    return pd.DataFrame({config.EQ_GLOBAL: up, config.CASH: flat}, index=dates)


def test_buy_and_hold_pays_no_tax_until_liquidation() -> None:
    prices = _trend_prices()
    w = pf.weights_series({config.EQ_GLOBAL: 1.0})
    res = run_backtest(
        prices,
        BacktestConfig(weights=w, rebalancing="none", transaction_cost_bps=0.0, apply_taxes=True),
    )
    assert res.total_taxes == 0.0
    gain = res.final_value - res.config.initial_capital
    assert res.liquidation_tax == pytest.approx(0.26 * gain)
    assert res.net_liquidation_value == pytest.approx(res.final_value - 0.26 * gain)


def test_rebalancing_realises_taxable_gains() -> None:
    prices = _trend_prices()
    w = pf.weights_series({config.EQ_GLOBAL: 0.5, config.CASH: 0.5})
    base = run_backtest(prices, BacktestConfig(weights=w, transaction_cost_bps=0.0))
    taxed = run_backtest(
        prices, BacktestConfig(weights=w, transaction_cost_bps=0.0, apply_taxes=True)
    )
    assert taxed.total_taxes > 0
    assert taxed.final_value < base.final_value
    # weights still back on target after each taxed rebalance
    for d in taxed.rebalance_dates:
        np.testing.assert_allclose(taxed.weights.loc[d, [config.EQ_GLOBAL, config.CASH]], 0.5)
    # total tax (paid + liquidation) is close to 26% of the equity gain
    assert taxed.total_taxes + taxed.liquidation_tax == pytest.approx(
        0.26 * (taxed.pnl_by_asset[config.EQ_GLOBAL]), rel=0.05
    )


def test_stamp_duty_is_two_per_mille_per_year() -> None:
    dates = pd.bdate_range("2020-01-01", "2021-12-31")
    flat = pd.DataFrame({config.CASH: np.full(len(dates), 100.0)}, index=dates)
    w = pf.weights_series({config.CASH: 1.0})
    res = run_backtest(
        flat,
        BacktestConfig(
            weights=w,
            rebalancing="none",
            transaction_cost_bps=0.0,
            stamp_duty_rate=0.002,
            initial_capital=10_000.0,
        ),
    )
    days = (dates[-1] - dates[0]).days
    assert res.total_stamp_duty == pytest.approx(10_000 * 0.002 * days / 365.25, rel=0.002)
    assert (res.stamp_duty > 0).sum() == 2  # end of 2020 and last day


def test_accounting_identity_with_taxes(synthetic_market: MarketData) -> None:
    cfg = BacktestConfig(
        weights=pf.model_weights("Dinamico"),
        rebalancing="quarterly",
        monthly_contribution=300.0,
        apply_taxes=True,
        stamp_duty_rate=0.002,
    )
    res = run_backtest(synthetic_market.prices, cfg)
    reconstructed = (
        res.total_invested
        - res.total_costs
        - res.total_fees
        - res.total_taxes
        - res.total_stamp_duty
        + res.pnl_by_asset.sum()
    )
    assert res.final_value == pytest.approx(reconstructed, rel=1e-9)
    table = contribution_table(res)
    assert table["Euro"].sum() == pytest.approx(res.final_value - res.total_invested, rel=1e-9)
    assert "Imposta di bollo" in table["Voce"].to_list()


# ---------------------------------------------------------------------------
# Tolerance bands
# ---------------------------------------------------------------------------
def test_bands_rebalance_only_when_drift_exceeds_threshold(synthetic_market: MarketData) -> None:
    w = pf.model_weights("Bilanciato")
    wide = run_backtest(
        synthetic_market.prices,
        BacktestConfig(weights=w, rebalancing="bands", band_threshold=0.10),
    )
    narrow = run_backtest(
        synthetic_market.prices,
        BacktestConfig(weights=w, rebalancing="bands", band_threshold=0.02),
    )
    monthly = run_backtest(synthetic_market.prices, BacktestConfig(weights=w, rebalancing="none"))
    assert monthly.n_rebalances == 0
    assert 0 < wide.n_rebalances < narrow.n_rebalances
    # after each band rebalance weights are back on target
    for d in narrow.rebalance_dates:
        np.testing.assert_allclose(narrow.weights.loc[d].to_numpy(), w.to_numpy(), atol=1e-12)
    # at month ends without rebalancing, drift stays within the band (checked the day before)
    month_ends = narrow.weights.groupby(narrow.weights.index.to_period("M")).tail(1)
    drift = (month_ends - w).abs().max(axis=1)
    rebalanced = set(narrow.rebalance_dates)
    assert all(drift[d] <= 0.02 + 1e-9 for d in drift.index if d not in rebalanced)


def test_band_threshold_validation() -> None:
    with pytest.raises(ValueError):
        BacktestConfig(weights=pf.model_weights("Prudente"), rebalancing="bands", band_threshold=0)
    with pytest.raises(ValueError):
        BacktestConfig(weights=pf.model_weights("Prudente"), stamp_duty_rate=-0.1)
