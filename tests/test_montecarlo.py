"""Tests for the goal-based Monte Carlo simulation."""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
import pytest

from cpb import config
from cpb import montecarlo as mc
from cpb import portfolio as pf
from cpb.data import MarketData


@pytest.fixture()
def history(synthetic_market: MarketData) -> pd.Series:
    return mc.portfolio_monthly_returns(
        synthetic_market.monthly_returns, pf.model_weights("Bilanciato")
    )


def _cfg(**kwargs: object) -> mc.MonteCarloConfig:
    base: dict[str, object] = {
        "initial_capital": 50_000.0,
        "monthly_contribution": 300.0,
        "horizon_years": 15,
        "goal": 150_000.0,
        "n_paths": 2_000,
    }
    base.update(kwargs)
    return mc.MonteCarloConfig(**base)  # type: ignore[arg-type]


def test_reproducible_with_seed(history: pd.Series) -> None:
    a = mc.run_simulation(history, _cfg())
    b = mc.run_simulation(history, _cfg())
    np.testing.assert_array_equal(a.final_nominal, b.final_nominal)
    c = mc.run_simulation(history, _cfg(seed=7))
    assert not np.array_equal(a.final_nominal, c.final_nominal)


@pytest.mark.parametrize("method", list(mc.METHODS))
def test_probabilities_in_unit_interval(history: pd.Series, method: str) -> None:
    res = mc.run_simulation(history, _cfg(method=method))
    for p in (res.prob_nominal, res.prob_real):
        assert 0.0 <= p <= 1.0
    # a real goal (today's euro) is harder to reach than the same nominal amount
    assert res.prob_real <= res.prob_nominal
    assert res.p5_final <= res.median_final <= res.p95_final
    assert res.expected_shortfall <= res.p5_final


def test_percentiles_are_ordered(history: pd.Series) -> None:
    res = mc.run_simulation(history, _cfg())
    pct = res.percentiles_nominal.to_numpy()
    assert (np.diff(pct, axis=1) >= -1e-9).all()
    assert res.percentiles_nominal.shape == (15 * 12 + 1, len(config.MC_PERCENTILES))
    assert res.percentiles_nominal.iloc[0].tolist() == pytest.approx([50_000.0] * 5)
    real = res.percentiles_real.iloc[-1].to_numpy()
    assert (real < pct[-1]).all()  # deflated by inflation


def test_deterministic_wealth_matches_closed_form() -> None:
    returns = np.full((3, 12), 0.01)
    wealth = mc.wealth_paths(returns, initial=1000.0, contribution=100.0)
    annuity = sum(1.01**k for k in range(12))  # end-of-month contributions
    expected = 1000.0 * 1.01**12 + 100.0 * annuity
    assert wealth[:, -1] == pytest.approx([expected] * 3)
    growth, ann = mc.growth_and_annuity(returns, [12])[12]
    assert growth == pytest.approx([1.01**12] * 3)
    assert ann == pytest.approx([annuity] * 3)


def test_growth_annuity_identity(history: pd.Series) -> None:
    returns = mc.simulate_returns(history, 500, 120)
    wealth = mc.wealth_paths(returns, 20_000.0, 250.0)
    growth, annuity = mc.growth_and_annuity(returns, [120])[120]
    np.testing.assert_allclose(wealth[:, -1], 20_000.0 * growth + 250.0 * annuity, rtol=1e-12)


def test_constant_history_and_haircut() -> None:
    hist = pd.Series([0.01] * 24)
    no_cut = mc.simulate_returns(hist, 10, 12, method="bootstrap", haircut=0.0)
    assert no_cut == pytest.approx(np.full((10, 12), 0.01))
    cut = mc.simulate_returns(hist, 10, 12, method="normal", haircut=0.02)
    expected = 1.01 / 1.02 ** (1 / 12) - 1
    assert cut == pytest.approx(np.full((10, 12), expected))


def test_haircut_lowers_outcomes(history: pd.Series) -> None:
    low = mc.run_simulation(history, _cfg(haircut=0.03))
    high = mc.run_simulation(history, _cfg(haircut=0.0))
    assert low.median_final < high.median_final
    assert low.prob_nominal <= high.prob_nominal
    assert high.simulated_cagr_median - low.simulated_cagr_median == pytest.approx(0.03, abs=0.01)


def test_vol_multiplier_widens_distribution(history: pd.Series) -> None:
    base = mc.run_simulation(history, _cfg())
    wide = mc.run_simulation(history, _cfg(vol_multiplier=1.5))
    assert (wide.p95_final - wide.p5_final) > (base.p95_final - base.p5_final)


def test_block_bootstrap_indices_are_consecutive_blocks() -> None:
    rng = np.random.default_rng(0)
    idx = mc.block_bootstrap_indices(n_hist=100, n_paths=50, n_months=30, block=12, rng=rng)
    assert idx.shape == (50, 30)
    assert idx.min() >= 0 and idx.max() < 100
    first_block = idx[:, :12]
    steps = np.diff(first_block, axis=1) % 100
    assert (steps == 1).all()  # circular consecutive months inside a block


def test_required_contribution_bisection(history: pd.Series) -> None:
    returns = mc.simulate_returns(history, 2_000, 180)
    target, prob = 200_000.0, 0.7
    c = mc.required_contribution(returns, 50_000.0, 180, target, prob)
    assert c is not None and c > 0
    growth, annuity = mc.growth_and_annuity(returns, [180])[180]
    assert mc.success_probability(growth, annuity, 50_000.0, c, target) >= prob
    assert mc.success_probability(growth, annuity, 50_000.0, c - 2.0, target) < prob


def test_required_contribution_edge_cases(history: pd.Series) -> None:
    returns = mc.simulate_returns(history, 1_000, 60)
    assert mc.required_contribution(returns, 100_000.0, 60, 10_000.0, 0.7) == 0.0
    assert mc.required_contribution(returns, 0.0, 60, 1e12, 0.7, max_contribution=1e4) is None
    with pytest.raises(ValueError):
        mc.required_contribution(returns, 0.0, 60, 1e5, 1.0)


def test_sensitivity_grid_monotone(history: pd.Series) -> None:
    returns = mc.simulate_returns(history, 2_000, 25 * 12)
    grid = mc.sensitivity_grid(returns, 20_000.0, [0, 200, 400, 800], [5, 10, 20, 25], 150_000.0)
    assert grid.shape == (4, 4)
    values = grid.to_numpy()
    assert ((values >= 0) & (values <= 1)).all()
    assert (np.diff(values, axis=0) >= 0).all()  # more contribution -> higher probability
    assert (np.diff(values, axis=1) >= -0.02).all()  # longer horizon -> (almost) higher
    real = mc.sensitivity_grid(returns, 20_000.0, [400], [20], 150_000.0, inflation=0.02)
    assert real.iloc[0, 0] <= grid.loc[400, 20]


def test_ten_thousand_paths_is_fast(history: pd.Series) -> None:
    start = time.perf_counter()
    res = mc.run_simulation(history, _cfg(n_paths=10_000, horizon_years=30), extra_months=120)
    elapsed = time.perf_counter() - start
    assert res.final_nominal.shape == (10_000,)
    assert res.returns.shape == (10_000, 40 * 12)
    assert elapsed < 5.0


def test_unreachable_goal_gives_low_probability(history: pd.Series) -> None:
    res = mc.run_simulation(history, _cfg(goal=1e9))
    assert res.prob_nominal == 0.0
    assert res.goal_nominal_for_real > res.config.goal


def test_invalid_configs() -> None:
    with pytest.raises(ValueError):
        _cfg(method="garch")
    with pytest.raises(ValueError):
        _cfg(horizon_years=0)
    with pytest.raises(ValueError):
        _cfg(initial_capital=0.0, monthly_contribution=0.0)
    with pytest.raises(ValueError):
        _cfg(goal=0.0)
    with pytest.raises(ValueError):
        _cfg(n_paths=10)
    with pytest.raises(ValueError):
        _cfg(block_months=0)
    with pytest.raises(ValueError):
        _cfg(vol_multiplier=0.0)
    with pytest.raises(ValueError):
        _cfg(monthly_contribution=-5.0)


def test_simulate_returns_rejects_short_history() -> None:
    with pytest.raises(ValueError):
        mc.simulate_returns(pd.Series([0.01] * 5), 10, 12)
    with pytest.raises(ValueError):
        mc.simulate_returns(pd.Series([0.01] * 24), 10, 12, method="other")


def test_zero_contribution_and_default_grid() -> None:
    cfg = _cfg(monthly_contribution=0.0)
    assert cfg.total_contributed == cfg.initial_capital
    contributions, horizons = mc.default_grid(cfg)
    assert contributions[0] == 0.0 and len(contributions) > 3
    assert min(horizons) >= 1 and cfg.horizon_years in horizons
    contributions, _ = mc.default_grid(_cfg(monthly_contribution=400.0))
    assert 400.0 in contributions


# ---------------------------------------------------------------------------
# Taxes and decumulation
# ---------------------------------------------------------------------------
def test_net_of_tax() -> None:
    net = mc.net_of_tax(np.array([150.0, 80.0]), 100.0, 0.26)
    assert net.tolist() == pytest.approx([137.0, 80.0])  # no tax on losses
    assert mc.net_of_tax(150.0, 100.0, 0.0) == pytest.approx(150.0)


def test_decumulation_deterministic_zero_returns() -> None:
    returns = np.zeros((4, 120))
    paths, res = mc.simulate_decumulation(
        returns, np.full(4, 120_000.0), 120_000.0, 1_000.0, 0.02, 0, index_withdrawals=False
    )
    assert paths[:, -1] == pytest.approx([0.0] * 4)
    assert res.success_rate == 1.0
    assert res.sustainable_withdrawal == pytest.approx(1_000.0)
    assert res.success_probability(1_001.0) == 0.0
    _, short = mc.simulate_decumulation(
        returns, np.full(4, 60_000.0), 60_000.0, 1_000.0, 0.02, 0, index_withdrawals=False
    )
    assert short.success_rate == 0.0
    assert short.median_depletion_year == pytest.approx(61 / 12)


def test_decumulation_indexation_and_taxes_reduce_sustainable_amount() -> None:
    returns = np.full((10, 240), 0.003)
    start = np.full(10, 300_000.0)
    _, flat = mc.simulate_decumulation(returns, start, 300_000.0, 1_000.0, 0.02, 0, False)
    _, indexed = mc.simulate_decumulation(returns, start, 300_000.0, 1_000.0, 0.02, 0, True)
    assert indexed.sustainable_withdrawal < flat.sustainable_withdrawal
    _, taxed = mc.simulate_decumulation(
        returns, start, 150_000.0, 1_000.0, 0.02, 0, False, tax_rate=0.26
    )
    assert taxed.gross_up == pytest.approx(1 / (1 - 0.26 * 0.5))
    assert taxed.sustainable_withdrawal == pytest.approx(
        flat.sustainable_withdrawal / taxed.gross_up
    )


def test_run_simulation_with_decumulation(history: pd.Series) -> None:
    cfg = _cfg(withdrawal_years=20, monthly_withdrawal=800.0, horizon_years=15)
    res = mc.run_simulation(history, cfg, target_probability=0.8)
    dec = res.decumulation
    assert dec is not None
    assert res.percentiles_nominal.shape[0] == (15 + 20) * 12 + 1
    assert 0.0 <= dec.success_rate <= 1.0
    # threshold-based success matches the path simulation
    assert dec.success_probability(800.0) == pytest.approx(dec.success_rate, abs=0.005)
    assert dec.success_probability(dec.sustainable_withdrawal) >= 0.8
    assert dec.success_probability(dec.sustainable_withdrawal * 1.05) < 0.8 + 0.05


def test_taxes_and_stamp_duty_lower_outcomes(history: pd.Series) -> None:
    base = mc.run_simulation(history, _cfg())
    taxed = mc.run_simulation(history, _cfg(tax_rate=0.22, stamp_duty_rate=0.002))
    assert taxed.median_final < base.median_final
    assert taxed.prob_nominal <= base.prob_nominal
    assert taxed.final_gross is not None
    assert (taxed.final_gross >= taxed.final_nominal - 1e-9).all()
    c_base = mc.required_contribution(base.returns, 50_000.0, 180, 200_000.0, 0.7)
    c_tax = mc.required_contribution(taxed.returns, 50_000.0, 180, 200_000.0, 0.7, tax_rate=0.22)
    assert c_base is not None and c_tax is not None and c_tax > c_base


def test_decumulation_config_validation() -> None:
    with pytest.raises(ValueError):
        _cfg(withdrawal_years=-1)
    with pytest.raises(ValueError):
        _cfg(tax_rate=1.2)
    assert not _cfg().has_decumulation
    assert _cfg(withdrawal_years=5, monthly_withdrawal=100.0).withdrawal_months == 60
