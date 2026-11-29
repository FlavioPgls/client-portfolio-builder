"""Tests for stress tests and the constrained efficient frontier."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from cpb import advanced, config
from cpb import portfolio as pf
from cpb.data import MarketData


def test_rate_shock_uses_duration() -> None:
    shock = advanced.rate_shock_returns(0.01)
    assert shock[config.BOND_GOV] == pytest.approx(-0.07)
    assert shock[config.BOND_CORP] == pytest.approx(-0.045)
    assert shock[config.CASH] == 0.0


def test_stress_impact_hand_computed() -> None:
    w = pf.model_weights("Bilanciato")  # 38/7/25/15/10/5
    impacts = advanced.stress_impact(w, advanced.default_shocks())
    assert impacts["Azionario −20%"] == pytest.approx(-0.20 * 0.45)
    assert impacts["Tassi +1%"] == pytest.approx(-0.07 * 0.25 - 0.045 * 0.15)
    assert impacts["Oro −10%"] == pytest.approx(-0.01)
    combined = impacts["Combinato: azioni −20% e tassi +1%"]
    assert combined == pytest.approx(impacts["Azionario −20%"] + impacts["Tassi +1%"])


def test_stress_more_severe_for_aggressive_equity_shock() -> None:
    shocks = advanced.default_shocks()
    prudent = advanced.stress_impact(pf.model_weights("Prudente"), shocks)
    aggressive = advanced.stress_impact(pf.model_weights("Aggressivo"), shocks)
    assert aggressive["Azionario −20%"] < prudent["Azionario −20%"]
    assert aggressive["Tassi +1%"] > prudent["Tassi +1%"]  # fewer bonds


def test_historical_episodes(synthetic_market: MarketData) -> None:
    w = pf.model_weights("Dinamico")
    episodes = {
        "Test": ("2015-03-02", "2015-06-30"),
        "Fuori campione": ("1990-01-01", "1990-02-01"),
    }
    table = advanced.historical_episodes(w, synthetic_market.prices, episodes)
    assert list(table["Episodio"]) == ["Test"]
    window = synthetic_market.prices.loc["2015-03-02":"2015-06-30"]
    expected = float((w * (window.iloc[-1] / window.iloc[0] - 1)).sum())
    assert table.loc[0, "Portafoglio"] == pytest.approx(expected)


def test_efficient_frontier_properties(synthetic_market: MarketData) -> None:
    model = pf.model_weights("Bilanciato")
    res = advanced.efficient_frontier(synthetic_market.monthly_returns, model, max_weight=0.6)
    f = res.frontier
    assert len(f) >= 10
    weights = f[list(config.ASSET_CLASSES)]
    np.testing.assert_allclose(weights.sum(axis=1), 1.0, atol=1e-6)
    assert (weights.to_numpy() >= -1e-6).all()
    assert (weights.to_numpy() <= 0.6 + 1e-6).all()
    # along the frontier, higher return requires higher volatility
    by_ret = f.sort_values("return")
    assert (np.diff(by_ret["volatility"].to_numpy()) >= -1e-6).all()
    # the optimised portfolio has the model's volatility and at least its return (in-sample)
    assert res.optimized_weights is not None and res.optimized_point is not None
    assert res.optimized_point[0] <= res.model_point[0] + 1e-6
    assert res.optimized_point[1] >= res.model_point[1] - 1e-6
    assert res.optimized_weights.sum() == pytest.approx(1.0)


def test_efficient_frontier_respects_class_bounds(synthetic_market: MarketData) -> None:
    model = pf.model_weights("Moderato")
    bounds = {config.CASH: (0.05, 0.10)}
    res = advanced.efficient_frontier(
        synthetic_market.monthly_returns, model, max_weight=0.5, bounds_by_class=bounds
    )
    cash = res.frontier[config.CASH]
    assert cash.min() >= 0.05 - 1e-6 and cash.max() <= 0.10 + 1e-6


def test_efficient_frontier_rejects_impossible_bounds(synthetic_market: MarketData) -> None:
    with pytest.raises(ValueError):
        advanced.efficient_frontier(
            synthetic_market.monthly_returns, pf.model_weights("Prudente"), max_weight=0.1
        )


def test_annual_moments() -> None:
    r = pd.DataFrame({"a": [0.01, 0.03], "b": [0.0, 0.0]})
    mu, cov = advanced.annual_moments(r)
    assert mu["a"] == pytest.approx(0.24)
    assert cov.loc["a", "a"] == pytest.approx(np.var([0.01, 0.03], ddof=1) * 12)


def test_episodes_for_frequency() -> None:
    assert advanced.episodes_for("D") is advanced.HISTORICAL_EPISODES
    monthly = advanced.episodes_for("M")
    assert any("2008" in v[1] or "2009" in v[1] for v in monthly.values())
