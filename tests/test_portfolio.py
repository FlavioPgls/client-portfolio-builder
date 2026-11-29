"""Tests for model portfolios and portfolio characteristics."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from cpb import config
from cpb import portfolio as pf


@pytest.mark.parametrize("profile", config.PROFILES)
def test_model_weights_sum_to_exactly_100(profile: str) -> None:
    assert sum(config.MODEL_WEIGHTS_PCT[profile].values()) == 100
    weights = pf.model_weights(profile)
    assert weights.sum() == pytest.approx(1.0, abs=1e-12)
    assert pf.validate_weights(weights) == []
    assert list(weights.index) == list(config.ASSET_CLASSES)


@pytest.mark.parametrize("profile", config.PROFILES)
def test_model_portfolios_respect_equity_limit(profile: str) -> None:
    weights = pf.model_weights(profile)
    assert pf.equity_share(weights) <= config.PROFILE_SPECS[profile].max_equity


def test_equity_share_increases_with_risk() -> None:
    shares = [pf.equity_share(pf.model_weights(p)) for p in config.PROFILES]
    assert shares == sorted(shares)
    assert shares == pytest.approx([0.10, 0.25, 0.45, 0.65, 0.85])


def test_all_profiles_have_specs_and_weights() -> None:
    assert set(config.PROFILE_SPECS) == set(config.PROFILES)
    assert set(config.MODEL_WEIGHTS_PCT) == set(config.PROFILES)
    for spec in config.PROFILE_SPECS.values():
        assert 0 < spec.vol_min < spec.vol_max


def test_benchmarks_sum_to_one() -> None:
    for name, w in config.BENCHMARKS.items():
        assert sum(w.values()) == pytest.approx(1.0), name


def test_validate_weights_errors() -> None:
    w = pf.model_weights("Bilanciato")
    w[config.CASH] += 0.01
    errors = pf.validate_weights(w)
    assert any("100%" in e for e in errors)
    neg = pf.weights_series({config.EQ_GLOBAL: 1.2, config.CASH: -0.2})
    errors = pf.validate_weights(neg)
    assert any("negativi" in e for e in errors)
    assert any("superare" in e for e in errors)
    nan = pf.model_weights("Prudente")
    nan[config.GOLD] = np.nan
    assert pf.validate_weights(nan)


def test_weights_series_rejects_unknown_class() -> None:
    with pytest.raises(ValueError):
        pf.weights_series({"crypto": 1.0})
    with pytest.raises(ValueError):
        pf.model_weights("Spericolato")


def test_allocation_by_bucket() -> None:
    buckets = pf.allocation_by_bucket(pf.model_weights("Moderato"))
    assert buckets["Azionario"] == pytest.approx(0.25)
    assert buckets["Obbligazionario"] == pytest.approx(0.55)
    assert buckets["Alternativi"] == pytest.approx(0.10)
    assert buckets["Monetario"] == pytest.approx(0.10)
    assert buckets.sum() == pytest.approx(1.0)


def test_weighted_ter_hand_computed() -> None:
    w = pf.weights_series({config.EQ_GLOBAL: 0.5, config.BOND_GOV: 0.5})
    expected = 0.5 * config.INSTRUMENTS[config.EQ_GLOBAL].ter + 0.5 * (
        config.INSTRUMENTS[config.BOND_GOV].ter
    )
    assert pf.weighted_ter(w) == pytest.approx(expected)


def test_portfolio_volatility_two_uncorrelated_assets() -> None:
    rng = np.random.default_rng(1)
    n = 240
    r = pd.DataFrame(
        {
            config.EQ_GLOBAL: rng.normal(0, 0.04, n),
            config.BOND_GOV: rng.normal(0, 0.01, n),
        }
    )
    w = pd.Series({config.EQ_GLOBAL: 0.5, config.BOND_GOV: 0.5})
    cov = r.cov() * 12
    expected = np.sqrt(0.25 * cov.iloc[0, 0] + 0.25 * cov.iloc[1, 1] + 2 * 0.25 * cov.iloc[0, 1])
    assert pf.portfolio_volatility(w, r) == pytest.approx(expected)
    rc = pf.risk_contributions(w, r)
    assert rc.sum() == pytest.approx(1.0)
    assert rc[config.EQ_GLOBAL] > rc[config.BOND_GOV]


def test_risk_contributions_zero_variance() -> None:
    r = pd.DataFrame({config.CASH: [0.0] * 12})
    rc = pf.risk_contributions(pd.Series({config.CASH: 1.0}), r)
    assert rc.sum() == 0.0


def test_profile_limit_warnings() -> None:
    aggressive = pf.model_weights("Aggressivo")
    warnings = pf.profile_limit_warnings(aggressive, "Prudente", volatility=0.12)
    assert any("quota azionaria" in w for w in warnings)
    assert any("superiore" in w for w in warnings)
    assert pf.profile_limit_warnings(pf.model_weights("Bilanciato"), "Bilanciato", 0.07) == []
    low = pf.profile_limit_warnings(pf.model_weights("Prudente"), "Aggressivo", 0.04)
    assert any("inferiore" in w for w in low)
    concentrated = pf.weights_series({config.EQ_GLOBAL: 0.9, config.CASH: 0.1})
    assert any(
        "diversificazione" in w for w in pf.profile_limit_warnings(concentrated, "Aggressivo")
    )


def test_is_model_portfolio() -> None:
    w = pf.model_weights("Dinamico")
    assert pf.is_model_portfolio(w, "Dinamico")
    assert not pf.is_model_portfolio(w, "Bilanciato")


def test_instruments_table() -> None:
    table = pf.instruments_table(pf.model_weights("Bilanciato"))
    assert len(table) == len(config.ASSET_CLASSES)
    assert table["Peso"].sum() == pytest.approx(1.0)
    assert set(table["Ticker"]) == {i.ticker for i in config.INSTRUMENTS.values()}
