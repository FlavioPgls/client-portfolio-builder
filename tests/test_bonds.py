"""Tests for single bonds valued from the ECB curve (synthetic curves, no network)."""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import pytest

from cpb import bonds, builder, universe
from cpb.bonds import BondSpec, CurveData


def flat_curve(rate_pct: float = 3.0, country_pct: dict[str, float] | None = None) -> CurveData:
    """Flat euro-area curve at ``rate_pct`` (continuous) on business days 2010-2026."""
    idx = pd.bdate_range("2010-01-04", "2026-12-15")
    params = pd.DataFrame(
        {"BETA0": rate_pct, "BETA1": 0.0, "BETA2": 0.0, "BETA3": 0.0, "TAU1": 1.0, "TAU2": 5.0},
        index=idx,
    )
    months = pd.date_range("2010-01-01", "2026-12-01", freq="MS")
    country = pd.DataFrame(
        {c: v for c, v in (country_pct or {}).items()}, index=months, dtype=float
    )
    return CurveData(params=params, country_10y=country, updated_at="2026-12-16")


def test_svensson_matches_known_limits():
    p = np.array([2.0, 1.0, 0.0, 0.0, 1.5, 5.0])
    # short end tends to beta0 + beta1, long end to beta0
    assert bonds.svensson_spot(p, 1e-9) == pytest.approx(3.0, abs=1e-6)
    assert bonds.svensson_spot(p, 1000.0) == pytest.approx(2.0, abs=1e-2)


def test_spec_validation_and_identifiers():
    spec = BondSpec("IT", 0.035, date(2034, 3, 1), date(2024, 3, 1), 2)
    assert spec.ticker == "IT-3.50-20340301"
    assert spec.display_name == "BTP 3,50% 03/2034 (stima)"
    assert spec.is_government and spec.country == "IT"
    assert BondSpec("CORP", 0.04, date(2030, 1, 1), date(2020, 1, 1), 1, isin="xs123").ticker == (
        "XS123"
    )
    with pytest.raises(ValueError):
        BondSpec("IT", 0.03, date(2020, 1, 1), date(2021, 1, 1))
    with pytest.raises(ValueError):
        BondSpec("XX", 0.03, date(2030, 1, 1), date(2020, 1, 1))
    with pytest.raises(ValueError):
        BondSpec("IT", 0.03, date(2030, 1, 1), date(2020, 1, 1), frequency=4)


def test_cash_flows_regular_schedule():
    spec = BondSpec("DE", 0.02, date(2030, 6, 15), date(2027, 6, 15), 2)
    flows = spec.cash_flows()
    assert len(flows) == 6
    assert flows.index[0] == pd.Timestamp("2027-12-15")
    assert flows.iloc[:-1].tolist() == [1.0] * 5
    assert flows.iloc[-1] == pytest.approx(101.0)


def test_value_bond_flat_curve_closed_form():
    curve = flat_curve(3.0)
    spec = BondSpec("EA", 0.03, date(2031, 12, 1), date(2021, 12, 1), 1)
    val = bonds.value_bond(spec, curve)
    day = pd.Timestamp("2024-06-03")
    flows = spec.cash_flows()
    flows = flows[flows.index > day]
    t = (flows.index - day).days.to_numpy() / bonds.DAYS_PER_YEAR
    expected = float((flows.to_numpy() * np.exp(-0.03 * t)).sum())
    assert val.dirty.loc[day] == pytest.approx(expected, rel=1e-10)
    assert val.dirty.index[0] == pd.Timestamp("2021-12-01")
    # coupons are paid once a year and booked on the first pricing day on/after the date
    assert len(val.coupons_paid) == 5 and val.coupons_paid.iloc[0] == pytest.approx(3.0)


def test_total_return_on_flat_curve_grows_at_the_curve_rate():
    curve = flat_curve(3.0)
    spec = BondSpec("EA", 0.05, date(2035, 1, 1), date(2012, 1, 2), 2)
    val = bonds.value_bond(spec, curve)
    tr = val.total_return
    years = (tr.index[-1] - tr.index[0]).days / bonds.DAYS_PER_YEAR
    growth = np.log(tr.iloc[-1] / tr.iloc[0]) / years
    assert growth == pytest.approx(0.03, abs=2e-4)  # continuous 3%, coupons reinvested


def test_yield_and_duration_consistent_with_price():
    curve = flat_curve(3.0)
    spec = BondSpec("EA", 0.03, date(2036, 12, 1), date(2016, 12, 1), 1)
    info = bonds.describe(bonds.value_bond(spec, curve))
    assert info["ytm"] == pytest.approx(np.expm1(0.03), abs=1e-6)
    assert 7.0 < info["duration"] < 9.5
    assert info["years_to_maturity"] == pytest.approx(9.96, abs=0.01)


def test_country_spread_adds_to_discount_rate():
    # country 10y yield with annual compounding equal to exp(4%) - 1 -> 1 pp over a 3% curve
    curve = flat_curve(3.0, {"IT": 100 * np.expm1(0.04)})
    idx = pd.DatetimeIndex(curve.params.index[:50])
    spread = bonds.country_spread(curve, "IT", idx)
    assert np.allclose(spread.to_numpy(), 1.0, atol=1e-9)
    assert np.allclose(bonds.country_spread(curve, None, idx).to_numpy(), 0.0)
    with pytest.raises(ValueError):
        bonds.country_spread(curve, "FR", idx)
    it = bonds.value_bond(BondSpec("IT", 0.03, date(2030, 1, 1), date(2020, 1, 1), 1), curve)
    ea = bonds.value_bond(BondSpec("EA", 0.03, date(2030, 1, 1), date(2020, 1, 1), 1), curve)
    assert (it.dirty < ea.dirty).all()


def test_extra_spread_lowers_price():
    curve = flat_curve(3.0)
    base = BondSpec("CORP", 0.04, date(2032, 1, 1), date(2022, 1, 1), 1)
    wide = BondSpec("CORP", 0.04, date(2032, 1, 1), date(2022, 1, 1), 1, extra_spread_bps=150)
    assert not base.is_government
    assert (bonds.value_bond(wide, curve).dirty < bonds.value_bond(base, curve).dirty).all()


def test_matured_bond_is_rejected():
    with pytest.raises(ValueError, match="scade"):
        bonds.value_bond(BondSpec("IT", 0.03, date(2026, 1, 1), date(2016, 1, 1)), flat_curve())


def test_price_history_and_builder_rows():
    curve = flat_curve(3.0, {"IT": 100 * np.expm1(0.035)})
    spec = BondSpec("IT", 0.04, date(2033, 4, 1), date(2015, 4, 1), 2)
    hist = bonds.to_price_history(bonds.value_bond(spec, curve))
    assert hist.currency == "EUR" and hist.ticker == spec.ticker
    assert len(hist.dividends) > 0
    yields = universe.dividend_yields(hist.close, hist.dividends)
    assert yields.between(0.015, 0.025).all()  # 2% semi-annual coupon on a price near par

    row = builder.bond_to_row(spec, 0.25)
    assert builder.is_bond_row(row)
    inst = builder.row_to_instrument(row)
    assert inst.kind == "bond" and inst.govt_bond_share == 1.0
    assert inst.gain_tax_rate == pytest.approx(0.125) and inst.tax_rule.offsets_losses
    assert builder.rows_to_bonds([row]) == {spec.ticker: spec}
    # a non-bond row edited to "bond" falls back to ETF
    stock = builder.instrument_to_row(universe.suggest_instrument("ENI.MI", "Eni", "EQUITY"))
    stock[builder.COL_KIND] = universe.KINDS["bond"]
    assert builder.row_to_instrument(stock).kind == "etf"


def test_snapshot_is_committed_and_loads():
    curve = bonds.load_curve()
    assert curve is not None
    assert curve.start <= pd.Timestamp("2004-09-30")
    assert set(curve.country_10y.columns) >= {"IT", "DE", "FR", "ES"}
    assert list(curve.params.columns) == list(bonds.SVENSSON_PARAMS)
