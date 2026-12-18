"""Tests for single bonds valued from the ECB curve (synthetic curves, no network)."""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import pytest

from cpb import bonds, builder, universe
from cpb.bonds import BondSpec, CurveData

IDX = pd.bdate_range("2010-01-04", "2026-12-15")


def svensson_frame(beta0: float, beta1: float = 0.0, tau1: float = 1.0) -> pd.DataFrame:
    """Constant Svensson parameters on business days 2010-2026."""
    return pd.DataFrame(
        {"BETA0": beta0, "BETA1": beta1, "BETA2": 0.0, "BETA3": 0.0, "TAU1": tau1, "TAU2": 5.0},
        index=IDX,
    )


def flat_curve(
    rate_pct: float = 3.0,
    country_pct: dict[str, float] | None = None,
    aaa: pd.DataFrame | None = None,
    average: pd.DataFrame | None = None,
) -> CurveData:
    """Euro-area curve (flat at ``rate_pct`` unless ``average`` is given), optional AAA curve.

    Without ``aaa`` the bonds are valued with the earlier flat-spread model.
    """
    months = pd.date_range("2010-01-01", "2026-12-01", freq="MS")
    country = pd.DataFrame(
        {c: v for c, v in (country_pct or {}).items()}, index=months, dtype=float
    )
    return CurveData(
        params=svensson_frame(rate_pct) if average is None else average,
        country_10y=country,
        updated_at="2026-12-16",
        aaa_params=aaa,
    )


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
        BondSpec("IT", 0.03, date(2030, 1, 1), date(2020, 1, 1), frequency=12)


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


# ---------------------------------------------------------------------------
# Country spread by maturity (AAA curve)
# ---------------------------------------------------------------------------
def test_flat_curves_give_the_country_yield_at_every_maturity():
    # average 3%, AAA 2.5% (gap 0.5 at all maturities): the shape factor is 1, so the
    # Italian curve is flat at the published yield (continuous)
    it_yield = 100 * np.expm1(0.04)
    curve = flat_curve(3.0, {"IT": it_yield}, aaa=svensson_frame(2.5))
    day = pd.Timestamp("2020-06-01")
    t = np.array([[0.5, 2.0, 10.0, 30.0]])
    for issuer, expected in (("IT", 4.0), ("EA", 3.0), ("CORP", 2.5 + 1.2)):
        spec = BondSpec(issuer, 0.03, date(2050, 1, 1), date(2015, 1, 1), extra_spread_bps=0)
        if issuer == "CORP":
            spec = BondSpec(issuer, 0.03, date(2050, 1, 1), date(2015, 1, 1), 1, 120.0)
        z = bonds.issuer_zero_rates(spec, curve, pd.DatetimeIndex([day]), t)
        assert np.allclose(z, expected, atol=1e-9), issuer
    # closed form of the price on the flat 4% Italian curve
    spec = BondSpec("IT", 0.03, date(2031, 12, 1), date(2021, 12, 1), 1)
    val = bonds.value_bond(spec, curve)
    day = pd.Timestamp("2024-06-03")
    flows = spec.cash_flows()[lambda f: f.index > day]
    tt = (flows.index - day).days.to_numpy() / bonds.DAYS_PER_YEAR
    assert val.dirty.loc[day] == pytest.approx(float((flows * np.exp(-0.04 * tt)).sum()))
    assert val.spread_bps == pytest.approx(150.0)


def test_spread_grows_with_maturity_for_risky_issuers_only():
    # average curve 2% at the short end rising to 3%; AAA flat at 2%: the euro-area risk
    # premium is near zero for short maturities and 1 point for long ones
    aaa = svensson_frame(2.0)
    average = svensson_frame(3.0, beta1=-1.0, tau1=3.0)
    curve = flat_curve(
        average=average,
        aaa=aaa,
        country_pct={
            "IT": 100 * np.expm1(0.045),  # well above AAA: spread follows the gap
            "DE": 100 * np.expm1(0.019),  # below AAA: constant spread
        },
    )
    day = pd.DatetimeIndex([pd.Timestamp("2020-06-01")])
    t = np.array([[1.0, 2.0, 5.0, 10.0, 20.0]])
    btp = BondSpec("IT", 0.03, date(2050, 1, 1), date(2015, 1, 1))
    spread_it = bonds.issuer_zero_rates(btp, curve, day, t)[0] - 2.0
    assert np.all(np.diff(spread_it) > 0)
    assert spread_it[0] < 0.5 * spread_it[3]
    bund = BondSpec("DE", 0.03, date(2050, 1, 1), date(2015, 1, 1))
    spread_de = bonds.issuer_zero_rates(bund, curve, day, t)[0] - 2.0
    assert np.allclose(spread_de, spread_de[0]) and spread_de[0] == pytest.approx(-0.1, abs=0.01)
    # a short BTP pays a smaller spread than a long one
    short = bonds.value_bond(BondSpec("IT", 0.03, date(2028, 1, 1), date(2018, 1, 1)), curve)
    long = bonds.value_bond(BondSpec("IT", 0.03, date(2045, 1, 1), date(2018, 1, 1)), curve)
    assert 0 < short.spread_bps < long.spread_bps


def test_tiny_gap_falls_back_to_a_flat_spread():
    # gap of 0.01 points (as in 2005-2007): too small to read its shape
    aaa = svensson_frame(2.0)
    average = svensson_frame(2.01, beta1=-0.01, tau1=3.0)
    curve = flat_curve(average=average, aaa=aaa, country_pct={"IT": 100 * np.expm1(0.025)})
    spread = (
        bonds.issuer_zero_rates(
            BondSpec("IT", 0.03, date(2050, 1, 1), date(2015, 1, 1)),
            curve,
            pd.DatetimeIndex([pd.Timestamp("2020-06-01")]),
            np.array([[1.0, 10.0, 30.0]]),
        )[0]
        - 2.0
    )
    assert np.ptp(spread) < 0.05 and spread[1] == pytest.approx(0.5, abs=0.01)


# ---------------------------------------------------------------------------
# Market conventions
# ---------------------------------------------------------------------------
def test_short_first_coupon_is_paid_pro_rata():
    spec = BondSpec("IT", 0.025, date(2028, 12, 1), date(2025, 10, 20), 2)
    flows = spec.cash_flows()
    first = 1.25 * (date(2025, 12, 1) - date(2025, 10, 20)).days / 183
    assert flows.index[0] == pd.Timestamp("2025-12-01")
    assert flows.iloc[0] == pytest.approx(first)
    assert flows.iloc[1] == pytest.approx(1.25)
    assert spec.regular_dates()[0] == date(2025, 6, 1)


def test_quarterly_coupons():
    spec = BondSpec("IT", 0.036, date(2030, 8, 1), date(2025, 8, 1), 4)
    flows = spec.cash_flows()
    assert len(flows) == 20 and flows.iloc[0] == pytest.approx(0.9)
    assert flows.index[:2].tolist() == [pd.Timestamp("2025-11-01"), pd.Timestamp("2026-02-01")]
    assert bonds.FREQUENCIES[4] == "Trimestrale"


def test_accrued_interest_act_act_and_clean_price():
    spec = BondSpec("IT", 0.04, date(2032, 7, 1), date(2020, 1, 1), 2)
    on = pd.DatetimeIndex(["2030-01-01", "2030-03-31", "2030-06-30", "2030-07-01", "2019-06-01"])
    accrued = spec.accrued_interest(on)
    assert accrued[0] == 0.0  # coupon date
    assert accrued[1] == pytest.approx(2.0 * 89 / 181)
    assert accrued[2] == pytest.approx(2.0 * 180 / 181)
    assert accrued[3] == 0.0 and accrued[4] == 0.0  # coupon date, before issue
    # first period: interest accrues from the issue date
    late = BondSpec("IT", 0.04, date(2032, 7, 1), date(2025, 3, 1), 2)
    assert late.accrued_interest(pd.DatetimeIndex(["2025-04-01"]))[0] == pytest.approx(
        2.0 * 31 / 181  # period 01/01-01/07, accrual from 01/03
    )
    curve = flat_curve(3.0, {"IT": 3.5}, aaa=svensson_frame(2.8))
    val = bonds.value_bond(spec, curve)
    assert np.allclose(val.dirty - val.clean, spec.accrued_interest(val.dirty.index))
    info = bonds.describe(val)
    assert info["accrued"] == pytest.approx(info["price"] - info["clean"])


def test_net_yield_applies_italian_taxes():
    on = pd.Timestamp("2026-03-01")  # coupon date of annual bonds: no accrued interest
    btp = BondSpec("IT", 0.04, date(2036, 3, 1), date(2016, 3, 1), 1)
    corp = BondSpec("CORP", 0.04, date(2036, 3, 1), date(2016, 3, 1), 1, 100.0)
    # at par the net yield is the net coupon
    # (times in years of 365.25 days: a coupon year is not exactly 1)
    par = pytest.approx
    assert bonds.net_yield_to_maturity(btp, 100.0, 100.0, on) == par(0.04 * 0.875, abs=1e-4)
    assert bonds.net_yield_to_maturity(corp, 100.0, 100.0, on) == par(0.04 * 0.74, abs=1e-4)
    assert btp.tax_rate == 0.125 and corp.tax_rate == 0.26
    # below par the gain at maturity is taxed too
    gross = bonds.yield_to_maturity(btp, 90.0, on)
    net = bonds.net_yield_to_maturity(btp, 90.0, 90.0, on)
    no_gain_tax = 0.875 * gross  # rough lower bound of the tax effect
    assert net < no_gain_tax + 0.002 and net < gross
    # the accrued interest paid to the seller is not taxed again
    mid = pd.Timestamp("2026-09-01")
    accrued = float(btp.accrued_interest(pd.DatetimeIndex([mid]))[0])
    assert accrued > 1.9
    # (taxing it again would cut the yield by about 0.25 points)
    got = bonds.net_yield_to_maturity(btp, 100.0 + accrued, 100.0, mid)
    assert got == pytest.approx(0.04 * 0.875, abs=3e-4)


def test_snapshot_is_committed_and_loads():
    curve = bonds.load_curve()
    assert curve is not None
    assert curve.start <= pd.Timestamp("2004-09-30")
    assert set(curve.country_10y.columns) >= {"IT", "DE", "FR", "ES"}
    assert list(curve.params.columns) == list(bonds.SVENSSON_PARAMS)
    assert curve.has_aaa and list(curve.aaa_params.columns) == list(bonds.SVENSSON_PARAMS)
    # the Italian 10-year spread over the AAA curve has always been positive
    btp = BondSpec("IT", 0.03, (curve.end + pd.DateOffset(years=10)).date(), date(2004, 1, 1))
    assert bonds.value_bond(btp, curve).spread_bps > 0


def test_old_snapshot_without_aaa_uses_flat_spreads(tmp_path):
    curve = bonds.load_curve()
    assert curve is not None
    bonds.save_curve(curve, tmp_path)
    (tmp_path / bonds.AAA_FILE).unlink()
    old = bonds.load_curve(tmp_path)
    assert old is not None and not old.has_aaa
    spec = BondSpec("IT", 0.03, date(2034, 3, 1), date(2019, 3, 1))
    info = bonds.describe(bonds.value_bond(spec, old))
    assert np.isnan(info["spread_bps"]) and 50 < info["price"] < 150
