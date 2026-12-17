"""Tests of the custom-portfolio builder: inputs, data assembly, backtest and comparison."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from cpb import builder as b
from cpb import config, taxes
from cpb import universe as u
from cpb.backtest import BacktestConfig, contribution_table, run_backtest
from tests.fake_market import fake_fx, fake_history

ENI = u.CustomInstrument("ENI.MI", "Eni", "stock", "Azionario", "EUR", "MIL")
AAPL = u.CustomInstrument("AAPL", "Apple", "stock", "Azionario", "USD", "NMS", 0.0, 0.15)
WORLD = u.CustomInstrument("SWDA.MI", "World", "etf", "Azionario")
GOVT = u.CustomInstrument("SEGA.MI", "Govt", "etf", "Obbligazionario", govt_bond_share=1.0)
INSTRUMENTS = {i.ticker: i for i in (ENI, AAPL, WORLD, GOVT)}
WEIGHTS = {"ENI.MI": 0.10, "AAPL": 0.10, "SWDA.MI": 0.30, "SEGA.MI": 0.50}


def _euro(tickers: list[str]) -> u.EuroPrices:
    fetched = b.fetch_euro_prices(tickers, fake_history, fake_fx)
    assert fetched.euro is not None, fetched.errors
    return fetched.euro


@pytest.fixture(scope="module")
def euro() -> u.EuroPrices:
    model = list(u.model_weights_by_ticker("Bilanciato"))
    return _euro([*WEIGHTS, *model, "NEWCO.MI"])


def _identity_gap(res) -> float:  # type: ignore[no-untyped-def]
    explained = (
        res.total_invested
        + res.pnl_by_asset.sum()
        - res.total_costs
        - res.total_fees
        - res.total_taxes
        - res.total_stamp_duty
        - res.total_income_taxes
    )
    return float(res.final_value - explained)


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------
def test_validate_and_normalize_weights() -> None:
    assert b.validate_weights(WEIGHTS) == []
    assert b.validate_weights({}) != []
    assert any("negativi" in p for p in b.validate_weights({"A": 1.2, "B": -0.2}))
    assert any("sommano" in p for p in b.validate_weights({"A": 0.5, "B": 0.3}))
    too_many = {f"T{i}": 1 / 25 for i in range(25)}
    assert any("massimo" in p for p in b.validate_weights(too_many))
    assert b.normalize_weights({"A": 2.0, "B": 2.0, "C": -1.0}) == {"A": 0.5, "B": 0.5, "C": 0.0}
    assert b.normalize_weights({"A": 0.0}) == {"A": 0.0}


def test_rows_roundtrip_and_rescaling() -> None:
    rows = [b.instrument_to_row(i, WEIGHTS[t]) for t, i in INSTRUMENTS.items()]
    insts, weights = b.rows_to_portfolio(rows)
    # the exchange is only used to suggest the withholding and is not kept in the table
    assert insts == {t: replace(i, exchange="") for t, i in INSTRUMENTS.items()}
    assert weights == pytest.approx(WEIGHTS)
    assert b.rows_total(rows) == pytest.approx(1.0)

    rows[0][b.COL_WEIGHT] = None  # cleared cell counts as zero
    rows[1][b.COL_WEIGHT] = "abc"
    scaled = b.rescale_rows(rows)
    assert sum(r[b.COL_WEIGHT] for r in scaled) == pytest.approx(100.0, abs=1e-9)
    equal = b.rescale_rows([dict(r) for r in rows[:3]], equal=True)
    assert [r[b.COL_WEIGHT] for r in equal] == pytest.approx([33.34, 33.33, 33.33])
    assert b.rescale_rows([]) == []


def test_model_rows_reproduce_model_weights() -> None:
    rows = b.model_rows("Prudente")
    _, weights = b.rows_to_portfolio(rows)
    assert weights == pytest.approx(u.model_weights_by_ticker("Prudente"))
    assert {r[b.COL_KIND] for r in rows} == {"ETF", "ETC / ETN"}


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def test_fetch_reports_failures_and_downloads_only_needed_fx() -> None:
    calls: list[str] = []

    def fx(iso: str) -> pd.Series:
        calls.append(iso)
        return fake_fx(iso)

    ok = b.fetch_euro_prices(["ENI.MI", "AAPL", "ENI.MI"], fake_history, fx)
    assert ok.euro is not None and calls == ["USD"]
    assert list(ok.euro.prices.columns) == ["ENI.MI", "AAPL"]

    bad = b.fetch_euro_prices(["ENI.MI", "BAD"], fake_history, fx)
    assert bad.euro is None and "BAD" in bad.errors

    def broken_fx(iso: str) -> pd.Series:
        raise u.DownloadError("offline")

    no_fx = b.fetch_euro_prices(["AAPL"], fake_history, broken_fx)
    assert no_fx.euro is None and "EUR/USD" in no_fx.errors


# ---------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------
def test_analyse_with_model_comparison(euro: u.EuroPrices) -> None:
    res = b.analyse(INSTRUMENTS, WEIGHTS, euro, "Bilanciato")
    assert res.model is not None and res.model_name == "Modello Bilanciato"
    assert res.portfolio.values.index.equals(res.model.values.index)
    assert res.rf_note.startswith("rendimento del monetario")
    assert res.weights.sum() == pytest.approx(1.0)
    assert res.instruments["AAPL"].currency == "USD"
    assert any("AAPL" in n and "USD" in n for n in res.notes)
    table = res.metrics_table()
    assert list(table.columns) == ["Metrica", "Il tuo portafoglio", "Modello Bilanciato"]
    assert len(res.instruments_table()) == 4
    assert res.correlation().shape == (4, 4)
    assert res.categories["Obbligazionario"] == pytest.approx(0.5)
    assert abs(_identity_gap(res.portfolio)) < 1e-6


def test_identical_weights_reproduce_the_model(euro: u.EuroPrices) -> None:
    insts = u.model_instruments()
    weights = u.model_weights_by_ticker("Dinamico")
    res = b.analyse(insts, weights, euro, "Dinamico", {"apply_taxes": True})
    assert res.model is not None
    pd.testing.assert_series_equal(res.portfolio.values, res.model.values)
    assert res.suitability.profile == "Dinamico"


def test_without_comparison_uses_full_history_and_zero_rf(euro: u.EuroPrices) -> None:
    insts = {"ENI.MI": ENI, "AAPL": AAPL}
    res = b.analyse(
        insts, {"ENI.MI": 0.5, "AAPL": 0.5}, euro, "Aggressivo", {"compare_model": False}
    )
    assert res.model is None and res.rf == 0.0
    assert list(res.metrics_table().columns) == ["Metrica", "Il tuo portafoglio"]
    assert res.md.start.year == 2012


def test_shortest_history_sets_the_window(euro: u.EuroPrices) -> None:
    newco = u.CustomInstrument("NEWCO.MI", "Newco", "stock", "Azionario")
    insts = {"NEWCO.MI": newco, "SWDA.MI": WORLD}
    res = b.analyse(insts, {"NEWCO.MI": 0.2, "SWDA.MI": 0.8}, euro, "Dinamico")
    assert res.limiting_ticker == "NEWCO.MI"
    assert res.md.start >= pd.Timestamp("2021-01-04")
    assert any(
        r.title == "Storia dei dati" and r.status == "warning" for r in res.suitability.checks
    )


def test_taxes_on_dividends_reconcile(euro: u.EuroPrices) -> None:
    off = b.analyse(INSTRUMENTS, WEIGHTS, euro, "Bilanciato", {"compare_model": False})
    on = b.analyse(
        INSTRUMENTS, WEIGHTS, euro, "Bilanciato", {"compare_model": False, "apply_taxes": True}
    )
    assert off.portfolio.income_taxes is None
    assert on.portfolio.total_income_taxes > 0
    assert on.portfolio.total_stamp_duty > 0
    assert on.portfolio.final_value < off.portfolio.final_value
    assert abs(_identity_gap(on.portfolio)) < 1e-6
    rows = contribution_table(on.portfolio, on.labels)["Voce"].tolist()
    assert "Imposte su dividendi e cedole" in rows
    assert "Apple (AAPL)" in rows
    metrics_rows = on.metrics_table()["Metrica"].tolist()
    assert "Imposte su dividendi e cedole" in metrics_rows


def test_analyse_rejects_bad_inputs(euro: u.EuroPrices) -> None:
    with pytest.raises(ValueError, match="sommano"):
        b.analyse(INSTRUMENTS, {"ENI.MI": 0.5}, euro, "Bilanciato")
    ghost = u.CustomInstrument("GHOST", "Ghost", "stock", "Azionario")
    with pytest.raises(ValueError, match="mancanti"):
        b.analyse({"GHOST": ghost}, {"GHOST": 1.0}, euro, "Bilanciato")


# ---------------------------------------------------------------------------
# Engine extensions used by the builder
# ---------------------------------------------------------------------------
def test_income_tax_drag_is_charged_on_previous_value(two_asset_prices: pd.DataFrame) -> None:
    prices = two_asset_prices
    drag = pd.DataFrame(0.0, index=prices.index, columns=prices.columns)
    day = prices.index[100]
    drag.loc[day, config.EQ_GLOBAL] = 0.005
    weights = pd.Series({config.EQ_GLOBAL: 0.6, config.BOND_GOV: 0.4})
    base = run_backtest(prices, BacktestConfig(weights=weights, rebalancing="none"))
    taxed = run_backtest(
        prices, BacktestConfig(weights=weights, rebalancing="none", income_tax_drag=drag)
    )
    prev_value = base.holdings[config.EQ_GLOBAL].iloc[99]
    assert taxed.total_income_taxes == pytest.approx(0.005 * prev_value)
    assert abs(_identity_gap(taxed)) < 1e-6
    # the drag on the first day is ignored (no position yet)
    drag.iloc[0] = 0.5
    first = run_backtest(
        prices, BacktestConfig(weights=weights, rebalancing="none", income_tax_drag=drag)
    )
    assert first.total_income_taxes == pytest.approx(taxed.total_income_taxes)


def test_custom_ters_apply_to_custom_keys() -> None:
    dates = pd.bdate_range("2020-01-01", "2021-12-31")
    prices = pd.DataFrame({"X": np.full(len(dates), 100.0)}, index=dates)
    cfg = BacktestConfig(
        weights=pd.Series({"X": 1.0}), transaction_cost_bps=0, apply_ter=True, ters={"X": 0.01}
    )
    res = run_backtest(prices, cfg)
    years = (dates[-1] - dates[0]).days / config.DAYS_PER_YEAR
    assert res.final_value == pytest.approx(
        100_000
        * np.prod(
            1
            - 0.01
            / 365.25
            * np.r_[np.diff(dates.to_numpy()).astype("timedelta64[D]").astype(float)]
        )
    )
    assert res.total_fees == pytest.approx(100_000 * 0.01 * years, rel=0.01)
    unknown = run_backtest(prices, BacktestConfig(weights=pd.Series({"X": 1.0}), apply_ter=True))
    assert unknown.total_fees == 0.0


def test_tax_rules_decide_which_gains_absorb_losses() -> None:
    rules = {
        "STOCK": taxes.TaxRule(0.26, True),
        "ETF": taxes.TaxRule(0.26, False),
    }
    ledger = taxes.TaxLedger(rules=rules)
    assert ledger.tax_due({"STOCK": -100.0}, 2020) == 0.0
    assert ledger.tax_due({"ETF": 100.0}, 2021, commit=False) == pytest.approx(26.0)
    assert ledger.tax_due({"STOCK": 100.0}, 2021) == pytest.approx(0.0)
    # keys without a rule keep the asset-class defaults
    assert ledger.rule(config.BOND_GOV).rate == pytest.approx(taxes.GOVT_BOND_RATE)
    assert ledger.rule(config.GOLD).offsets_losses is True


# ---------------------------------------------------------------------------
# Single bonds, goal simulation gate, custom report
# ---------------------------------------------------------------------------
def _bond_portfolio():  # type: ignore[no-untyped-def]
    from datetime import date

    from cpb import bonds
    from tests.fake_market import fake_curve

    curve = fake_curve()
    btp = bonds.BondSpec("IT", 0.04, date(2033, 3, 1), date(2013, 3, 1), 2)
    corp = bonds.BondSpec("CORP", 0.05, date(2030, 6, 1), date(2014, 6, 1), 1, 150.0)
    rows = [
        b.instrument_to_row(WORLD, 0.40),
        b.bond_to_row(btp, 0.35),
        b.bond_to_row(corp, 0.25),
    ]
    return rows, curve, btp, corp


def test_fetch_values_bonds_on_the_curve() -> None:
    from datetime import date

    from cpb import bonds
    from tests.fake_market import fake_curve

    rows, curve, btp, _corp = _bond_portfolio()
    specs = b.rows_to_bonds(rows)
    got = b.fetch_euro_prices(["SWDA.MI", *specs], fake_history, fake_fx, specs, curve)
    assert got.euro is not None and not got.errors
    assert got.euro.currencies[btp.ticker] == "EUR"
    assert (got.euro.yields[btp.ticker] > 0).sum() > 10  # semi-annual coupons
    # no curve, or a bond that matured inside the curve period -> readable errors
    assert btp.ticker in b.fetch_euro_prices([btp.ticker], fake_history, fake_fx, specs).errors
    old = bonds.BondSpec("DE", 0.01, date(2020, 1, 1), date(2010, 1, 1), 1)
    err = b.fetch_euro_prices([old.ticker], fake_history, fake_fx, {old.ticker: old}, fake_curve())
    assert "scade" in err.errors[old.ticker]


def test_analyse_portfolio_with_bonds() -> None:
    rows, curve, btp, corp = _bond_portfolio()
    insts, weights = b.rows_to_portfolio(rows)
    specs = b.rows_to_bonds(rows)
    got = b.fetch_euro_prices(list(weights), fake_history, fake_fx, specs, curve)
    assert got.euro is not None
    params = {"compare_model": False, "apply_taxes": True}
    res = b.analyse(insts, weights, got.euro, "Bilanciato", params, specs, curve)
    assert res.bonds is not None and len(res.bonds) == 2
    assert set(res.bonds["Codice"]) == {btp.ticker, corp.ticker}
    assert any("teorici" in n for n in res.notes)
    assert res.portfolio.total_income_taxes > 0  # coupons taxed when paid
    assert abs(_identity_gap(res.portfolio)) < 1e-6
    # gains: 26% on equity and corporate bond, 12.5% on the BTP
    assert res.gain_tax_rate == pytest.approx(0.40 * 0.26 + 0.35 * 0.125 + 0.25 * 0.26)
    # the corporate bond (25%) is a single issuer above 20%
    check = next(c for c in res.suitability.checks if c.title.startswith("Concentrazione"))
    assert check.status == "fail" and "2030" in check.detail
    assert res.can_simulate_goals and res.goal_months >= b.MIN_GOAL_MONTHS


def test_goal_simulation_needs_five_years(euro: u.EuroPrices) -> None:
    from cpb import analysis

    newco = u.CustomInstrument("NEWCO.MI", "Newco", "stock", "Azionario")
    insts = {**INSTRUMENTS, "NEWCO.MI": newco}
    short = b.analyse(insts, {"NEWCO.MI": 1.0}, euro, "Aggressivo", {"compare_model": False})
    assert short.goal_months < b.MIN_GOAL_MONTHS and not short.can_simulate_goals
    full = b.analyse(INSTRUMENTS, WEIGHTS, euro, "Bilanciato", {"compare_model": False})
    assert full.can_simulate_goals
    goal = analysis.run_goal_analysis(
        full.md, full.weights, {"apply_taxes": True, "n_paths": 500}, tax_rate=0.2
    )
    assert goal.result.config.tax_rate == pytest.approx(0.2)
    no_tax = analysis.goal_config({"apply_taxes": False}, full.weights, tax_rate=0.2)
    assert no_tax.tax_rate == 0.0


def test_custom_report_renders(euro: u.EuroPrices) -> None:
    from cpb import analysis, custom_report

    rows, curve, *_ = _bond_portfolio()
    insts, weights = b.rows_to_portfolio(rows)
    specs = b.rows_to_bonds(rows)
    got = b.fetch_euro_prices(
        [*weights, *u.model_weights_by_ticker("Bilanciato")], fake_history, fake_fx, specs, curve
    )
    assert got.euro is not None
    params = {**b.BUILDER_DEFAULTS, "apply_taxes": True}
    res = b.analyse(insts, weights, got.euro, "Bilanciato", params, specs, curve)
    goal = analysis.run_goal_analysis(res.md, res.weights, {"n_paths": 500})
    with_goal = custom_report.build_custom_report(
        custom_report.default_inputs(res, "Bilanciato", params, goal, "Cliente Prova")
    )
    without = custom_report.build_custom_report(
        custom_report.default_inputs(res, "Bilanciato", params)
    )
    assert with_goal.startswith(b"%PDF") and without.startswith(b"%PDF")
    assert len(with_goal) > len(without)
