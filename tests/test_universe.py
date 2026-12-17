"""Tests of the free instrument universe: heuristics, tax treatment, currency and dividends."""

from __future__ import annotations

import pandas as pd
import pytest

from cpb import config, taxes
from cpb import universe as u


@pytest.mark.parametrize(
    ("quote_type", "name", "kind"),
    [
        ("EQUITY", "Eni S.p.A.", "stock"),
        ("ETF", "Invesco Physical Gold ETC", "etc"),
        ("ETF", "Vanguard FTSE All-World UCITS ETF USD Accumulation", "etf"),
        ("EQUITY", "WisdomTree Physical Silver", "etc"),
    ],
)
def test_guess_kind(quote_type: str, name: str, kind: str) -> None:
    assert u.guess_kind(quote_type, name) == kind


@pytest.mark.parametrize(
    ("kind", "name", "category"),
    [
        ("stock", "Intesa Sanpaolo", "Azionario"),
        ("etc", "Invesco Physical Gold ETC", "Alternativi"),
        ("etf", "iShares Core € Govt Bond UCITS ETF", "Obbligazionario"),
        ("etf", "iShares Core € Corp Bond UCITS ETF", "Obbligazionario"),
        ("etf", "Xtrackers II EUR Overnight Rate Swap UCITS ETF", "Monetario"),
        ("etf", "iShares Core MSCI World UCITS ETF", "Azionario"),
    ],
)
def test_guess_category(kind: str, name: str, category: str) -> None:
    assert u.guess_category(kind, name) == category


def test_guess_govt_share_and_withholding() -> None:
    assert u.guess_govt_share("Obbligazionario", "iShares Core € Govt Bond") == 1.0
    assert u.guess_govt_share("Obbligazionario", "iShares Core € Corp Bond") == 0.0
    assert u.guess_govt_share("Azionario", "Government Pension Fund ETF") == 0.0
    assert u.default_withholding("stock", "NMS", "USD") == pytest.approx(0.15)
    assert u.default_withholding("stock", "MIL", "EUR") == 0.0
    assert u.default_withholding("etf", "PCX", "USD") == 0.0


def test_suggest_instrument_uppercases_and_fills_defaults() -> None:
    inst = u.suggest_instrument(" aapl ", "Apple Inc.", "EQUITY", "USD", "NMS")
    assert inst.ticker == "AAPL"
    assert (inst.kind, inst.category, inst.currency) == ("stock", "Azionario", "USD")
    assert inst.foreign_withholding == pytest.approx(0.15)
    assert inst.is_foreign_currency


def test_tax_rates_and_rules() -> None:
    stock = u.CustomInstrument("AAPL", "Apple", "stock", "Azionario", "USD", "NMS", 0.0, 0.15)
    assert stock.gain_tax_rate == pytest.approx(0.26)
    assert stock.income_tax_rate == pytest.approx(0.15 + 0.85 * 0.26)
    assert stock.tax_rule == taxes.TaxRule(0.26, True)

    govt = u.CustomInstrument("SEGA.MI", "Govt", "etf", "Obbligazionario", govt_bond_share=1.0)
    assert govt.gain_tax_rate == pytest.approx(0.125)
    assert govt.income_tax_rate == pytest.approx(0.125)
    assert govt.tax_rule.offsets_losses is False

    half = u.CustomInstrument("AGG", "Aggregate", "etf", "Obbligazionario", govt_bond_share=0.5)
    assert half.gain_tax_rate == pytest.approx(0.5 * 0.125 + 0.5 * 0.26)

    gold = u.CustomInstrument("SGLD.MI", "Gold", "etc", "Alternativi")
    assert gold.tax_rule.offsets_losses is True


@pytest.mark.parametrize(
    "kwargs",
    [
        {"ticker": " "},
        {"kind": "future"},
        {"category": "Immobiliare"},
        {"govt_bond_share": 1.5},
        {"foreign_withholding": -0.1},
    ],
)
def test_invalid_instruments_raise(kwargs: dict) -> None:
    base = {"ticker": "X", "name": "X", "kind": "stock", "category": "Azionario"}
    with pytest.raises(ValueError):
        u.CustomInstrument(**{**base, **kwargs})


def test_model_instruments_match_config() -> None:
    insts = u.model_instruments()
    assert set(insts) == {i.ticker for i in config.INSTRUMENTS.values()}
    assert insts["SEGA.MI"].govt_bond_share == 1.0
    assert insts["SGLD.MI"].kind == "etc"
    for profile in config.PROFILES:
        weights = u.model_weights_by_ticker(profile)
        assert sum(weights.values()) == pytest.approx(1.0)
        assert all(w > 0 for w in weights.values())


def test_parse_search_quotes_keeps_stocks_and_etfs() -> None:
    quotes = [
        {"symbol": "ISP.MI", "quoteType": "EQUITY", "longname": "Intesa", "exchange": "MIL"},
        {"symbol": "SAAPL=F", "quoteType": "FUTURE", "shortname": "Apple future"},
        {"symbol": "VWCE.DE", "quoteType": "ETF", "shortname": "Vanguard", "exchDisp": "XETRA"},
        {"symbol": "", "quoteType": "ETF"},
    ]
    hits = u.parse_search_quotes(quotes)
    assert [h.symbol for h in hits] == ["ISP.MI", "VWCE.DE"]
    assert hits[0].exchange_name == "MIL"
    assert "Azione" in hits[0].label and "ETF/ETC" in hits[1].label


def test_currency_unit_and_fx_ticker() -> None:
    assert u.currency_unit("GBp") == ("GBP", 0.01)
    assert u.currency_unit("usd") == ("USD", 1.0)
    assert u.fx_ticker("usd") == "EURUSD=X"


def test_to_eur_divides_by_rate_and_carries_it_over_holidays() -> None:
    dates = pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04"])
    prices = pd.Series([110.0, 121.0, 132.0], index=dates)
    fx = pd.Series([1.10, 1.21], index=dates[:2])  # no rate on the last day
    eur = u.to_eur(prices, fx)
    assert eur.tolist() == pytest.approx([100.0, 100.0, 132.0 / 1.21])
    assert u.to_eur(prices, None).equals(prices)
    pence = u.to_eur(pd.Series([500.0], index=dates[:1]), pd.Series([0.8], index=dates[:1]), 0.01)
    assert pence.iloc[0] == pytest.approx(5.0 / 0.8)


def test_to_eur_drops_prices_without_a_recent_rate() -> None:
    dates = pd.bdate_range("2024-01-01", periods=10)
    prices = pd.Series(100.0, index=dates)
    fx = pd.Series([1.0], index=dates[:1])
    assert len(u.to_eur(prices, fx, max_ffill=2)) == 3


def test_dividend_yields_use_previous_close() -> None:
    dates = pd.bdate_range("2024-01-01", periods=4)
    close = pd.Series([100.0, 100.0, 98.0, 99.0], index=dates)
    dividends = pd.Series([2.0], index=[dates[2]])
    y = u.dividend_yields(close, dividends)
    assert y.to_dict() == {dates[2]: pytest.approx(0.02)}
    assert u.dividend_yields(close, pd.Series(dtype=float)).empty
    # a dividend before the first price cannot be measured
    early = pd.Series([1.0], index=[pd.Timestamp("2023-12-01")])
    assert u.dividend_yields(close, early).empty


def test_yields_on_index_moves_to_next_common_date() -> None:
    index = pd.to_datetime(["2024-01-02", "2024-01-04", "2024-01-05"])
    yields = pd.DataFrame(
        {"A": [0.01, 0.02, 0.03]},
        index=pd.to_datetime(["2024-01-03", "2024-01-04", "2024-01-08"]),
    )
    out = u.yields_on_index(yields, pd.DatetimeIndex(index))
    assert out["A"].tolist() == pytest.approx([0.0, 0.03, 0.0])  # 3 Jan -> 4 Jan, 8 Jan lost


def _history(ticker: str, currency: str) -> u.PriceHistory:
    dates = pd.bdate_range("2024-01-01", periods=5)
    close = pd.Series([10.0, 10.0, 10.0, 10.0, 10.0], index=dates)
    return u.PriceHistory(
        ticker=ticker,
        adj_close=close,
        close=close,
        dividends=pd.Series([0.5], index=[dates[3]]),
        currency=currency,
    )


def test_assemble_eur_converts_and_collects_yields() -> None:
    hist = {"A": _history("A", "EUR"), "B": _history("B", "GBp")}
    assert u.required_fx(hist) == {"GBP"}
    with pytest.raises(u.DownloadError):
        u.assemble_eur(hist, {})
    rate = pd.Series(0.5, index=pd.bdate_range("2023-12-01", "2024-02-01"))
    euro = u.assemble_eur(hist, {"GBP": rate})
    assert euro.prices["A"].iloc[0] == pytest.approx(10.0)
    assert euro.prices["B"].iloc[0] == pytest.approx(10.0 * 0.01 / 0.5)
    assert euro.currencies == {"A": "EUR", "B": "GBP"}
    assert euro.yields.loc[pd.Timestamp("2024-01-04"), "A"] == pytest.approx(0.05)
    assert any("GBp" in n for n in euro.notes)


def test_with_currency_normalises_subunits() -> None:
    inst = u.CustomInstrument("BP.L", "BP", "stock", "Azionario")
    assert u.with_currency(inst, "GBp").currency == "GBP"
