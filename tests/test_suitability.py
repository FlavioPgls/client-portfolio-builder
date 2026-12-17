"""Tests of the indicative suitability check of custom portfolios."""

from __future__ import annotations

import pytest

from cpb import suitability as s
from cpb.universe import CustomInstrument

ETF_EQ = CustomInstrument("EQ", "World ETF", "etf", "Azionario")
ETF_BOND = CustomInstrument("BD", "Govt ETF", "etf", "Obbligazionario", govt_bond_share=1.0)
GOLD = CustomInstrument("AU", "Gold ETC", "etc", "Alternativi")
US_ETF = CustomInstrument("US", "S&P 500 ETF", "etf", "Azionario", currency="USD")


def _stocks(n: int) -> dict[str, CustomInstrument]:
    return {
        f"S{i}": CustomInstrument(f"S{i}", f"Stock {i}", "stock", "Azionario") for i in range(n)
    }


def _status(report: s.SuitabilityReport, title: str) -> str:
    return next(c.status for c in report.checks if c.title == title)


def test_balanced_etf_portfolio_is_coherent() -> None:
    insts = {"EQ": ETF_EQ, "BD": ETF_BOND, "AU": GOLD}
    report = s.assess({"EQ": 0.45, "BD": 0.45, "AU": 0.10}, insts, "Bilanciato", 0.08, 12.0)
    assert report.status == "ok"
    assert report.verdict == "Coerente con il profilo Bilanciato"
    assert len(report.table()) == len(report.checks) == 4  # no stock-specific checks


def test_equity_above_profile_maximum_fails() -> None:
    insts = {"EQ": ETF_EQ, "BD": ETF_BOND}
    report = s.assess({"EQ": 0.60, "BD": 0.40}, insts, "Bilanciato", 0.08, 12.0)
    assert _status(report, "Quota azionaria") == "fail"
    assert report.status == "fail"
    assert report.verdict.startswith("Non coerente")


@pytest.mark.parametrize(("vol", "status"), [(0.12, "fail"), (0.03, "warning"), (0.08, "ok")])
def test_volatility_against_profile_band(vol: float, status: str) -> None:
    insts = {"EQ": ETF_EQ, "BD": ETF_BOND}
    report = s.assess({"EQ": 0.4, "BD": 0.6}, insts, "Bilanciato", vol, 12.0)
    assert _status(report, "Volatilità storica") == status


def test_missing_volatility_is_a_warning() -> None:
    report = s.assess({"EQ": 0.4, "BD": 0.6}, {"EQ": ETF_EQ, "BD": ETF_BOND}, "Bilanciato", None, 9)
    assert _status(report, "Volatilità storica") == "warning"


@pytest.mark.parametrize(("weight", "status"), [(0.08, "ok"), (0.15, "warning"), (0.25, "fail")])
def test_single_stock_concentration(weight: float, status: str) -> None:
    insts = {**_stocks(1), "EQ": ETF_EQ, "BD": ETF_BOND}
    w = {"S0": weight, "EQ": 0.0, "BD": 1.0 - weight}
    report = s.assess(w, insts, "Dinamico", 0.10, 12.0)
    assert _status(report, "Concentrazione su singoli titoli") == status


def test_few_stocks_with_large_share_warns_on_diversification() -> None:
    insts = {**_stocks(4), "BD": ETF_BOND}
    w = {f"S{i}": 0.10 for i in range(4)} | {"BD": 0.60}
    report = s.assess(w, insts, "Dinamico", 0.10, 12.0)
    assert _status(report, "Diversificazione azionaria") == "warning"
    many = {**_stocks(12), "BD": ETF_BOND}
    w = {f"S{i}": 0.05 for i in range(12)} | {"BD": 0.40}
    assert _status(s.assess(w, many, "Dinamico", 0.10, 12.0), "Diversificazione azionaria") == "ok"


def test_foreign_currency_share_against_profile_limit() -> None:
    insts = {"US": US_ETF, "BD": ETF_BOND}
    w = {"US": 0.15, "BD": 0.85}
    assert _status(s.assess(w, insts, "Prudente", 0.04, 12.0), "Rischio di cambio") == "warning"
    assert _status(s.assess(w, insts, "Bilanciato", 0.04, 12.0), "Rischio di cambio") == "ok"


def test_short_history_warns() -> None:
    insts = {"EQ": ETF_EQ, "BD": ETF_BOND}
    report = s.assess({"EQ": 0.4, "BD": 0.6}, insts, "Bilanciato", 0.08, 3.2)
    assert _status(report, "Storia dei dati") == "warning"
    assert report.status == "warning"
    assert "attenzioni" in report.verdict


def test_zero_weights_are_ignored_and_unknown_profile_raises() -> None:
    insts = {**_stocks(1), "EQ": ETF_EQ}
    report = s.assess({"S0": 0.0, "EQ": 1.0}, insts, "Aggressivo", 0.14, 12.0)
    assert all(c.title != "Concentrazione su singoli titoli" for c in report.checks)
    with pytest.raises(ValueError):
        s.assess({"EQ": 1.0}, insts, "Speculativo", 0.1, 10.0)


def test_category_shares() -> None:
    insts = {"EQ": ETF_EQ, "BD": ETF_BOND, "AU": GOLD}
    shares = s.category_shares({"EQ": 0.5, "BD": 0.3, "AU": 0.2}, insts)
    assert shares.to_dict() == pytest.approx(
        {"Azionario": 0.5, "Obbligazionario": 0.3, "Alternativi": 0.2, "Monetario": 0.0}
    )
