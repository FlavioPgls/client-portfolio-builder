"""AppTest of the "Costruisci il portafoglio" page with fake downloads (no network)."""

from __future__ import annotations

from pathlib import Path

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from cpb import builder, universe
from tests.fake_market import fake_fx, fake_history, fake_search

TIMEOUT = 90
APP = str(Path(__file__).resolve().parents[1] / "app.py")
PAGE = "pages/8_Costruisci_Portafoglio.py"


@pytest.fixture(autouse=True)
def _offline(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(universe, "download_history", lambda t, timeout=0: fake_history(t))
    monkeypatch.setattr(universe, "download_fx", lambda iso, timeout=0: fake_fx(iso))
    monkeypatch.setattr(universe, "search_instruments", fake_search)
    st.cache_data.clear()
    st.cache_resource.clear()


def _page(profile: str | None = "Bilanciato") -> AppTest:
    at = AppTest.from_file(APP, default_timeout=TIMEOUT)
    at.run()
    if profile is not None:
        at.session_state["cpb_profile"] = profile
    at.switch_page(PAGE).run()
    return at


def _button(at: AppTest, label: str):  # type: ignore[no-untyped-def]
    return next(b for b in at.button if b.label == label)


def _no_errors(at: AppTest) -> None:
    assert not at.exception, [e.value for e in at.exception]
    assert not at.error, [e.value for e in at.error]


def _rows(at: AppTest) -> list[dict]:
    return list(at.session_state["cpb_free_rows"])


def test_page_needs_a_profile() -> None:
    at = _page(profile=None)
    _no_errors(at)
    assert any("serve un profilo" in i.value for i in at.info)


def test_empty_portfolio_shows_guidance() -> None:
    at = _page()
    _no_errors(at)
    assert any("Il portafoglio è vuoto" in i.value for i in at.info)


def test_model_start_add_ticker_and_analyse() -> None:
    at = _page()
    _button(at, "Carica il portafoglio modello").click().run()
    _no_errors(at)
    assert len(_rows(at)) == 6

    ticker_box = next(t for t in at.text_input if t.label == "Ticker Yahoo Finance")
    ticker_box.input("aapl")
    _button(at, "Aggiungi").click().run()
    _no_errors(at)
    rows = _rows(at)
    assert rows[-1][builder.COL_TICKER] == "AAPL"
    assert rows[-1][builder.COL_WHT] == pytest.approx(15.0)
    assert any("Aggiunto" in s.value for s in at.success)

    _button(at, "Pesi uguali").click().run()
    assert builder.rows_total(_rows(at)) == pytest.approx(1.0)

    _button(at, "Analizza il portafoglio").click().run()
    _no_errors(at)
    assert any("Risultati" in h.value for h in at.header)
    labels = [m.label for m in at.metric]
    assert "Rendimento annuo (CAGR)" in labels and "Valore finale" in labels
    assert any("coerente con il profilo" in w.value.lower() for w in [*at.warning, *at.success])


def test_search_then_add() -> None:
    at = _page()
    query = next(t for t in at.text_input if t.label == "Nome, ticker o ISIN")
    query.input("eni")
    _button(at, "Cerca").click().run()
    _no_errors(at)
    _button(at, "Aggiungi").click().run()
    _no_errors(at)
    assert _rows(at)[0][builder.COL_TICKER] == "ENI.MI"
    assert _rows(at)[0][builder.COL_KIND] == "Azione"


def test_failed_ticker_is_not_added_and_duplicates_are_refused() -> None:
    at = _page()
    box = next(t for t in at.text_input if t.label == "Ticker Yahoo Finance")
    box.input("BAD")
    _button(at, "Aggiungi").click().run()
    assert any("Strumento non aggiunto" in e.value for e in at.error)
    assert "cpb_free_rows" not in at.session_state or _rows(at) == []

    _button(at, "Carica il portafoglio modello").click().run()
    box = next(t for t in at.text_input if t.label == "Ticker Yahoo Finance")
    box.input("SWDA.MI")
    _button(at, "Aggiungi").click().run()
    assert any("già nel portafoglio" in w.value for w in at.warning)
    assert len(_rows(at)) == 6


def test_invalid_weights_block_the_analysis() -> None:
    at = _page()
    _button(at, "Carica il portafoglio modello").click().run()
    rows = _rows(at)
    rows[0][builder.COL_WEIGHT] = 0.0  # total no longer 100%
    at.session_state["cpb_free_rows"] = rows
    _button(at, "Analizza il portafoglio").click().run()
    assert any("sommano" in e.value for e in at.error)

    _button(at, "Porta a 100%").click().run()
    assert builder.rows_total(_rows(at)) == pytest.approx(1.0)
    _no_errors(at)
    assert any("Risultati" in h.value for h in at.header)  # the analysis reruns by itself


def test_download_error_is_reported() -> None:
    at = _page()
    _button(at, "Carica il portafoglio modello").click().run()
    rows = _rows(at)
    rows.append(
        builder.instrument_to_row(
            universe.CustomInstrument("BAD", "Bad", "stock", "Azionario"), 0.0
        )
    )
    at.session_state["cpb_free_rows"] = rows
    _button(at, "Analizza il portafoglio").click().run()
    # BAD has zero weight: it is not downloaded and the analysis succeeds
    _no_errors(at)
    rows[-1][builder.COL_WEIGHT] = 10.0
    rows[0][builder.COL_WEIGHT] -= 10.0
    at.session_state["cpb_free_rows"] = rows
    at.run()
    assert any("Download non riuscito" in e.value for e in at.error)


def test_clear_empties_the_table() -> None:
    at = _page()
    _button(at, "Carica il portafoglio modello").click().run()
    _button(at, "Svuota").click().run()
    _no_errors(at)
    assert _rows(at) == []


def test_add_bond_analyse_simulate_and_report(monkeypatch: pytest.MonkeyPatch) -> None:
    from cpb import bonds
    from tests.fake_market import fake_curve

    monkeypatch.setattr(bonds, "load_curve", lambda directory=None: fake_curve())
    at = _page()
    coupon = next(n for n in at.number_input if n.label == "Cedola annua (%)")
    coupon.set_value(4.0)
    _button(at, "Aggiungi l'obbligazione").click().run()
    _no_errors(at)
    rows = _rows(at)
    assert builder.is_bond_row(rows[0]) and rows[0][builder.COL_CATEGORY] == "Obbligazionario"
    assert any("Aggiunta BTP 4,00%" in s.value for s in at.success)

    ticker_box = next(t for t in at.text_input if t.label == "Ticker Yahoo Finance")
    ticker_box.input("ENI.MI")
    _button(at, "Aggiungi").click().run()
    _button(at, "Pesi uguali").click().run()
    _button(at, "Analizza il portafoglio").click().run()
    _only_verdict_errors(at)
    assert any("Obbligazioni singole" in m.value for m in at.markdown)

    _button(at, "Simula").click().run()
    _only_verdict_errors(at)
    assert any(m.label == "Probabilità (nominale)" for m in at.metric)

    _button(at, "Prepara il report").click().run()
    _only_verdict_errors(at)
    assert at.get("download_button")


def _only_verdict_errors(at: AppTest) -> None:
    """No exceptions; the only red box allowed is the suitability verdict."""
    assert not at.exception, [e.value for e in at.exception]
    assert all("coerente con il profilo" in e.value.lower() for e in at.error)
