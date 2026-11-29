"""Integration tests: run the Streamlit app with AppTest along the main user flow."""

from __future__ import annotations

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from cpb import config, profiling

TIMEOUT = 60
APP = str(Path(__file__).resolve().parents[1] / "app.py")


def _fresh() -> AppTest:
    at = AppTest.from_file(APP, default_timeout=TIMEOUT)
    at.run()
    return at


def _no_errors(at: AppTest) -> None:
    assert not at.exception, [e.value for e in at.exception]
    assert not at.error, [e.value for e in at.error]


def test_home_renders() -> None:
    at = _fresh()
    _no_errors(at)
    assert any(config.APP_NAME in t.value for t in at.title)
    assert any("non costituisce consulenza" in i.value.lower() for i in at.info)


@pytest.mark.parametrize(
    "page",
    [
        "pages/2_Portafoglio.py",
        "pages/3_Backtest.py",
        "pages/4_Obiettivi_MonteCarlo.py",
    ],
)
def test_pages_without_profile_show_guidance(page: str) -> None:
    at = _fresh()
    at.switch_page(page).run()
    _no_errors(at)
    assert any("serve un profilo" in i.value for i in at.info)


def test_full_flow_profile_to_goals() -> None:
    at = _fresh()
    at.switch_page("pages/1_Profilazione.py").run()
    _no_errors(at)
    # answer every question with the third option (index 2 when available)
    for q in profiling.QUESTIONS:
        radio = at.radio(key=f"q_{q.key}")
        radio.set_value(q.options[min(2, len(q.options) - 1)].label)
    at.button[0].click().run()  # form submit
    _no_errors(at)
    assert at.session_state["cpb_profile"] in config.PROFILES

    at.switch_page("pages/2_Portafoglio.py").run()
    _no_errors(at)
    assert len(at.metric) >= 6

    at.switch_page("pages/3_Backtest.py").run()
    _no_errors(at)
    assert any("passati" in w.value for w in at.warning)
    assert any(m.label == "Valore finale" for m in at.metric)

    at.switch_page("pages/4_Obiettivi_MonteCarlo.py").run()
    _no_errors(at)
    assert any("Probabilità" in m.label for m in at.metric)

    at.switch_page("pages/5_Report_PDF.py").run()
    _no_errors(at)
    at.text_input[0].set_value("Cliente di prova").run()
    generate = next(b for b in at.button if "Genera" in b.label)
    generate.click().run()
    _no_errors(at)
    pdf = at.session_state["cpb_report_pdf"]
    assert pdf.startswith(b"%PDF")

    at.switch_page("pages/6_Metodologia_e_Limiti.py").run()
    _no_errors(at)


def test_demo_query_param_sets_profile() -> None:
    at = AppTest.from_file(APP, default_timeout=TIMEOUT)
    at.query_params["profilo"] = "Dinamico"
    at.run()
    _no_errors(at)
    assert at.session_state["cpb_profile"] == "Dinamico"


def _with_profile(page: str, profile: str = "Bilanciato") -> AppTest:
    at = AppTest.from_file(APP, default_timeout=TIMEOUT)
    at.query_params["profilo"] = profile
    at.run()
    at.switch_page(page).run()
    return at


def test_invalid_weights_are_rejected() -> None:
    at = _with_profile("pages/2_Portafoglio.py")
    _no_errors(at)
    at.number_input(key="w_eq_global").set_value(90.0)
    apply = next(b for b in at.button if b.label == "Applica i pesi")
    apply.click().run()
    assert any("100%" in e.value for e in at.error)
    # weights in use are still the model portfolio
    assert at.session_state["cpb_weights_custom"] is False


def test_valid_custom_weights_trigger_profile_warning() -> None:
    at = _with_profile("pages/2_Portafoglio.py", "Prudente")
    at.number_input(key="w_eq_global").set_value(48.0)  # 8 -> 48: +40
    at.number_input(key="w_bond_gov").set_value(0.0)  # 40 -> 0: -40
    apply = next(b for b in at.button if b.label == "Applica i pesi")
    apply.click().run()
    _no_errors(at)
    assert at.session_state["cpb_weights_custom"] is True
    assert any("quota azionaria" in w.value for w in at.warning)


def _submit_goal(at: AppTest, **values: float) -> AppTest:
    labels = {
        "initial": "Capitale iniziale (€)",
        "monthly": "Versamento mensile (€)",
        "goal": "Obiettivo (€, potere d'acquisto di oggi per la versione reale)",
    }
    for key, value in values.items():
        if key == "horizon":
            at.slider[0].set_value(int(value))
        else:
            next(n for n in at.number_input if n.label == labels[key]).set_value(value)
    next(b for b in at.button if b.label == "Esegui la simulazione").click().run()
    return at


def test_goal_edge_cases() -> None:
    at = _with_profile("pages/4_Obiettivi_MonteCarlo.py")
    _no_errors(at)
    # very short horizon
    _submit_goal(at, horizon=1)
    _no_errors(at)
    assert any("orizzonti molto brevi" in i.value for i in at.info)
    # unreachable goal
    _submit_goal(at, horizon=10, goal=50_000_000.0)
    _no_errors(at)
    assert any("irraggiungibile" in w.value for w in at.warning)
    # zero contribution (PAC = 0) is allowed with an initial capital
    _submit_goal(at, monthly=0.0, goal=60_000.0)
    _no_errors(at)
    # nothing invested at all -> clear message, no crash
    _submit_goal(at, initial=0.0, monthly=0.0)
    assert any("maggiore di zero" in e.value for e in at.error)
    assert not at.exception


def test_backtest_with_pac_and_ter() -> None:
    at = _with_profile("pages/3_Backtest.py", "Aggressivo")
    next(n for n in at.number_input if n.label.startswith("Versamento mensile")).set_value(500.0)
    at.toggle[0].set_value(True)  # subtract TER
    next(b for b in at.button if b.label == "Aggiorna il backtest").click().run()
    _no_errors(at)
    assert at.session_state["cpb_bt_params"]["monthly_contribution"] == 500.0
    assert any("money-weighted" in c.value for c in at.caption)


def test_missing_data_falls_back_to_labelled_synthetic(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import streamlit as st

    from cpb import data

    monkeypatch.setattr(config, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(config, "SAMPLE_DIR", tmp_path / "sample")
    monkeypatch.setattr(
        data, "download_prices", lambda tickers, timeout=0: (None, {"x": "offline"})
    )
    st.cache_resource.clear()
    st.cache_data.clear()
    try:
        at = AppTest.from_file(APP, default_timeout=TIMEOUT)
        at.run()
        assert not at.exception
        assert any("DATI SINTETICI" in e.value for e in at.error)
    finally:
        st.cache_resource.clear()
        st.cache_data.clear()


def test_advanced_page() -> None:
    at = _with_profile("pages/7_Analisi_Avanzate.py", "Moderato")
    _no_errors(at)
    assert any("Limiti dell'ottimizzazione" in w.value for w in at.warning)
    assert len(at.dataframe) >= 4


def test_demo_query_param_on_inner_page() -> None:
    at = AppTest.from_file(APP, default_timeout=TIMEOUT)
    at.run()
    at.query_params["profilo"] = "Prudente"
    at.switch_page("pages/3_Backtest.py").run()
    _no_errors(at)
    assert at.session_state["cpb_profile"] == "Prudente"
    assert any(m.label == "Valore finale" for m in at.metric)


def _extended(page: str, profile: str = "Bilanciato") -> AppTest:
    at = AppTest.from_file(APP, default_timeout=TIMEOUT)
    at.session_state["cpb_history_mode"] = "extended"
    at.query_params["profilo"] = profile
    at.run()
    at.switch_page(page).run()
    return at


def test_backtest_with_bands_taxes_on_extended_history() -> None:
    at = _extended("pages/3_Backtest.py")
    _no_errors(at)
    assert any("Storia estesa" in i.value for i in at.info)
    next(s for s in at.selectbox if s.label == "Ribilanciamento").set_value("bands")
    next(t for t in at.toggle if t.label.startswith("Imposte italiane")).set_value(True)
    next(b for b in at.button if b.label == "Aggiorna il backtest").click().run()
    _no_errors(at)
    params = at.session_state["cpb_bt_params"]
    assert params["rebalancing"] == "bands" and params["apply_taxes"] is True
    assert any("valore netto se liquidato" in i.value for i in at.info)
    assert any("stimate in modo semplificato" in w.value for w in at.warning)


def test_goals_with_decumulation_and_taxes() -> None:
    at = _extended("pages/4_Obiettivi_MonteCarlo.py", "Dinamico")
    _no_errors(at)
    next(t for t in at.toggle if t.label.startswith("Imposte e bollo")).set_value(True)
    next(s for s in at.slider if s.label.startswith("Durata della fase di prelievo")).set_value(25)
    next(n for n in at.number_input if n.label.startswith("Prelievo mensile")).set_value(900.0)
    next(b for b in at.button if b.label == "Esegui la simulazione").click().run()
    _no_errors(at)
    labels = [m.label for m in at.metric]
    assert "Patrimonio sufficiente" in labels
    assert any(lbl.startswith("Prelievo sostenibile") for lbl in labels)


def test_advanced_page_extended_episodes_and_report() -> None:
    at = _extended("pages/7_Analisi_Avanzate.py")
    _no_errors(at)
    tables = [df.value for df in at.dataframe]
    assert any("Episodio" in t.columns and t["Episodio"].str.contains("2007").any() for t in tables)
    at.switch_page("pages/5_Report_PDF.py").run()
    next(b for b in at.button if "Genera" in b.label).click().run()
    _no_errors(at)
    assert at.session_state["cpb_report_pdf"].startswith(b"%PDF")
    at.switch_page("pages/6_Metodologia_e_Limiti.py").run()
    _no_errors(at)
