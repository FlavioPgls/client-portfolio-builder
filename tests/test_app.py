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
