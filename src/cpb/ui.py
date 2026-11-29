"""Shared Streamlit components: styling, data loading, banners, guards and cached runs."""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

from cpb import analysis, config, state
from cpb.data import MarketData, load_market_data
from cpb.formatting import fmt_date, fmt_years

PAGES = {
    "home": "app.py",
    "profiling": "pages/1_Profilazione.py",
    "portfolio": "pages/2_Portafoglio.py",
    "backtest": "pages/3_Backtest.py",
    "goals": "pages/4_Obiettivi_MonteCarlo.py",
    "report": "pages/5_Report_PDF.py",
    "methodology": "pages/6_Metodologia_e_Limiti.py",
    "advanced": "pages/7_Analisi_Avanzate.py",
}

_CSS = """
<style>
h1, h2, h3 { color: #1F3A5F; letter-spacing: -0.01em; }
.block-container { max-width: 1180px; padding-top: 2.2rem; padding-bottom: 3rem; }
[data-testid="stMetricValue"] { font-size: 1.55rem; }
[data-testid="stMetricLabel"] p { color: #52514e; }
.cpb-subtitle { color: #52514e; font-size: 1.08rem; margin-top: -0.6rem; margin-bottom: 1.2rem; }
.cpb-profile { font-size: 2.1rem; font-weight: 700; color: #1F3A5F; line-height: 1.1; }
.cpb-muted { color: #6b6a66; font-size: 0.9rem; }
@media (max-width: 640px) {
  .block-container { padding-left: 1rem; padding-right: 1rem; }
  [data-testid="stMetricValue"] { font-size: 1.25rem; }
}
</style>
"""


NAV_ITEMS: tuple[tuple[str, str, str], ...] = (
    ("home", "Home", ":material/home:"),
    ("profiling", "Profilazione", ":material/person_search:"),
    ("portfolio", "Portafoglio", ":material/pie_chart:"),
    ("backtest", "Backtest", ":material/show_chart:"),
    ("goals", "Obiettivi e Monte Carlo", ":material/flag:"),
    ("advanced", "Analisi avanzate", ":material/science:"),
    ("report", "Report PDF", ":material/picture_as_pdf:"),
    ("methodology", "Metodologia e limiti", ":material/menu_book:"),
)


def apply_style() -> None:
    """Inject the small CSS layer on top of the Streamlit theme."""
    st.markdown(_CSS, unsafe_allow_html=True)


def setup_page(title: str) -> None:
    """Common set-up, to call first in every page (and in ``app.py``).

    Streamlit's native multipage mode runs each file in ``pages/`` directly (also when a
    visitor opens a deep link), so every page configures itself: page config, CSS,
    sidebar navigation with Italian labels and icons, demo profile from the URL
    (``?profilo=Bilanciato``) and the status box.
    """
    st.set_page_config(
        page_title=f"{title} · {config.APP_NAME}" if title != "Home" else config.APP_NAME,
        page_icon=":material/account_balance:",
        layout="wide",
    )
    apply_style()
    demo = st.query_params.get("profilo")
    if demo in config.PROFILES and state.profile() is None:
        state.set_profile(demo)
    with st.sidebar:
        for key, label, icon in NAV_ITEMS:
            st.page_link(PAGES[key], label=label, icon=icon)
        st.divider()
    sidebar_status()


PLOTLY_CONFIG = {
    "displaylogo": False,
    "modeBarButtonsToRemove": ["lasso2d", "select2d", "autoScale2d"],
    "toImageButtonOptions": {"format": "png", "scale": 2},
}


def chart(fig: Any) -> None:
    """Render a Plotly figure full-width with the house style (no Streamlit theme override)."""
    st.plotly_chart(fig, width="stretch", theme=None, config=PLOTLY_CONFIG)


def page_header(title: str, subtitle: str) -> None:
    """Title plus one-line subtitle."""
    st.title(title)
    st.markdown(f'<p class="cpb-subtitle">{subtitle}</p>', unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Caricamento dei dati di mercato…")
def market_data() -> MarketData:
    """Validated market data, loaded once per server process (treated as read-only)."""
    return load_market_data(allow_download=True, allow_synthetic=True)


def source_note(md: MarketData) -> str:
    """Source caption for charts (explicitly flags synthetic data)."""
    return config.SYNTHETIC_SOURCE_NOTE if md.is_synthetic else config.DATA_SOURCE_NOTE


def data_notice(md: MarketData) -> None:
    """Banner on the data in use: a red warning for synthetic data, a caption otherwise."""
    if md.is_synthetic:
        st.error(
            "**Attenzione: l'app sta usando DATI SINTETICI**, generati solo per sviluppo e "
            "test. I numeri mostrati non sono dati di mercato reali. Esegui "
            "`python scripts/refresh_data.py` per scaricare i dati reali.",
            icon=":material/warning:",
        )
        return
    updated = fmt_date(md.metadata.updated_at[:10])
    st.caption(
        f"Dati reali: prezzi rettificati Yahoo Finance (aggiornamento {updated}). "
        f"Periodo analizzato {fmt_date(md.start)} – {fmt_date(md.end)} "
        f"({fmt_years(md.n_years)}, {len(md.monthly_returns)} mesi completi)."
    )


def sidebar_status() -> None:
    """Profile and data status in the sidebar, plus author link."""
    with st.sidebar:
        name = state.profile()
        if name:
            custom = " (pesi personalizzati)" if state.weights_are_custom() else ""
            st.markdown(f"**Profilo attivo:** {name}{custom}")
        else:
            st.markdown("**Profilo attivo:** non ancora definito")
        try:
            md = market_data()
            label = "sintetici ⚠️" if md.is_synthetic else "reali (Yahoo Finance)"
            st.caption(f"Dati: {label} · {fmt_date(md.start)} – {fmt_date(md.end)}")
        except Exception:  # pragma: no cover - shown only if data loading fails
            st.caption("Dati non disponibili")
        st.caption(
            f"Progetto dimostrativo di [{config.AUTHOR}]({config.AUTHOR_LINKEDIN}). "
            "Non costituisce consulenza finanziaria."
        )


def disclaimer(compact: bool = False) -> None:
    """Mandatory legal disclaimer."""
    if compact:
        st.caption(config.DISCLAIMER)
    else:
        st.info(config.DISCLAIMER, icon=":material/info:")


# ---------------------------------------------------------------------------
# Guards
# ---------------------------------------------------------------------------
def require_profile() -> str:
    """Return the active profile or stop the page with a friendly message and links.

    A demo link such as ``/Backtest?profilo=Bilanciato`` activates a model profile for a
    new session (query parameters are read here, inside the page, where they are always
    available).
    """
    name = state.profile()
    if name is None:
        demo = st.query_params.get("profilo")
        if demo in config.PROFILES:
            state.set_profile(demo)
            name = demo
    if name is not None:
        return name
    st.info(
        "Per proseguire serve un profilo di rischio. Compila il questionario oppure, per una "
        "prova rapida, scegli direttamente un profilo.",
        icon=":material/person:",
    )
    st.page_link(PAGES["profiling"], label="Vai alla profilazione", icon=":material/arrow_forward:")
    with st.form("quick_profile"):
        choice = st.selectbox("Profilo dimostrativo", config.PROFILES, index=2)
        if st.form_submit_button("Usa questo profilo"):
            state.set_profile(choice)
            st.rerun()
    st.stop()
    raise RuntimeError("unreachable")  # pragma: no cover


def require_weights() -> pd.Series:
    """Active weights (requires a profile)."""
    require_profile()
    w = state.weights()
    assert w is not None
    return w


# ---------------------------------------------------------------------------
# Cached computations
# ---------------------------------------------------------------------------
def _key(weights: pd.Series) -> tuple[tuple[str, float], ...]:
    return tuple((k, round(float(v), 10)) for k, v in weights.items())


@st.cache_data(show_spinner=False, max_entries=32)
def _cached_backtests(
    weights_key: tuple[tuple[str, float], ...], params_key: tuple, data_version: str
) -> analysis.BacktestBundle:
    del data_version  # only part of the cache key
    weights = pd.Series(dict(weights_key))
    return analysis.run_backtests(market_data(), weights, dict(params_key))


def backtests(weights: pd.Series, params: dict[str, Any]) -> analysis.BacktestBundle:
    """Cached portfolio + benchmark backtest."""
    md = market_data()
    return _cached_backtests(_key(weights), tuple(sorted(params.items())), md.metadata.updated_at)


@st.cache_resource(show_spinner=False, max_entries=8)
def _cached_goal(
    weights_key: tuple[tuple[str, float], ...], params_key: tuple, data_version: str
) -> analysis.GoalAnalysis:
    del data_version
    weights = pd.Series(dict(weights_key))
    return analysis.run_goal_analysis(market_data(), weights, dict(params_key))


def goal_analysis(weights: pd.Series, params: dict[str, Any]) -> analysis.GoalAnalysis:
    """Cached Monte Carlo analysis (results are shared, treat as read-only)."""
    md = market_data()
    return _cached_goal(_key(weights), tuple(sorted(params.items())), md.metadata.updated_at)
