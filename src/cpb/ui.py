"""Shared Streamlit components: styling, data loading, banners, guards and cached runs."""

from __future__ import annotations

import sys
from typing import Any

import pandas as pd
import streamlit as st

import cpb
from cpb import analysis, config, history, state
from cpb.data import MarketData, load_market_data, snapshot_signature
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
    "builder": "pages/8_Costruisci_Portafoglio.py",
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
    ("builder", "Costruisci il portafoglio", ":material/construction:"),
    ("goals", "Obiettivi e Monte Carlo", ":material/flag:"),
    ("advanced", "Analisi avanzate", ":material/science:"),
    ("report", "Report PDF", ":material/picture_as_pdf:"),
    ("methodology", "Metodologia e limiti", ":material/menu_book:"),
)


def apply_style() -> None:
    """Inject the small CSS layer on top of the Streamlit theme."""
    st.markdown(_CSS, unsafe_allow_html=True)


def reload_if_code_changed() -> None:
    """Import the ``cpb`` package again if its files changed after it was imported.

    Streamlit reads the page scripts from disk at every run but keeps imported modules in
    memory. When a deploy updates the code without restarting the server (Streamlit
    Community Cloud pulls new commits in place), new pages would call old modules. The
    ``cpb`` modules are then dropped from ``sys.modules``, the caches emptied (they may hold
    objects of the old classes) and the page run again, which imports the new code.
    """
    if cpb.code_signature() == cpb.LOADED_CODE:
        return
    for name in [n for n in sys.modules if n == "cpb" or n.startswith("cpb.")]:
        del sys.modules[name]
    st.cache_data.clear()
    st.cache_resource.clear()
    st.rerun()


def setup_page(title: str) -> None:
    """Common set-up, to call first in every page (and in ``app.py``).

    Streamlit's native multipage mode runs each file in ``pages/`` directly (also when a
    visitor opens a deep link), so every page configures itself: fresh code after a deploy,
    page config, CSS, sidebar navigation with Italian labels and icons, demo profile from
    the URL (``?profilo=Bilanciato``) and the status box.
    """
    reload_if_code_changed()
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
HISTORY_MODES: dict[str, str] = {
    "etf": "ETF reali (dal 2014, giornaliera)",
    "extended": "Storia estesa (dal 2000, mensile)",
}


@st.cache_resource(show_spinner="Caricamento dei dati di mercato…", max_entries=4)
def _load_market_data_cached(mode: str, version: str) -> MarketData | None:
    """Market data for a history mode, loaded once per data version (treated as read-only)."""
    if mode == "extended":
        return history.load_extended_market_data(allow_download=False)
    return load_market_data(allow_download=True, allow_synthetic=True)


def data_version() -> str:
    """Signature of the saved data files: changes when the snapshot is refreshed."""
    return snapshot_signature()


def _load_market_data(mode: str) -> MarketData | None:
    """Market data for a history mode, reloaded automatically when the files change."""
    return _load_market_data_cached(mode, data_version())


def extended_available() -> bool:
    """True if the extended history can be built from saved proxies."""
    return _load_market_data("extended") is not None


def market_data() -> MarketData:
    """Market data for the history mode selected in the sidebar (ETF data as fallback)."""
    if state.history_mode() == "extended":
        md = _load_market_data("extended")
        if md is not None:
            return md
        state.set_history_mode("etf")
    md = _load_market_data("etf")
    assert md is not None
    return md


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
    if md.is_extended:
        st.info(
            f"**Storia estesa (dati mensili)**: {fmt_date(md.start)} – {fmt_date(md.end)} "
            f"({fmt_years(md.n_years)}, {len(md.monthly_returns)} mesi). Prima dell'arrivo di "
            "ciascun ETF si usano indici e proxy convertiti in euro (dettagli e qualità della "
            "ricostruzione nella pagina Metodologia): i risultati sono indicativi.",
            icon=":material/history_edu:",
        )
        return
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
        if extended_available():
            keys = list(HISTORY_MODES)

            def _on_change() -> None:
                state.set_history_mode(st.session_state["cpb_history_radio"])

            st.radio(
                "Storia dei dati",
                keys,
                index=keys.index(state.history_mode()),
                format_func=lambda k: HISTORY_MODES[k],
                key="cpb_history_radio",
                on_change=_on_change,
                help=(
                    "La storia estesa include le crisi del 2000-2002, del 2008 e del 2011 usando "
                    "indici e proxy prima degli ETF; è mensile e meno precisa."
                ),
            )
        try:
            md = market_data()
            label = "sintetici ⚠️" if md.is_synthetic else "reali"
            freq = "mensili" if md.frequency == "M" else "giornalieri"
            st.caption(f"Dati {label}, {freq} · {fmt_date(md.start)} – {fmt_date(md.end)}")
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


def _data_key(md: MarketData) -> str:
    return f"{'extended' if md.is_extended else 'etf'}|{md.metadata.updated_at}"


def _data_for_key(data_key: str) -> MarketData:
    md = _load_market_data(data_key.split("|", 1)[0])
    return md if md is not None else market_data()


@st.cache_data(show_spinner=False, max_entries=32)
def _cached_backtests(
    weights_key: tuple[tuple[str, float], ...], params_key: tuple, data_key: str
) -> analysis.BacktestBundle:
    weights = pd.Series(dict(weights_key))
    return analysis.run_backtests(_data_for_key(data_key), weights, dict(params_key))


def backtests(weights: pd.Series, params: dict[str, Any]) -> analysis.BacktestBundle:
    """Cached portfolio + benchmark backtest on the selected history."""
    md = market_data()
    return _cached_backtests(_key(weights), tuple(sorted(params.items())), _data_key(md))


@st.cache_data(show_spinner=False, max_entries=16)
def _cached_rebalancing(
    weights_key: tuple[tuple[str, float], ...], params_key: tuple, data_key: str
) -> pd.DataFrame:
    weights = pd.Series(dict(weights_key))
    return analysis.rebalancing_comparison(_data_for_key(data_key), weights, dict(params_key))


def rebalancing_comparison(weights: pd.Series, params: dict[str, Any]) -> pd.DataFrame:
    """Cached comparison of rebalancing rules."""
    md = market_data()
    return _cached_rebalancing(_key(weights), tuple(sorted(params.items())), _data_key(md))


@st.cache_resource(show_spinner=False, max_entries=8)
def _cached_goal(
    weights_key: tuple[tuple[str, float], ...], params_key: tuple, data_key: str
) -> analysis.GoalAnalysis:
    weights = pd.Series(dict(weights_key))
    return analysis.run_goal_analysis(_data_for_key(data_key), weights, dict(params_key))


def goal_analysis(weights: pd.Series, params: dict[str, Any]) -> analysis.GoalAnalysis:
    """Cached Monte Carlo analysis (results are shared, treat as read-only)."""
    md = market_data()
    return _cached_goal(_key(weights), tuple(sorted(params.items())), _data_key(md))
