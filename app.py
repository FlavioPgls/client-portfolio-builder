"""Streamlit entry point: home page and navigation."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import streamlit as st

from cpb import client_config, config, state, ui

st.set_page_config(
    page_title=config.APP_NAME,
    page_icon=":material/account_balance:",
    layout="wide",
    initial_sidebar_state="auto",
)


def home() -> None:
    """Landing page: what the app does, where to start, disclaimer."""
    ui.page_header(
        config.APP_NAME,
        "Dal profilo di rischio del cliente al portafoglio modello, al backtest con costi e "
        "alla pianificazione per obiettivi, con i rischi spiegati in modo chiaro.",
    )
    md = ui.market_data()
    ui.data_notice(md)

    cols = st.columns(3, gap="medium")
    boxes = (
        (
            ":material/person_search: Profilo di rischio",
            "Un questionario ispirato alla logica di adeguatezza MiFID misura tolleranza al "
            "rischio e capacità di sostenere perdite, applica vincoli prudenziali e spiega "
            "il risultato.",
        ),
        (
            ":material/pie_chart: Portafoglio e backtest",
            "Cinque portafogli modello di ETF UCITS quotati in euro su Borsa Italiana, "
            "testati su dati reali con ribilanciamento, costi di transazione e confronto con "
            "un benchmark.",
        ),
        (
            ":material/flag: Obiettivi e Monte Carlo",
            "10.000 scenari simulati stimano la probabilità di raggiungere un obiettivo in "
            "euro, con versamenti periodici, inflazione e un margine di prudenza sui "
            "rendimenti.",
        ),
    )
    for col, (title, text) in zip(cols, boxes, strict=True):
        with col, st.container(border=True, height="stretch"):
            st.markdown(f"**{title}**")
            st.write(text)

    st.write("")
    if st.button("Inizia dalla profilazione", type="primary", icon=":material/arrow_forward:"):
        st.switch_page(ui.PAGES["profiling"])

    st.write("")
    ui.disclaimer()

    with st.expander("Riprendi una configurazione salvata (file JSON)"):
        st.write(
            "Carica un file esportato dalla pagina **Report PDF** per ripristinare "
            "questionario, profilo, pesi e parametri."
        )
        uploaded = st.file_uploader("File di configurazione", type=["json"], key="cfg_upload")
        if uploaded is not None:
            cfg, problems = client_config.from_json(uploaded.getvalue().decode("utf-8", "replace"))
            for problem in problems:
                st.warning(problem)
            if cfg is not None and st.button("Ripristina configurazione"):
                state.import_config(cfg)
                st.success("Configurazione ripristinata.")

    st.caption(
        f"Progetto dimostrativo realizzato da [{config.AUTHOR}]({config.AUTHOR_LINKEDIN}). "
        "Codice, metodologia e limiti sono documentati nella pagina *Metodologia e limiti*."
    )


pages = [
    st.Page(home, title="Home", icon=":material/home:", default=True),
    st.Page(ui.PAGES["profiling"], title="Profilazione", icon=":material/person_search:"),
    st.Page(ui.PAGES["portfolio"], title="Portafoglio", icon=":material/pie_chart:"),
    st.Page(ui.PAGES["backtest"], title="Backtest", icon=":material/show_chart:"),
    st.Page(ui.PAGES["goals"], title="Obiettivi e Monte Carlo", icon=":material/flag:"),
    st.Page(ui.PAGES["report"], title="Report PDF", icon=":material/picture_as_pdf:"),
    st.Page(ui.PAGES["methodology"], title="Metodologia e limiti", icon=":material/menu_book:"),
]
if (Path(__file__).resolve().parent / ui.PAGES["advanced"]).exists():
    pages.insert(
        5, st.Page(ui.PAGES["advanced"], title="Analisi avanzate", icon=":material/science:")
    )

# Shareable demo links: ?profilo=Bilanciato pre-selects a model profile for a new session.
demo_profile = st.query_params.get("profilo")
if demo_profile in config.PROFILES and state.profile() is None:
    state.set_profile(demo_profile)

navigation = st.navigation(pages)
ui.apply_style()
try:
    navigation.run()
finally:
    # Rendered after the page so that it reflects changes made by the page itself
    # (e.g. a profile just computed); runs also when a page calls st.stop().
    ui.sidebar_status()
