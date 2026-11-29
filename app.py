"""Streamlit entry point: home page and navigation."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import streamlit as st

from cpb import client_config, config, state, ui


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
            "testati su dati reali (dal 2000 con la storia estesa) con ribilanciamento, costi, "
            "imposte italiane semplificate e confronto con un benchmark.",
        ),
        (
            ":material/flag: Obiettivi e Monte Carlo",
            "10.000 scenari simulati stimano la probabilità di raggiungere un obiettivo in "
            "euro e quanto si può prelevare in seguito, con versamenti, inflazione e un "
            "margine di prudenza sui rendimenti.",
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
                st.session_state["cpb_flash"] = "Configurazione ripristinata."
                st.rerun()
    flash = st.session_state.pop("cpb_flash", None)
    if flash:
        st.success(flash)

    st.caption(
        f"Progetto dimostrativo realizzato da [{config.AUTHOR}]({config.AUTHOR_LINKEDIN}). "
        "Codice, metodologia e limiti sono documentati nella pagina *Metodologia e limiti*."
    )


ui.setup_page("Home")
home()
