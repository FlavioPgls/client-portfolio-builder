"""Streamlit page: client PDF report and configuration export."""

from __future__ import annotations

import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import streamlit as st

from cpb import config, state, ui
from cpb.formatting import fmt_date, fmt_eur, fmt_pct
from cpb.report import ReportInputs, build_report

ui.setup_page("Report PDF")
ui.page_header(
    "Report PDF per il cliente",
    "Un documento di 5-6 pagine con profilo, portafoglio, backtest, obiettivi e rischi.",
)
weights = ui.require_weights()
profile = state.profile()
assert profile is not None
md = ui.market_data()
ui.data_notice(md)

bt_params = state.bt_params()
goal_params = state.goal_params()

st.markdown("##### Contenuto del report")
c1, c2 = st.columns(2, gap="large")
with c1, st.container(border=True):
    st.markdown(
        f"- **Profilo:** {profile}"
        + (" (pesi personalizzati)" if state.weights_are_custom() else "")
        + "\n"
        f"- **Questionario:** {'compilato' if state.profile_result() else 'non compilato'}\n"
        f"- **Backtest:** capitale {fmt_eur(bt_params['initial_capital'], 0)}, "
        f"ribilanciamento {config.REBALANCING_OPTIONS[bt_params['rebalancing']].lower()}, "
        f"benchmark {bt_params['benchmark']}\n"
        f"- **Obiettivo:** {fmt_eur(goal_params['goal'], 0)} in "
        f"{goal_params['horizon_years']} anni, versamento "
        f"{fmt_eur(goal_params['monthly_contribution'], 0)} al mese, inflazione "
        f"{fmt_pct(goal_params['inflation'])}"
    )
with c2:
    st.write(
        "Il report usa i parametri impostati nelle pagine precedenti (o i valori di default, se "
        "non li hai modificati). Nessun logo o marchio di banche reali: l'intestazione è "
        "neutra."
    )
    if not state.profile_result():
        st.page_link(
            ui.PAGES["profiling"],
            label="Compila il questionario per includerlo",
            icon=":material/person_search:",
        )

name = st.text_input(
    "Nome del cliente (fittizio)",
    value=state.client_name(),
    max_chars=60,
    placeholder="Es. Mario Rossi",
    help="Usa un nome di fantasia: l'app è dimostrativa e non conserva dati personali.",
)
state.set_client_name(name)

if st.button("Genera il report PDF", type="primary", icon=":material/picture_as_pdf:"):
    with st.spinner("Calcolo e impaginazione del report…"):
        bundle = ui.backtests(weights, bt_params)
        goal = ui.goal_analysis(weights, goal_params)
        pdf_bytes = build_report(
            ReportInputs(
                client_name=name,
                profile=profile,
                profile_result=state.profile_result(),
                weights=weights,
                weights_custom=state.weights_are_custom(),
                market=md,
                backtest=bundle,
                goal=goal,
                generated_on=date.today(),
            )
        )
    st.session_state["cpb_report_pdf"] = pdf_bytes
    st.session_state["cpb_report_date"] = date.today()

pdf = st.session_state.get("cpb_report_pdf")
if pdf:
    st.success(
        f"Report pronto ({len(pdf) / 1024:.0f} kB), generato il "
        f"{fmt_date(st.session_state.get('cpb_report_date'))}."
    )
    st.download_button(
        "Scarica il report PDF",
        data=pdf,
        file_name=f"report_client_portfolio_builder_{date.today():%Y%m%d}.pdf",
        mime="application/pdf",
        icon=":material/download:",
    )

st.divider()
st.markdown("##### Salva la configurazione del cliente")
st.write(
    "Esporta questionario, profilo, pesi e parametri in un file JSON da ricaricare in seguito "
    "dalla Home."
)
st.download_button(
    "Scarica la configurazione (JSON)",
    data=state.export_config().to_json().encode("utf-8"),
    file_name="configurazione_cliente.json",
    mime="application/json",
    icon=":material/save:",
)
ui.disclaimer(compact=True)
