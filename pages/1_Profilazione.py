"""Streamlit page: client risk profiling questionnaire."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd
import streamlit as st

from cpb import config, profiling, state, ui
from cpb.formatting import fmt_num, fmt_pct

ui.setup_page("Profilazione")
ui.page_header(
    "Profilazione del cliente",
    "Otto domande per stimare tolleranza al rischio e capacità di sostenere perdite.",
)
st.caption(
    "Questionario ispirato alla logica di adeguatezza MiFID a scopo didattico: **non è un "
    "test di adeguatezza regolamentare**. I punteggi di ogni risposta sono documentati nel "
    "codice (`src/cpb/profiling.py`) e nella pagina Metodologia."
)

stored = state.answers()
for q in profiling.QUESTIONS:
    widget_key = f"q_{q.key}"
    if widget_key not in st.session_state and q.key in stored:
        st.session_state[widget_key] = q.options[stored[q.key]].label

with st.form("questionnaire"):
    left, right = st.columns(2, gap="large")
    for i, q in enumerate(profiling.QUESTIONS):
        target = left if i % 2 == 0 else right
        with target:
            st.radio(
                f"**{i + 1}. {q.text}**",
                [o.label for o in q.options],
                key=f"q_{q.key}",
                index=None if f"q_{q.key}" not in st.session_state else 0,
                help=q.help,
            )
    submitted = st.form_submit_button("Calcola il profilo", type="primary")

if submitted:
    chosen: dict[str, int] = {}
    missing: list[int] = []
    for i, q in enumerate(profiling.QUESTIONS):
        label = st.session_state.get(f"q_{q.key}")
        if label is None:
            missing.append(i + 1)
        else:
            chosen[q.key] = [o.label for o in q.options].index(label)
    if missing:
        st.warning(
            "Rispondi a tutte le domande per calcolare il profilo (mancano: "
            + ", ".join(str(m) for m in missing)
            + ")."
        )
    else:
        state.set_questionnaire(chosen, profiling.evaluate(chosen))
        st.rerun()  # refresh the sidebar status with the new profile

result = state.profile_result()
if result is None:
    st.stop()

st.divider()
st.subheader("Risultato")
spec = config.PROFILE_SPECS[result.final_profile]
c1, c2 = st.columns([1, 2], gap="large")
with c1, st.container(border=True):
    st.markdown("Profilo risultante dal questionario")
    st.markdown(f'<div class="cpb-profile">{result.final_profile}</div>', unsafe_allow_html=True)
    st.progress(result.score / 100.0, text=f"Punteggio complessivo: {fmt_num(result.score, 0)}/100")
    st.caption(
        f"Volatilità indicativa {fmt_pct(spec.vol_min, 0)}–{fmt_pct(spec.vol_max, 0)} · quota "
        f"azionaria massima indicativa {fmt_pct(spec.max_equity, 0)}"
    )
with c2:
    m1, m2 = st.columns(2)
    m1.metric(
        "Tolleranza al rischio",
        f"{fmt_num(result.tolerance_score, 0)}/100",
        help="Obiettivo, reazione alle perdite, esperienza.",
        border=True,
    )
    m2.metric(
        "Capacità di sostenere perdite",
        f"{fmt_num(result.capacity_score, 0)}/100",
        help="Età, orizzonte, quota del patrimonio, stabilità del reddito, liquidità.",
        border=True,
    )
    st.write(spec.description)

st.markdown("##### Perché questo profilo")
for line in profiling.explain(result):
    st.markdown(f"- {line}")

if result.caps:
    st.markdown("##### Vincoli prudenziali attivati")
    st.dataframe(
        pd.DataFrame(
            [{"Vincolo": c.rule, "Profilo massimo consentito": c.max_profile} for c in result.caps]
        ),
        hide_index=True,
        width="stretch",
    )

with st.expander("Dettaglio dei punteggi per domanda"):
    rows = [
        {
            "Domanda": c.question,
            "Risposta": c.answer,
            "Componente": c.dimension.capitalize(),
            "Punti (0-100)": c.points,
            "Peso": fmt_pct(c.weight, 0),
            "Contributo": fmt_num(c.weighted_points, 1),
            "Effetto": c.direction,
        }
        for c in result.contributions
    ]
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.caption(
        "Ogni componente è la media ponderata dei punti delle sue domande. Il punteggio "
        "complessivo è il minimo tra tolleranza e capacità: vale sempre il più prudente."
    )

st.markdown("##### Profilo da utilizzare")
current = state.profile() or result.final_profile
selected = st.selectbox(
    "Puoi sovrascrivere manualmente il profilo (ad esempio per confrontare scenari).",
    config.PROFILES,
    index=config.PROFILES.index(current),
)
if selected != current:
    state.set_profile(selected)
    st.rerun()
warning = profiling.override_warning(result.final_profile, selected)
if warning:
    if profiling.profile_index(selected) > profiling.profile_index(result.final_profile):
        st.warning(warning, icon=":material/warning:")
    else:
        st.info(warning)

st.page_link(
    ui.PAGES["portfolio"], label="Vai al portafoglio proposto", icon=":material/arrow_forward:"
)
