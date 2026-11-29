"""Streamlit page: model portfolio, characteristics and manual weight editing."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd
import streamlit as st

from cpb import charts, config, state, ui
from cpb import portfolio as pf
from cpb.formatting import fmt_pct

ui.setup_page("Portafoglio")
ui.page_header(
    "Portafoglio proposto",
    "Portafoglio modello di ETF UCITS in euro coerente con il profilo di rischio.",
)
profile = ui.require_profile()
md = ui.market_data()
ui.data_notice(md)
weights = state.weights()
assert weights is not None
spec = config.PROFILE_SPECS[profile]
custom = state.weights_are_custom()

vol = pf.portfolio_volatility(weights, md.monthly_returns)
buckets = pf.allocation_by_bucket(weights)

st.markdown(
    f"**Profilo {profile}** — "
    + ("portafoglio **personalizzato**" if custom else "portafoglio **modello**")
)
st.write(spec.logic)

cols = st.columns(3) + st.columns(3)
cols[0].metric("Azionario", fmt_pct(buckets["Azionario"]), border=True)
cols[1].metric("Obbligazionario", fmt_pct(buckets["Obbligazionario"]), border=True)
cols[2].metric("Alternativi (oro)", fmt_pct(buckets["Alternativi"]), border=True)
cols[3].metric("Monetario", fmt_pct(buckets["Monetario"]), border=True)
cols[4].metric(
    "TER medio ponderato",
    fmt_pct(pf.weighted_ter(weights), 2),
    help="Media dei TER indicativi ponderata per i pesi. Da verificare sui KID degli emittenti.",
    border=True,
)
cols[5].metric(
    "Volatilità storica",
    fmt_pct(vol),
    help=(
        "Volatilità annua dei rendimenti mensili del portafoglio a pesi costanti nel periodo "
        f"analizzato. Intervallo indicativo del profilo: {fmt_pct(spec.vol_min, 0)}–"
        f"{fmt_pct(spec.vol_max, 0)}."
    ),
    border=True,
)

for warning in pf.profile_limit_warnings(weights, profile, vol):
    st.warning(warning, icon=":material/warning:")

left, right = st.columns([3, 2], gap="large")
with left:
    ui.chart(charts.allocation_bar(weights))
with right:
    st.markdown("##### Come leggere il portafoglio")
    st.markdown(
        f"- **Profilo:** {spec.description}\n"
        f"- **Quota azionaria massima indicativa:** {fmt_pct(spec.max_equity, 0)}; "
        f"attuale {fmt_pct(buckets['Azionario'])}.\n"
        "- **Oro** come diversificazione: storicamente poco correlato con le azioni.\n"
        "- **Monetario** come riserva di liquidità a bassa volatilità.\n"
        "- Gli ETF sono quotati in euro, ma i sottostanti azionari sono globali: il rischio "
        "di cambio è presente nel valore degli strumenti."
    )

st.markdown("##### Strumenti")
table = pf.instruments_table(weights)
display = table.assign(
    **{
        "TER indicativo": table["TER indicativo"].map(lambda v: fmt_pct(v, 2)),
        "Peso": table["Peso"].map(lambda v: fmt_pct(v, 1)),
    }
)
st.dataframe(display, hide_index=True, width="stretch")
st.caption(
    "TER **indicativi, da verificare sul KID dell'emittente**; ISIN verificati su fonti "
    "pubbliche il 29/11/2026 e da ricontrollare prima di ogni uso. Il TER è già incorporato "
    "nei prezzi degli ETF: nel backtest non viene sottratto una seconda volta, salvo scelta "
    "esplicita."
)

with st.expander("Contributo di ciascuna classe al rischio del portafoglio"):
    risk = pf.risk_contributions(weights, md.monthly_returns)
    ui.chart(charts.risk_vs_weight(weights, risk))
    st.caption(
        "Il contributo al rischio misura quanta parte della varianza del portafoglio deriva da "
        "ciascuna classe (peso × covarianza con il portafoglio / varianza totale). Una piccola "
        "quota azionaria può spiegare gran parte del rischio complessivo."
    )

st.divider()
st.subheader("Modifica manuale dei pesi")
st.write(
    "Puoi personalizzare la composizione. I pesi devono sommare al 100%; se il portafoglio "
    "esce dai limiti indicativi del profilo comparirà un avviso."
)
with st.form("edit_weights"):
    edit_cols = st.columns(3)
    new_values: dict[str, float] = {}
    for i, key in enumerate(config.ASSET_CLASSES):
        with edit_cols[i % 3]:
            new_values[key] = st.number_input(
                f"{config.ASSET_CLASS_LABELS[key]} (%)",
                min_value=0.0,
                max_value=100.0,
                value=round(float(weights[key]) * 100, 2),
                step=1.0,
                format="%.1f",
                key=f"w_{key}",
            )
    apply_col, reset_col = st.columns([1, 1])
    applied = apply_col.form_submit_button("Applica i pesi", type="primary")
    reset = reset_col.form_submit_button("Ripristina il portafoglio modello")

if reset:
    state.reset_weights(profile)
    for key in config.ASSET_CLASSES:
        st.session_state.pop(f"w_{key}", None)
    st.rerun()
if applied:
    candidate = pf.weights_series({k: v / 100.0 for k, v in new_values.items()})
    errors = pf.validate_weights(candidate, tol=1e-4)
    if errors:
        for err in errors:
            st.error(err)
        st.caption(f"Somma attuale: {fmt_pct(float(candidate.sum()), 1)}")
    else:
        candidate = candidate / candidate.sum()  # remove rounding residue
        state.set_custom_weights(candidate)
        st.rerun()

with st.expander("Confronta i cinque portafogli modello"):
    rows = []
    for name in config.PROFILES:
        w = pf.model_weights(name)
        rows.append(
            {
                "Profilo": name,
                **{config.ASSET_CLASS_SHORT[k]: fmt_pct(w[k], 0) for k in config.ASSET_CLASSES},
                "Azionario": fmt_pct(pf.equity_share(w), 0),
                "Volatilità storica": fmt_pct(pf.portfolio_volatility(w, md.monthly_returns)),
                "TER medio": fmt_pct(pf.weighted_ter(w), 2),
            }
        )
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

st.page_link(ui.PAGES["backtest"], label="Vai al backtest", icon=":material/arrow_forward:")
