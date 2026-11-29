"""Streamlit page: stress tests, constrained efficient frontier and profile comparison."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd
import streamlit as st

from cpb import advanced, charts, config, state, ui
from cpb import portfolio as pf
from cpb.formatting import fmt_eur, fmt_num, fmt_pct

ui.setup_page("Analisi avanzate")
ui.page_header(
    "Analisi avanzate",
    "Stress test, frontiera efficiente e confronto tra profili: strumenti per ragionare sul "
    "rischio, non previsioni.",
)
weights = ui.require_weights()
profile = state.profile()
assert profile is not None
md = ui.market_data()
ui.data_notice(md)
src = ui.source_note(md)

tab_stress, tab_frontier, tab_compare = st.tabs(
    ["Stress test", "Frontiera efficiente", "Confronto tra profili"]
)

# ---------------------------------------------------------------------------
with tab_stress:
    st.warning(
        "Gli scenari sono **ipotesi** costruite a tavolino o episodi passati: non sono "
        "previsioni e non hanno una probabilità associata.",
        icon=":material/science:",
    )
    capital = float(state.bt_params()["initial_capital"])
    shocks = advanced.default_shocks()
    impacts = advanced.stress_impact(weights, shocks)
    ui.chart(charts.stress_chart(impacts, f"Impatto stimato sul portafoglio ({profile})"))
    rows = [
        {
            "Scenario": s.name,
            "Ipotesi": s.note,
            "Impatto": fmt_pct(impacts[s.name], 1, sign=True),
            f"Su {fmt_eur(capital, 0)}": fmt_eur(impacts[s.name] * capital, 0, sign=True),
        }
        for s in shocks
    ]
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.caption(
        "Impatto obbligazionario stimato con la durata modificata (ΔP/P ≈ −durata × Δtasso), "
        "con durate ipotetiche di 7 anni per i governativi e 4,5 per i corporate; la convessità "
        "è ignorata. Monetario e oro non risentono dello shock sui tassi in questa ipotesi."
    )

    st.markdown("##### Episodi storici reali")
    episodes = advanced.historical_episodes(weights, md.prices, advanced.episodes_for(md.frequency))
    if episodes.empty:
        st.info("Nessun episodio storico disponibile nel periodo dei dati.")
    else:
        display = episodes.copy()
        for col in display.columns[1:]:
            display[col] = display[col].map(lambda v: fmt_pct(v, 1, sign=True))
        st.dataframe(display, hide_index=True, width="stretch")
        st.caption(
            "Rendimento effettivo di ciascuna classe tra le date indicate (prezzi rettificati) e "
            "del portafoglio con i pesi attuali tenuti fermi durante l'episodio. "
            "Nel 2022 il rialzo dei tassi ha colpito insieme azioni e obbligazioni: la "
            "diversificazione tra queste due classi ha funzionato meno del solito."
            + (
                " Con la storia estesa gli episodi usano dati mensili e, prima degli ETF, "
                "indici e proxy."
                if md.is_extended
                else " Seleziona «Storia estesa» nella barra laterale per vedere anche "
                "2000-2002, 2008 e 2011."
            )
        )

# ---------------------------------------------------------------------------
with tab_frontier:
    st.write(
        "La frontiera efficiente (Markowitz) mostra, per ogni livello di volatilità, la "
        "combinazione con il rendimento medio storico più alto, rispettando i vincoli: solo "
        "posizioni lunghe e un peso massimo per classe."
    )
    c1, c2 = st.columns(2)
    max_w = c1.slider("Peso massimo per classe (%)", 20, 100, 60, step=5) / 100
    min_w = c2.slider("Peso minimo per classe (%)", 0, 15, 0, step=1) / 100
    try:
        res = advanced.efficient_frontier(
            md.monthly_returns, weights, min_weight=min_w, max_weight=max_w
        )
    except ValueError as exc:
        st.error(f"{exc}. Modifica i limiti di peso.")
        st.stop()
    points = {f"Portafoglio {profile}": res.model_point}
    if res.optimized_point is not None:
        points["Ottimizzato (stessa volatilità)"] = res.optimized_point
    ui.chart(charts.frontier_chart(res.frontier, points, source=src))

    if res.optimized_weights is not None:
        comparison = pd.DataFrame(
            {
                "Classe di attivo": [config.ASSET_CLASS_LABELS[k] for k in config.ASSET_CLASSES],
                "Portafoglio modello": [fmt_pct(weights[k], 1) for k in config.ASSET_CLASSES],
                "Ottimizzato": [fmt_pct(res.optimized_weights[k], 1) for k in config.ASSET_CLASSES],
            }
        )
        st.dataframe(comparison, hide_index=True, width="stretch")
        gain = res.optimized_point[1] - res.model_point[1]  # type: ignore[index]
        st.markdown(
            f"A parità di volatilità storica ({fmt_pct(res.model_point[0])}), il portafoglio "
            f"ottimizzato avrebbe reso in media {fmt_pct(gain, 1)} in più all'anno **nel "
            "passato**. È proprio questo il problema: l'ottimizzazione premia le classi che "
            "sono andate meglio nel campione."
        )
    else:
        st.info(
            "Con questi vincoli non esiste un portafoglio con la stessa volatilità del modello."
        )
    st.warning(
        "**Limiti dell'ottimizzazione su dati storici.** I rendimenti medi stimati su 12 anni "
        "sono molto incerti: piccole variazioni producono pesi molto diversi. Nel periodo "
        "2014-2026 oro e azioni globali hanno avuto rendimenti eccezionali e le obbligazioni "
        'euro quasi nulli, quindi l\'ottimizzatore concentra il portafoglio sui "vincitori" '
        "del passato ed elimina le obbligazioni. I portafogli modello restano invece "
        "diversificati per costruzione, senza inseguire i rendimenti storici.",
        icon=":material/warning:",
    )

# ---------------------------------------------------------------------------
with tab_compare:
    st.write(
        "Confronta due portafogli modello con gli stessi parametri di backtest e di "
        "simulazione impostati nelle pagine precedenti."
    )
    idx = config.PROFILES.index(profile)
    c1, c2 = st.columns(2)
    first = c1.selectbox("Primo profilo", config.PROFILES, index=idx, key="cmp_a")
    second = c2.selectbox(
        "Secondo profilo",
        config.PROFILES,
        index=min(idx + 1, len(config.PROFILES) - 1) if idx < 4 else idx - 1,
        key="cmp_b",
    )
    bt_params = state.bt_params()
    goal_params = state.goal_params()
    with st.spinner("Calcolo del confronto…"):
        results = {}
        for name in (first, second):
            w = pf.model_weights(name)
            results[name] = (ui.backtests(w, bt_params), ui.goal_analysis(w, goal_params))

    def _row(label: str, fn) -> dict:  # type: ignore[no-untyped-def]
        return {"Metrica": label, **{n: fn(b, g) for n, (b, g) in results.items()}}

    rows = [
        _row("Quota azionaria", lambda b, g: fmt_pct(pf.equity_share(b.portfolio.config.weights))),
        _row("Rendimento annuo storico (CAGR)", lambda b, g: fmt_pct(b.summary.cagr, 2)),
        _row("Volatilità annua", lambda b, g: fmt_pct(b.summary.volatility)),
        _row("Massimo drawdown", lambda b, g: fmt_pct(b.summary.drawdown.max_drawdown)),
        _row("Indice di Sharpe", lambda b, g: fmt_num(b.summary.sharpe, 2)),
        _row("Peggior anno solare", lambda b, g: fmt_pct(b.summary.worst_year)),
        _row("Probabilità obiettivo (nominale)", lambda b, g: fmt_pct(g.result.prob_nominal, 0)),
        _row("Probabilità obiettivo (reale)", lambda b, g: fmt_pct(g.result.prob_real, 0)),
        _row("Patrimonio finale mediano", lambda b, g: fmt_eur(g.result.median_final, 0)),
        _row("5° percentile del patrimonio", lambda b, g: fmt_eur(g.result.p5_final, 0)),
    ]
    if first == second:
        st.info("Seleziona due profili diversi per un confronto significativo.")
    st.dataframe(
        pd.DataFrame(rows),
        hide_index=True,
        width="stretch",
    )
    y_max = 1.05 * max(g.result.percentiles_nominal[95].max() for _, g in results.values())
    cols = st.columns(2, gap="large")
    for col, name in zip(cols, (first, second), strict=True):
        with col:
            _, g = results[name]
            fig = charts.fan_chart(g.result.percentiles_nominal, g.result.config.goal, real=False)
            fig.update_layout(title={"text": f"{name}: patrimonio simulato"}, showlegend=False)
            fig.update_yaxes(range=[0, y_max])  # same scale for a fair comparison
            ui.chart(fig)
    st.caption(
        "Linea scura: mediana; fascia scura: 25°-75° percentile; fascia chiara: 5°-95° "
        "percentile; stessa scala per entrambi i grafici. Stessi percorsi casuali e stessi "
        "parametri: le differenze dipendono solo dalla composizione del portafoglio."
    )
