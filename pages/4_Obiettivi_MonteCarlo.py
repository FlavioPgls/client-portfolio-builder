"""Streamlit page: goal-based planning with Monte Carlo simulation."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import streamlit as st

from cpb import charts, config, state, ui
from cpb import montecarlo as mc
from cpb.analysis import plain_language_summary
from cpb.formatting import fmt_eur, fmt_num, fmt_pct

ui.setup_page("Obiettivi e Monte Carlo")
ui.page_header(
    "Obiettivi e simulazione Monte Carlo",
    "Quanto è probabile raggiungere l'obiettivo, con quali versamenti e in quanto tempo.",
)
weights = ui.require_weights()
profile = state.profile()
md = ui.market_data()
ui.data_notice(md)

params = state.goal_params()
scenario_names = ["Personalizzato", *config.MC_SCENARIOS]

with st.expander("Parametri della simulazione", expanded=True), st.form("goal_form"):
    c1, c2, c3 = st.columns(3)
    initial = c1.number_input(
        "Capitale iniziale (€)",
        min_value=0.0,
        max_value=100_000_000.0,
        value=float(params["initial_capital"]),
        step=5_000.0,
        format="%.0f",
    )
    monthly = c1.number_input(
        "Versamento mensile (€)",
        min_value=0.0,
        max_value=1_000_000.0,
        value=float(params["monthly_contribution"]),
        step=50.0,
        format="%.0f",
    )
    horizon = c2.slider(
        "Orizzonte (anni)", min_value=1, max_value=40, value=int(params["horizon_years"])
    )
    goal = c2.number_input(
        "Obiettivo (€, potere d'acquisto di oggi per la versione reale)",
        min_value=1.0,
        max_value=1_000_000_000.0,
        value=float(params["goal"]),
        step=10_000.0,
        format="%.0f",
    )
    inflation_pct = c3.number_input(
        "Inflazione attesa (% annuo)",
        min_value=-2.0,
        max_value=15.0,
        value=round(100 * float(params["inflation"]), 2),
        step=0.1,
        format="%.1f",
    )
    target_pct = c3.slider(
        "Probabilità obiettivo per il versamento necessario (%)",
        min_value=50,
        max_value=95,
        value=round(100 * float(params["target_probability"])),
        step=5,
    )
    st.markdown("**Metodo e prudenza**")
    c4, c5, c6 = st.columns(3)
    method_keys = list(mc.METHODS)
    method = c4.selectbox(
        "Metodo",
        method_keys,
        index=method_keys.index(params["method"]),
        format_func=lambda k: mc.METHODS[k],
    )
    scenario = c4.selectbox(
        "Scenario di mercato",
        scenario_names,
        index=scenario_names.index(params.get("scenario", "Base")),
        help=(
            "Prudente: −2,5 punti annui sul rendimento medio e volatilità +20%. Base: −1 punto. "
            "Favorevole: nessuna correzione. Personalizzato: usa i valori a destra."
        ),
    )
    haircut_pct = c5.slider(
        "Prudenza sui rendimenti attesi (punti % annui sottratti)",
        min_value=0.0,
        max_value=4.0,
        value=round(100 * float(params["haircut"]), 1),
        step=0.25,
        help="Usato solo con lo scenario Personalizzato.",
    )
    vol_mult = c5.slider(
        "Moltiplicatore di volatilità",
        min_value=0.8,
        max_value=1.6,
        value=float(params["vol_multiplier"]),
        step=0.05,
        help="Usato solo con lo scenario Personalizzato.",
    )
    block = c6.slider(
        "Lunghezza dei blocchi del bootstrap (mesi)",
        min_value=1,
        max_value=36,
        value=int(params["block_months"]),
        help="Blocchi più lunghi preservano di più la dipendenza temporale dei rendimenti.",
    )
    submitted = st.form_submit_button("Esegui la simulazione", type="primary")

if submitted:
    if initial == 0 and monthly == 0:
        st.error("Inserisci un capitale iniziale o un versamento mensile maggiore di zero.")
        st.stop()
    if scenario != "Personalizzato":
        haircut = config.MC_SCENARIOS[scenario]["haircut"]
        vol_multiplier = config.MC_SCENARIOS[scenario]["vol_multiplier"]
    else:
        haircut, vol_multiplier = haircut_pct / 100, vol_mult
    params = {
        **params,
        "initial_capital": initial,
        "monthly_contribution": monthly,
        "horizon_years": int(horizon),
        "goal": goal,
        "inflation": inflation_pct / 100,
        "target_probability": target_pct / 100,
        "method": method,
        "scenario": scenario,
        "haircut": haircut,
        "vol_multiplier": vol_multiplier,
        "block_months": int(block),
    }
    state.set_goal_params(params)

if float(params["initial_capital"]) == 0 and float(params["monthly_contribution"]) == 0:
    st.error("Inserisci un capitale iniziale o un versamento mensile maggiore di zero.")
    st.stop()

with st.spinner(f"Simulazione di {fmt_num(config.MC_DEFAULT_PATHS, 0)} percorsi…"):
    goal_res = ui.goal_analysis(weights, params)
res = goal_res.result
cfg = res.config

custom_note = " (pesi personalizzati)" if state.weights_are_custom() else ""
st.caption(
    f"Portafoglio: profilo {profile}{custom_note}"
    f" · {mc.METHODS[cfg.method]} · {fmt_num(cfg.n_paths, 0)} percorsi · scenario "
    f"{params['scenario']} (−{fmt_num(cfg.haircut * 100, 2)} punti annui, volatilità "
    f"×{fmt_num(cfg.vol_multiplier, 2)}) · storia di {goal_res.history_months} mesi."
)

k = st.columns(4)
k[0].metric(
    "Probabilità (nominale)",
    fmt_pct(res.prob_nominal, 0),
    help="Quota di percorsi con patrimonio finale nominale ≥ obiettivo.",
    border=True,
)
k[1].metric(
    "Probabilità (reale)",
    fmt_pct(res.prob_real, 0),
    help=(
        "Obiettivo espresso in potere d'acquisto di oggi: equivale a "
        f"{fmt_eur(res.goal_nominal_for_real, 0)} nominali tra {cfg.horizon_years} anni."
    ),
    border=True,
)
k[2].metric(
    "Mediana finale",
    fmt_eur(res.median_final, 0),
    help="Metà dei percorsi finisce sopra, metà sotto (valore nominale).",
    border=True,
)
k[3].metric("Totale versato", fmt_eur(cfg.total_contributed, 0), border=True)
k2 = st.columns(4)
k2[0].metric("5° percentile", fmt_eur(res.p5_final, 0), border=True)
k2[1].metric("95° percentile", fmt_eur(res.p95_final, 0), border=True)
k2[2].metric(
    "Shortfall atteso",
    fmt_eur(res.expected_shortfall, 0),
    help="Media del patrimonio finale nel 5% dei percorsi peggiori.",
    border=True,
)
k2[3].metric(
    "Rend. annuo mediano",
    fmt_pct(res.simulated_cagr_median, 2),
    help="Rendimento composto mediano dei percorsi, dopo la correzione prudenziale.",
    border=True,
)

with st.container(border=True):
    st.markdown("##### In parole semplici")
    for line in plain_language_summary(goal_res):
        st.markdown(f"- {line}")

if res.prob_nominal < 0.05:
    st.warning(
        "L'obiettivo risulta quasi irraggiungibile con questi parametri: valuta un orizzonte "
        "più lungo, versamenti maggiori o un obiettivo più contenuto.",
        icon=":material/warning:",
    )
if cfg.horizon_years <= 2:
    st.info(
        "Su orizzonti molto brevi il risultato dipende soprattutto dal caso: la simulazione ha "
        "un valore indicativo limitato."
    )

real_view = st.toggle("Mostra valori reali (potere d'acquisto di oggi)", value=False)
pct = res.percentiles_real if real_view else res.percentiles_nominal
ui.chart(charts.fan_chart(pct, cfg.goal, real=real_view))
st.caption(
    "Le fasce mostrano dove cade il patrimonio nel 50% (fascia scura) e nel 90% (fascia chiara) "
    "dei percorsi simulati. Non sono previsioni: sono scenari coerenti con le ipotesi."
)

ui.chart(charts.final_histogram(res.final_nominal, cfg.goal))

st.markdown("##### Analisi di sensibilità")
ui.chart(
    charts.sensitivity_heatmap(
        goal_res.grid,
        "Probabilità di raggiungere l'obiettivo (nominale) per versamento e orizzonte",
    )
)
st.caption(
    "Ogni cella usa gli stessi percorsi casuali: le differenze dipendono solo da versamento e "
    "orizzonte. La griglia include il versamento e l'orizzonte inseriti."
)

st.markdown("##### Versamento mensile necessario")
target = goal_res.target_probability
if goal_res.required_contribution is None:
    st.warning(
        f"Non esiste un versamento mensile realistico (fino a 1 milione di euro) che porti la "
        f"probabilità al {fmt_pct(target, 0)} con questo orizzonte."
    )
elif goal_res.required_contribution == 0:
    st.success(
        f"Il capitale iniziale basta per raggiungere l'obiettivo con probabilità del "
        f"{fmt_pct(target, 0)} anche senza versamenti."
    )
else:
    st.success(
        f"Per raggiungere {fmt_eur(cfg.goal, 0)} in {cfg.horizon_years} anni con probabilità "
        f"del {fmt_pct(target, 0)} serve un versamento mensile di circa "
        f"**{fmt_eur(goal_res.required_contribution, 0)}** (ricerca numerica per bisezione, "
        f"obiettivo nominale)."
    )

with st.expander("Come funziona la simulazione e perché la prudenza"):
    st.markdown(
        f"""
- Si simulano **{fmt_num(cfg.n_paths, 0)} percorsi** mensili del rendimento del portafoglio
  (pesi costanti, ribilanciamento mensile implicito), con seme casuale fisso: a parità di
  parametri il risultato è riproducibile.
- **Bootstrap a blocchi**: si ricampionano blocchi di {cfg.block_months} mesi consecutivi della
  storia reale del portafoglio. Conserva code grasse e parte della dipendenza temporale, ma non
  può generare eventi più estremi di quelli osservati.
- **Normale multivariata**: rendimenti estratti da una distribuzione normale con media e
  covarianza storiche. È più liscia e sottostima le perdite estreme.
- **Prudenza sui rendimenti**: la storia disponibile ({goal_res.history_months} mesi) include un
  periodo molto favorevole per azioni e oro. Per questo il rendimento medio viene ridotto di
  {fmt_num(cfg.haircut * 100, 2)} punti percentuali annui. Per i portafogli molto obbligazionari
  la correzione può essere eccessiva, perché i rendimenti delle obbligazioni oggi sono più alti
  della media del periodo.
- Non sono considerati imposte, costi di consulenza e prelievi.
"""
    )

st.page_link(ui.PAGES["report"], label="Vai al report PDF", icon=":material/arrow_forward:")
