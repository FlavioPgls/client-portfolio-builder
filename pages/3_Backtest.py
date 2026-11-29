"""Streamlit page: historical backtest with rebalancing, costs and benchmark comparison."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd
import streamlit as st

from cpb import analysis, charts, config, metrics, state, ui
from cpb.backtest import contribution_table
from cpb.formatting import fmt_date, fmt_eur, fmt_num, fmt_pct, fmt_pp

ui.setup_page("Backtest")
ui.page_header(
    "Backtest storico",
    "Come si sarebbe comportato il portafoglio nel passato, al netto dei costi di transazione.",
)
weights = ui.require_weights()
md = ui.market_data()
ui.data_notice(md)
warning_box = st.empty()  # filled once the parameters (taxes on/off) are known

params = state.bt_params()
default_rf = analysis.default_risk_free(md)

with st.expander("Parametri del backtest", expanded=True), st.form("bt_form"):
    c1, c2, c3 = st.columns(3)
    capital = c1.number_input(
        "Capitale iniziale (€)",
        min_value=1_000.0,
        max_value=100_000_000.0,
        value=float(params["initial_capital"]),
        step=5_000.0,
        format="%.0f",
    )
    pac = c1.number_input(
        "Versamento mensile PAC (€, facoltativo)",
        min_value=0.0,
        max_value=1_000_000.0,
        value=float(params["monthly_contribution"]),
        step=100.0,
        format="%.0f",
    )
    rebal_keys = list(config.REBALANCING_OPTIONS)
    rebalancing = c2.selectbox(
        "Ribilanciamento",
        rebal_keys,
        index=rebal_keys.index(params["rebalancing"]),
        format_func=lambda k: config.REBALANCING_OPTIONS[k],
    )
    tc = c2.number_input(
        "Costi di transazione (punti base sul controvalore negoziato)",
        min_value=0.0,
        max_value=200.0,
        value=float(params["tc_bps"]),
        step=5.0,
        format="%.0f",
    )
    bench_names = list(config.BENCHMARKS)
    benchmark = c3.selectbox(
        "Benchmark di confronto", bench_names, index=bench_names.index(params["benchmark"])
    )
    rf_pct = c3.number_input(
        "Tasso privo di rischio annuo (%)",
        min_value=-2.0,
        max_value=10.0,
        value=round(100 * (default_rf if params["rf"] is None else float(params["rf"])), 2),
        step=0.1,
        format="%.2f",
        help=(
            "Default: rendimento annuo composto del monetario euro (XEON) nel periodo, "
            f"pari a {fmt_pct(default_rf, 2)}."
        ),
    )
    c4, c5 = st.columns(2)
    apply_ter = c4.toggle(
        "Sottrai anche il TER (stima prudenziale)",
        value=bool(params["apply_ter"]),
        help=(
            "I prezzi degli ETF sono già al netto del TER: attivandolo il costo viene contato "
            "due volte. Utile solo come stress prudenziale."
        ),
    )
    fee_pct = c5.number_input(
        "Commissione annua aggiuntiva (%, es. consulenza)",
        min_value=0.0,
        max_value=5.0,
        value=round(100 * float(params["extra_fee"]), 2),
        step=0.1,
        format="%.2f",
    )
    c6, c7 = st.columns(2)
    band_pp = c6.number_input(
        "Banda di tolleranza (punti %, solo per «A bande di tolleranza»)",
        min_value=1.0,
        max_value=20.0,
        value=round(100 * float(params["band_threshold"]), 1),
        step=1.0,
        format="%.0f",
        help=(
            "Si ribilancia solo quando il peso di una classe si allontana dal suo obiettivo di "
            "più di questi punti percentuali (controllo a fine mese)."
        ),
    )
    apply_taxes = c7.toggle(
        "Imposte italiane semplificate (plusvalenze e bollo)",
        value=bool(params["apply_taxes"]),
        help=(
            "Regime amministrato: 26% sulle plusvalenze realizzate (12,5% per l'ETF sui titoli "
            "di Stato), costo medio ponderato, minusvalenze compensabili solo con plusvalenze "
            "dell'ETC sull'oro entro 4 anni, bollo 0,20% annuo. Stima semplificata."
        ),
    )
    submitted = st.form_submit_button("Aggiorna il backtest", type="primary")

if submitted:
    rf_value = None if abs(rf_pct / 100 - default_rf) < 5e-5 else rf_pct / 100
    params = {
        "initial_capital": capital,
        "monthly_contribution": pac,
        "rebalancing": rebalancing,
        "tc_bps": tc,
        "benchmark": benchmark,
        "rf": rf_value,
        "apply_ter": apply_ter,
        "extra_fee": fee_pct / 100,
        "band_threshold": band_pp / 100,
        "apply_taxes": apply_taxes,
    }
    state.set_bt_params(params)

if params["apply_taxes"]:
    warning_box.warning(
        "I rendimenti passati non sono indicativi di quelli futuri. Backtest su periodo "
        "limitato, con imposte italiane stimate in modo semplificato.",
        icon=":material/history:",
    )
else:
    warning_box.warning(config.BACKTEST_WARNING, icon=":material/history:")

with st.spinner("Calcolo del backtest…"):
    bundle = ui.backtests(weights, params)
port, bench = bundle.portfolio, bundle.benchmark
s, sb = bundle.summary, bundle.benchmark_summary
src = ui.source_note(md)

rule = config.REBALANCING_OPTIONS[params["rebalancing"]].lower()
if params["rebalancing"] == "bands":
    rule += f" (±{fmt_num(params['band_threshold'] * 100, 0)} punti)"
st.caption(
    f"Periodo: {fmt_date(md.start)} – {fmt_date(md.end)} ({len(port.monthly_returns)} mesi"
    f"{', dati mensili' if md.frequency == 'M' else ''}). Ribilanciamento {rule}: "
    f"{port.n_rebalances} operazioni, costi {fmt_num(params['tc_bps'], 0)} pb, tasso privo di "
    f"rischio {fmt_pct(bundle.rf, 2)}."
)

k = st.columns(3) + st.columns(3)
k[0].metric(
    "Valore finale",
    fmt_eur(port.final_value, 0),
    delta=fmt_eur(port.final_value - bench.final_value, 0, sign=True) + " vs benchmark",
    border=True,
)
k[1].metric(
    "Rendimento annuo (CAGR)",
    fmt_pct(s.cagr, 2),
    delta=fmt_pp(s.cagr - sb.cagr) + " vs bench.",
    border=True,
)
k[2].metric(
    "Volatilità annua",
    fmt_pct(s.volatility),
    delta=fmt_pp(s.volatility - sb.volatility) + " vs bench.",
    delta_color="inverse",
    border=True,
)
k[3].metric(
    "Massimo drawdown",
    fmt_pct(s.drawdown.max_drawdown),
    delta=fmt_pp(s.drawdown.max_drawdown - sb.drawdown.max_drawdown) + " vs bench.",
    border=True,
)
k[4].metric(
    "Indice di Sharpe",
    fmt_num(s.sharpe, 2),
    delta=fmt_num(s.sharpe - sb.sharpe, 2, sign=True) + " vs bench.",
    border=True,
)
k[5].metric(
    "VaR 95% mensile",
    fmt_pct(s.var_95),
    help="Perdita mensile superata solo nel 5% dei mesi osservati.",
    border=True,
)

dd = s.drawdown
recovery = (
    f"recuperato il {fmt_date(dd.recovery_date)} (dopo {dd.recovery_days} giorni dal minimo)"
    if dd.recovered
    else "non ancora recuperato alla fine del periodo"
)
st.markdown(
    f"**Peggior fase del portafoglio:** {fmt_pct(dd.max_drawdown)} dal picco del "
    f"{fmt_date(dd.peak_date)} al minimo del {fmt_date(dd.trough_date)}, {recovery}."
    + (" Con dati mensili il drawdown è misurato solo a fine mese." if md.frequency == "M" else "")
)
if params["apply_taxes"]:
    st.info(
        f"**Imposte (stima semplificata).** Durante il periodo: imposte sulle plusvalenze "
        f"realizzate nei ribilanciamenti {fmt_eur(port.total_taxes, 0)}, bollo "
        f"{fmt_eur(port.total_stamp_duty, 0)}. Vendendo tutto alla fine si pagherebbero altri "
        f"{fmt_eur(port.liquidation_tax, 0)}: **valore netto se liquidato "
        f"{fmt_eur(port.net_liquidation_value, 0)}** (benchmark "
        f"{fmt_eur(bench.net_liquidation_value, 0)}). Minusvalenze ancora utilizzabili: "
        f"{fmt_eur(port.loss_carryforward, 0)}.",
        icon=":material/receipt_long:",
    )

names = {"Portafoglio": port, f"Benchmark: {bundle.benchmark_name}": bench}
tabs = st.tabs(
    [
        "Valore",
        "Drawdown",
        "Rendimenti annuali",
        "Rendimenti mobili",
        "Correlazioni",
        "Contributo",
        "Regole di ribilanciamento",
    ]
)
with tabs[0]:
    log_scale = st.toggle("Scala logaritmica", value=False)
    invested = port.invested if params["monthly_contribution"] > 0 else None
    ui.chart(
        charts.value_chart(
            {n: r.values for n, r in names.items()},
            invested=invested,
            log_scale=log_scale,
            source=src,
        )
    )
    if invested is not None:
        st.caption(
            f"Con il PAC il valore include i versamenti ({fmt_eur(port.total_invested, 0)} "
            f"in totale). Rendimento money-weighted (IRR) del portafoglio: "
            f"{fmt_pct(bundle.irr, 2)} annuo; le metriche di rischio usano rendimenti "
            "time-weighted, che escludono l'effetto dei versamenti."
        )
with tabs[1]:
    ui.chart(
        charts.drawdown_chart(
            {n: metrics.drawdown_series(r.twr_index) for n, r in names.items()}, source=src
        )
    )
with tabs[2]:
    yearly, partial = analysis.yearly_returns_table(bundle)
    ui.chart(charts.annual_returns_chart(yearly, partial, source=src))
with tabs[3]:
    window = st.radio("Finestra", ["1 anno", "3 anni"], horizontal=True)
    months = 12 if window == "1 anno" else 36
    rolling = {n: metrics.rolling_returns(r.monthly_returns, months) for n, r in names.items()}
    ui.chart(charts.rolling_chart(rolling, window, source=src))
    p_roll = rolling["Portafoglio"]
    if not p_roll.empty:
        st.caption(
            f"Su {len(p_roll)} finestre di {window} il rendimento annualizzato del portafoglio "
            f"è stato negativo nel {fmt_pct(float((p_roll < 0).mean()), 0)} dei casi "
            f"(minimo {fmt_pct(float(p_roll.min()))}, massimo {fmt_pct(float(p_roll.max()))})."
        )
with tabs[4]:
    ui.chart(charts.correlation_heatmap(metrics.correlation_matrix(md.monthly_returns), source=src))
    st.caption(
        "Correlazioni calcolate sull'intero periodo: nelle fasi di crisi possono cambiare in "
        "modo significativo (nel 2022 azioni e obbligazioni sono scese insieme)."
    )
with tabs[5]:
    contrib = contribution_table(port)
    ui.chart(charts.contribution_chart(contrib, source=src))
    st.caption(
        "Guadagno o perdita in euro generato da ciascuna classe di attivo, al lordo di costi e "
        "commissioni, che sono riportati a parte. La somma coincide con il risultato totale "
        f"({fmt_eur(port.final_value - port.total_invested, 0, sign=True)})."
    )
with tabs[6]:
    st.write(
        "Stesso portafoglio e stessi parametri, cambiando solo la regola di ribilanciamento. "
        "Ribilanciare spesso tiene il rischio vicino all'obiettivo ma genera costi e, con le "
        "imposte, anticipa la tassazione delle plusvalenze; le bande intervengono solo quando "
        "serve."
    )
    with st.spinner("Confronto delle regole…"):
        comparison = ui.rebalancing_comparison(weights, params)
    shown = comparison.assign(
        CAGR=comparison["CAGR"].map(lambda v: fmt_pct(v, 2)),
        Volatilità=comparison["Volatilità"].map(fmt_pct),
        **{
            "Max drawdown": comparison["Max drawdown"].map(fmt_pct),
            "Costi + imposte pagate": comparison["Costi + imposte pagate"].map(
                lambda v: fmt_eur(v, 0)
            ),
            "Valore netto se liquidato": comparison["Valore netto se liquidato"].map(
                lambda v: fmt_eur(v, 0)
            ),
        },
    )
    st.dataframe(shown, hide_index=True, width="stretch")
    st.caption(
        "Il «valore netto se liquidato» sottrae le imposte che si pagherebbero vendendo tutto "
        "alla fine (zero se le imposte sono disattivate). Il buy & hold lascia derivare i pesi: "
        "il rischio finale può essere molto diverso da quello del profilo."
    )

st.subheader("Tabella riassuntiva")
st.dataframe(analysis.metrics_table(bundle), hide_index=True, width="stretch", height=600)
st.download_button(
    "Scarica la tabella (CSV)",
    data=analysis.metrics_csv(bundle),
    file_name="backtest_metriche.csv",
    mime="text/csv",
    icon=":material/download:",
)

with st.expander("Storia disponibile per ciascuno strumento"):
    rows = [
        {
            "Classe di attivo": config.ASSET_CLASS_LABELS[key],
            "Ticker": config.INSTRUMENTS[key].ticker,
            "Primo prezzo disponibile": fmt_date(md.metadata.first_dates.get(key)),
            "Ultimo prezzo": fmt_date(md.metadata.last_dates.get(key)),
        }
        for key in config.ASSET_CLASSES
    ]
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.caption(
        f"Il backtest usa il periodo comune a tutti gli strumenti, dal "
        f"{fmt_date(md.common_start)}: la storia è vincolata dall'ETF più recente. Sono "
        "esclusi l'eventuale mese parziale iniziale e l'ultimo mese non ancora concluso."
    )

st.page_link(
    ui.PAGES["goals"], label="Vai agli obiettivi e al Monte Carlo", icon=":material/arrow_forward:"
)
