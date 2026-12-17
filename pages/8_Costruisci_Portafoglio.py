"""Streamlit page: build a portfolio from scratch with stocks, ETFs and ETCs."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from typing import Any

import pandas as pd
import streamlit as st

from cpb import builder, charts, config, metrics, state, ui, universe
from cpb.backtest import contribution_table
from cpb.formatting import fmt_date, fmt_eur, fmt_pct, fmt_pp, fmt_years

CACHE_TTL_S = 6 * 3600
FLASH = "cpb_free_flash"
HITS = "cpb_free_hits"
RUN = "cpb_free_run"


# ---------------------------------------------------------------------------
# Cached network calls (exceptions are not cached: a failed download is retried)
# ---------------------------------------------------------------------------
@st.cache_data(ttl=CACHE_TTL_S, show_spinner=False, max_entries=200)
def _history(ticker: str) -> universe.PriceHistory:
    return universe.download_history(ticker)


@st.cache_data(ttl=CACHE_TTL_S, show_spinner=False, max_entries=20)
def _fx(iso: str) -> pd.Series:
    return universe.download_fx(iso)


@st.cache_data(ttl=3600, show_spinner=False, max_entries=100)
def _search(query: str) -> list[universe.SearchHit]:
    return universe.search_instruments(query)


@st.cache_resource(ttl=CACHE_TTL_S, show_spinner=False, max_entries=8)
def _analyse(
    rows_key: tuple[tuple[tuple[str, Any], ...], ...], params_key: tuple, profile: str
) -> tuple[builder.BuilderResult | None, dict[str, str], str | None]:
    """Download (cached) and analyse; returns (result, download errors, other error)."""
    rows = [dict(r) for r in rows_key]
    params = dict(params_key)
    instruments, weights = builder.rows_to_portfolio(rows)
    tickers = [t for t, w in weights.items() if w > 0]
    if params["compare_model"]:
        tickers += list(universe.model_weights_by_ticker(profile))
    fetched = builder.fetch_euro_prices(tickers, _history, _fx)
    if fetched.euro is None:
        return None, fetched.errors, None
    try:
        result = builder.analyse(instruments, weights, fetched.euro, profile, params)
    except ValueError as exc:
        return None, {}, str(exc)
    return result, {}, None


# ---------------------------------------------------------------------------
# Table state
# ---------------------------------------------------------------------------
def _editor_key() -> str:
    return f"cpb_free_editor_{state.free_version()}"


def _on_edit() -> None:
    """Commit the table edits to the session (edits are cumulative and idempotent)."""
    delta = st.session_state.get(_editor_key(), {})
    rows = state.free_rows()
    for idx, changes in delta.get("edited_rows", {}).items():
        i = int(idx)
        if 0 <= i < len(rows):
            rows[i].update(changes)
    deleted = sorted({int(i) for i in delta.get("deleted_rows", [])}, reverse=True)
    for i in deleted:
        if 0 <= i < len(rows):
            rows.pop(i)
    state.set_free_rows(rows, structural=bool(deleted))


def _flash(message: str) -> None:
    st.session_state[FLASH] = message


def _add_instrument(ticker: str, hit: universe.SearchHit | None = None) -> None:
    """Validate a ticker by downloading its prices, then append it to the table."""
    ticker = ticker.strip().upper()
    rows = state.free_rows()
    if not ticker:
        st.warning("Inserisci un ticker.")
        return
    if any(r[builder.COL_TICKER] == ticker for r in rows):
        st.warning(f"{ticker} è già nel portafoglio.")
        return
    if len(rows) >= universe.MAX_INSTRUMENTS:
        st.error(f"Puoi inserire al massimo {universe.MAX_INSTRUMENTS} strumenti.")
        return
    with st.spinner(f"Verifico i prezzi di {ticker} su Yahoo Finance…"):
        try:
            h = _history(ticker)
        except universe.DownloadError as exc:
            st.error(f"Strumento non aggiunto: {exc}. Controlla il ticker (es. ENI.MI, AAPL).")
            return
    if hit is not None:
        inst = universe.suggest_instrument(
            ticker, hit.name, hit.quote_type, h.currency, hit.exchange or h.exchange
        )
    else:
        inst = universe.suggest_instrument(ticker, h.name, h.quote_type, h.currency, h.exchange)
    rows.append(builder.instrument_to_row(inst, 0.0))
    state.set_free_rows(rows)
    first = fmt_date(h.adj_close.first_valid_index())
    _flash(
        f"Aggiunto {inst.name} ({ticker}), prezzi dal {first}. Controlla tipo e categoria "
        "proposti e assegna un peso."
    )
    st.rerun()


# ---------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------
ui.setup_page("Costruisci il portafoglio")
ui.page_header(
    "Costruisci il tuo portafoglio",
    "Scegli azioni, ETF ed ETC, assegna i pesi e verifica rendimento, rischio e coerenza con "
    "il profilo del cliente.",
)
profile = ui.require_profile()
st.caption(
    "I prezzi vengono scaricati al momento da Yahoo Finance (rettificati per dividendi e "
    "split) e convertiti in euro. Le singole obbligazioni non sono ancora disponibili: per "
    "la parte obbligazionaria usa ETF."
)

flash = st.session_state.pop(FLASH, None)
if flash:
    st.success(flash, icon=":material/check_circle:")

# 1. instruments ------------------------------------------------------------------
st.subheader("1. Scegli gli strumenti")
tab_search, tab_ticker, tab_model = st.tabs(
    ["Cerca per nome", "Inserisci il ticker", "Parti dal portafoglio modello"]
)
with tab_search:
    with st.form("free_search", border=False):
        c1, c2 = st.columns([4, 1], vertical_alignment="bottom")
        query = c1.text_input(
            "Nome, ticker o ISIN",
            placeholder="es. Intesa Sanpaolo, Vanguard FTSE All-World, IE00B4L5Y983",
        )
        searched = c2.form_submit_button("Cerca", icon=":material/search:", width="stretch")
    if searched:
        try:
            st.session_state[HITS] = _search(query)
        except universe.DownloadError as exc:
            st.session_state[HITS] = []
            st.error(f"{exc}. Riprova tra poco oppure inserisci direttamente il ticker.")
        if not st.session_state[HITS]:
            st.info("Nessuna azione o ETF trovato. Prova con un altro nome o con il ticker.")
    hits: list[universe.SearchHit] = st.session_state.get(HITS, [])
    if hits:
        c1, c2 = st.columns([4, 1], vertical_alignment="bottom")
        choice = c1.selectbox("Risultati", hits, format_func=lambda h: h.label)
        if c2.button("Aggiungi", icon=":material/add:", width="stretch", type="primary"):
            _add_instrument(choice.symbol, choice)
with tab_ticker:
    with st.form("free_ticker", border=False):
        c1, c2 = st.columns([4, 1], vertical_alignment="bottom")
        typed = c1.text_input("Ticker Yahoo Finance", placeholder="es. ENI.MI, AAPL, VWCE.DE")
        add_typed = c2.form_submit_button("Aggiungi", icon=":material/add:", width="stretch")
    st.caption(
        "Suffissi: .MI Borsa Italiana, .DE Xetra, .PA Parigi, .AS Amsterdam, .L Londra; "
        "nessun suffisso per le azioni USA."
    )
    if add_typed:
        _add_instrument(typed)
with tab_model:
    st.write(
        f"Carica i sei ETF del portafoglio modello **{profile}** con i loro pesi, poi "
        "modificalo aggiungendo o togliendo strumenti."
    )
    if st.button("Carica il portafoglio modello", icon=":material/upload:"):
        state.set_free_rows(builder.model_rows(profile))
        _flash(f"Caricato il portafoglio modello {profile}.")
        st.rerun()

# 2. table ------------------------------------------------------------------------
st.subheader("2. Controlla tipo, categoria e pesi")
rows = state.free_rows()
if not rows:
    st.info(
        "Il portafoglio è vuoto: cerca uno strumento, inserisci un ticker oppure parti dal "
        "portafoglio modello.",
        icon=":material/playlist_add:",
    )
    ui.disclaimer(compact=True)
    st.stop()

table = pd.DataFrame(rows, columns=list(builder.ROW_COLUMNS))
st.data_editor(
    table,
    key=_editor_key(),
    on_change=_on_edit,
    num_rows="delete",
    hide_index=True,
    width="stretch",
    disabled=[builder.COL_TICKER, builder.COL_NAME, builder.COL_CURRENCY],
    column_config={
        builder.COL_TICKER: st.column_config.TextColumn(width="small"),
        builder.COL_NAME: st.column_config.TextColumn(width="medium"),
        builder.COL_KIND: st.column_config.SelectboxColumn(
            options=list(universe.KINDS.values()),
            required=True,
            help="Determina la tassazione: le plusvalenze di azioni ed ETC compensano le "
            "minusvalenze, quelle degli ETF no.",
        ),
        builder.COL_CATEGORY: st.column_config.SelectboxColumn(
            options=list(universe.CATEGORIES),
            required=True,
            help="Proposta in automatico dal nome: correggila se serve.",
        ),
        builder.COL_CURRENCY: st.column_config.TextColumn(
            width="small", help="Valuta di negoziazione: i prezzi sono convertiti in euro."
        ),
        builder.COL_GOVT: st.column_config.NumberColumn(
            min_value=0.0,
            max_value=100.0,
            step=5.0,
            format="%.0f",
            help="Quota di titoli di Stato italiani o della white list, tassata al 12,5%.",
        ),
        builder.COL_WHT: st.column_config.NumberColumn(
            min_value=0.0,
            max_value=50.0,
            step=1.0,
            format="%.0f",
            help="Ritenuta del paese d'origine sui dividendi delle azioni estere (USA: 15% "
            "con il modulo W-8BEN). Sul netto si applica il 26% italiano.",
        ),
        builder.COL_WEIGHT: st.column_config.NumberColumn(
            min_value=0.0, max_value=100.0, step=0.5, format="%.2f"
        ),
    },
)
rows = state.free_rows()
total = builder.rows_total(rows)
c1, c2, c3, c4 = st.columns([2, 1, 1, 1], vertical_alignment="center")
ok_total = abs(total - 1.0) <= builder.WEIGHT_SUM_TOLERANCE
c1.markdown(
    f"**Totale pesi: {fmt_pct(total, 2)}**"
    + ("" if ok_total else " · deve essere 100%")
    + f" · {len(rows)} strumenti"
)
if c2.button("Porta a 100%", icon=":material/percent:", width="stretch", disabled=total <= 0):
    state.set_free_rows(builder.rescale_rows(rows))
    st.rerun()
if c3.button("Pesi uguali", icon=":material/balance:", width="stretch"):
    state.set_free_rows(builder.rescale_rows(rows, equal=True))
    st.rerun()
if c4.button("Svuota", icon=":material/delete:", width="stretch"):
    state.set_free_rows([])
    st.session_state.pop(RUN, None)
    st.rerun()
st.caption("Per togliere uno strumento selezionalo nella tabella e premi il cestino.")

# 3. parameters -------------------------------------------------------------------
st.subheader("3. Parametri dell'analisi")
params = state.free_params()
with st.form("free_params"):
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
        "Costi di transazione (punti base)",
        min_value=0.0,
        max_value=200.0,
        value=float(params["tc_bps"]),
        step=5.0,
        format="%.0f",
    )
    band_pp = c3.number_input(
        "Banda di tolleranza (punti %, solo «A bande»)",
        min_value=1.0,
        max_value=20.0,
        value=round(100 * float(params["band_threshold"]), 1),
        step=1.0,
        format="%.0f",
    )
    apply_taxes = c3.toggle(
        "Imposte italiane semplificate",
        value=bool(params["apply_taxes"]),
        help="26% su plusvalenze, dividendi e cedole (12,5% sulla quota di titoli di Stato), "
        "ritenuta estera sui dividendi, minusvalenze compensabili per 4 anni solo con "
        "plusvalenze di azioni ed ETC, bollo 0,20% annuo.",
    )
    compare = st.toggle(
        f"Confronta con il portafoglio modello {profile} sullo stesso periodo",
        value=bool(params["compare_model"]),
        help="Il confronto richiede i prezzi degli ETF del modello: se i tuoi strumenti "
        "hanno una storia più lunga, il periodo si accorcia.",
    )
    submitted = st.form_submit_button(
        "Analizza il portafoglio", type="primary", icon=":material/analytics:"
    )
if submitted:
    state.set_free_params(
        {
            "initial_capital": capital,
            "monthly_contribution": pac,
            "rebalancing": rebalancing,
            "tc_bps": tc,
            "band_threshold": band_pp / 100.0,
            "apply_taxes": apply_taxes,
            "compare_model": compare,
        }
    )
    st.session_state[RUN] = True
    params = state.free_params()

if not st.session_state.get(RUN):
    ui.disclaimer(compact=True)
    st.stop()

# 4. results ----------------------------------------------------------------------
instruments, weights = builder.rows_to_portfolio(rows)
problems = builder.validate_weights(weights)
if problems:
    for p in problems:
        st.error(p, icon=":material/error:")
    st.stop()

rows_key = tuple(tuple(sorted(r.items())) for r in rows)
with st.spinner("Scarico i prezzi e calcolo il backtest…"):
    result, errors, error = _analyse(rows_key, tuple(sorted(params.items())), profile)
if errors:
    st.error(
        "Download non riuscito per: "
        + "; ".join(f"{k} ({v})" for k, v in errors.items())
        + ". Riprova tra qualche minuto o rimuovi lo strumento.",
        icon=":material/cloud_off:",
    )
    st.stop()
if error or result is None:
    st.error(error or "Analisi non riuscita.", icon=":material/error:")
    st.stop()

st.divider()
st.header("Risultati")
md = result.md
st.caption(
    f"Dati reali Yahoo Finance in euro · periodo {fmt_date(md.start)} – {fmt_date(md.end)} "
    f"({fmt_years(md.n_years)}, {len(md.monthly_returns)} mesi completi)."
)
for note in result.notes:
    st.caption(f"• {note}")

# suitability
report = result.suitability
box = {"ok": st.success, "warning": st.warning, "fail": st.error}[report.status]
icon = {"ok": ":material/verified:", "warning": ":material/report:", "fail": ":material/block:"}
box(f"**{report.verdict}**", icon=icon[report.status])
STATUS_STYLE = {
    "ok": ("green", ":material/check_circle:"),
    "warning": ("orange", ":material/warning:"),
    "fail": ("red", ":material/cancel:"),
}
for check in report.checks:
    color, check_icon = STATUS_STYLE[check.status]
    st.markdown(f":{color}[{check_icon} **{check.title}: {check.label}**]  \n{check.detail}")
st.caption(
    "Verifica indicativa ispirata alla logica di adeguatezza MiFID II: non sostituisce la "
    "valutazione di un consulente abilitato. Le soglie su concentrazione, cambio e storia "
    "sono ipotesi della demo."
)

# headline metrics
s, ms = result.summary, result.model_summary
cols = st.columns(4)


def _delta(value: float, model_value: float | None) -> str | None:
    return None if model_value is None else f"{fmt_pp(value - model_value)} vs modello"


cols[0].metric(
    "Rendimento annuo (CAGR)",
    fmt_pct(s.cagr, 2),
    _delta(s.cagr, ms.cagr if ms else None),
)
cols[1].metric(
    "Volatilità annua",
    fmt_pct(s.volatility),
    _delta(s.volatility, ms.volatility if ms else None),
    delta_color="inverse",
)
cols[2].metric(
    "Massimo drawdown",
    fmt_pct(s.drawdown.max_drawdown),
    _delta(s.drawdown.max_drawdown, ms.drawdown.max_drawdown if ms else None),
)
cols[3].metric("Valore finale", fmt_eur(result.portfolio.final_value, 0))

series = {"Il tuo portafoglio": result.portfolio.values}
dd = {"Il tuo portafoglio": metrics.drawdown_series(result.portfolio.twr_index)}
if result.model is not None:
    series[str(result.model_name)] = result.model.values
    dd[str(result.model_name)] = metrics.drawdown_series(result.model.twr_index)
source = "Fonte: elaborazioni su prezzi rettificati Yahoo Finance convertiti in euro"
ui.chart(charts.value_chart(series, invested=result.portfolio.invested, source=source))
ui.chart(charts.drawdown_chart(dd, source=source))

c1, c2 = st.columns(2)
with c1:
    ui.chart(
        charts.allocation_bar(
            result.categories, "Composizione per categoria", colors=charts.CATEGORY_COLORS
        )
    )
with c2:
    labels = {t: i.name for t, i in result.instruments.items()}
    colors = {t: charts.CATEGORY_COLORS[i.category] for t, i in result.instruments.items()}
    ui.chart(
        charts.allocation_bar(
            result.weights, "Composizione per strumento", labels=labels, colors=colors
        )
    )

st.subheader("Metriche a confronto")
st.dataframe(result.metrics_table(), hide_index=True, width="stretch", height=560)
csv = result.metrics_table(formatted=False).to_csv(index=False, sep=";", decimal=",")
st.download_button(
    "Scarica le metriche (CSV)",
    csv.encode("utf-8-sig"),
    file_name="metriche_portafoglio_libero.csv",
    mime="text/csv",
    icon=":material/download:",
)
st.caption(
    f"Sharpe e Sortino calcolati con tasso privo di rischio {fmt_pct(result.rf, 2)}: "
    f"{result.rf_note}. Rendimenti time-weighted, al netto di costi"
    + (", imposte e bollo." if params["apply_taxes"] else " (imposte escluse).")
)

contrib = contribution_table(result.portfolio, labels)
ui.chart(charts.contribution_chart(contrib, source=source, title="Contributo al risultato (€)"))
if len(result.weights) >= 2:
    ui.chart(
        charts.correlation_heatmap(
            result.correlation().rename(index=labels, columns=labels),
            source=source,
            title="Correlazioni tra gli strumenti (rendimenti mensili)",
        )
    )

st.subheader("Strumenti e trattamento fiscale")
st.dataframe(
    result.instruments_table(),
    hide_index=True,
    width="stretch",
    column_config={
        "Peso": st.column_config.NumberColumn(format="percent"),
        "Aliquota plusvalenze": st.column_config.NumberColumn(format="percent"),
        "Aliquota proventi": st.column_config.NumberColumn(format="percent"),
    },
)
with st.expander("Come funziona e quali sono i limiti"):
    st.markdown(
        """
- **Prezzi**: chiusure rettificate Yahoo Finance (dividendi reinvestiti, split), convertite
  in euro con il cambio Yahoo dello stesso giorno. Il periodo è quello comune a tutti gli
  strumenti, a mesi interi.
- **Tipo e categoria** sono proposti dal nome dello strumento: vanno controllati. La
  categoria determina la quota azionaria usata nella verifica del profilo.
- **Imposte (se attive)**: 26% sulle plusvalenze realizzate e sui proventi, 12,5% sulla
  quota di titoli di Stato indicata; dividendi e cedole tassati all'incasso; sulle azioni
  estere prima la ritenuta del paese d'origine, poi il 26% sul netto; le minusvalenze
  vanno nello zainetto fiscale per 4 anni e compensano solo plusvalenze di azioni ed ETC
  (non degli ETF); bollo 0,20% annuo. Stima semplificata: non considera crediti d'imposta,
  rimborsi di ritenute eccedenti o la tassazione dei proventi reinvestiti negli ETF ad
  accumulazione, che avviene alla vendita.
- **TER**: già incluso nei prezzi degli ETF, non viene sottratto di nuovo.
- **Rischio di cambio**: la verifica considera la valuta di negoziazione; un ETF globale
  quotato in euro resta comunque esposto alle valute dei titoli che contiene.
- **Sopravvivenza**: si analizzano solo titoli oggi quotati; i risultati passati di una
  selezione fatta oggi sono ottimistici (survivorship e hindsight bias).
"""
    )
ui.disclaimer()
