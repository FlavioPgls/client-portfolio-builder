"""Streamlit page: build a portfolio from scratch with stocks, ETFs, ETCs and single bonds."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from datetime import date
from typing import Any

import pandas as pd
import streamlit as st

from cpb import (
    analysis,
    bonds,
    builder,
    charts,
    config,
    custom_report,
    metrics,
    state,
    ui,
    universe,
)
from cpb.backtest import contribution_table
from cpb.formatting import fmt_date, fmt_eur, fmt_num, fmt_pct, fmt_pp, fmt_years

CACHE_TTL_S = 6 * 3600
FLASH = "cpb_free_flash"
HITS = "cpb_free_hits"
RUN = "cpb_free_run"
GOAL_PARAMS = "cpb_free_goal_params"
GOAL_RUN = "cpb_free_goal_run"
PDF = "cpb_free_pdf"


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


@st.cache_resource(show_spinner=False, max_entries=2)
def _load_curve(version: str) -> bonds.CurveData | None:
    return bonds.load_curve()


def _curve() -> bonds.CurveData | None:
    """ECB curve, reloaded automatically when the saved snapshot changes."""
    return _load_curve(ui.data_version())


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
    specs = builder.rows_to_bonds(rows)
    curve = _curve()
    fetched = builder.fetch_euro_prices(tickers, _history, _fx, specs, curve)
    if fetched.euro is None:
        return None, fetched.errors, None
    try:
        result = builder.analyse(instruments, weights, fetched.euro, profile, params, specs, curve)
    except ValueError as exc:
        return None, {}, str(exc)
    return result, {}, None


@st.cache_resource(ttl=CACHE_TTL_S, show_spinner=False, max_entries=8)
def _goal(
    rows_key: tuple, params_key: tuple, profile: str, goal_key: tuple
) -> analysis.GoalAnalysis | None:
    result, _, _ = _analyse(rows_key, params_key, profile)
    if result is None or not result.can_simulate_goals:
        return None
    return analysis.run_goal_analysis(
        result.md, result.weights, dict(goal_key), tax_rate=result.gain_tax_rate
    )


# ---------------------------------------------------------------------------
# Table state
# ---------------------------------------------------------------------------
def _editor_key() -> str:
    return f"cpb_free_editor_{state.free_version()}"


def _on_edit() -> None:
    """Commit the table edits to the session (edits are cumulative and idempotent)."""
    delta = st.session_state.get(_editor_key(), {})
    rows = state.free_rows()
    bond_label = universe.KINDS[universe.BOND_KIND]
    for idx, changes in delta.get("edited_rows", {}).items():
        i = int(idx)
        if 0 <= i < len(rows):
            changes = dict(changes)
            kind = changes.get(builder.COL_KIND)
            # the type of a single bond is fixed; other rows cannot become bonds
            if kind is not None and builder.is_bond_row(rows[i]) != (kind == bond_label):
                changes.pop(builder.COL_KIND)
                _flash(
                    "Il tipo «Obbligazione» è riservato ai titoli aggiunti dalla scheda "
                    "Obbligazione singola e non si può cambiare."
                )
            rows[i].update(changes)
    deleted = sorted({int(i) for i in delta.get("deleted_rows", [])}, reverse=True)
    for i in deleted:
        if 0 <= i < len(rows):
            rows.pop(i)
    state.set_free_rows(rows, structural=bool(deleted))


def _flash(message: str) -> None:
    st.session_state[FLASH] = message


def _add_bond(spec: bonds.BondSpec) -> None:
    """Value a bond on the ECB curve and append it to the table."""
    rows = state.free_rows()
    curve = _curve()
    if curve is None:
        st.error("La curva dei rendimenti BCE non è disponibile: obbligazioni non attive.")
        return
    if any(r[builder.COL_TICKER] == spec.ticker for r in rows):
        st.warning(f"{spec.display_name} è già nel portafoglio.")
        return
    if len(rows) >= universe.MAX_INSTRUMENTS:
        st.error(f"Puoi inserire al massimo {universe.MAX_INSTRUMENTS} strumenti.")
        return
    try:
        info = bonds.describe(bonds.value_bond(spec, curve))
    except ValueError as exc:
        st.error(f"Obbligazione non aggiunta: {exc}")
        return
    rows.append(builder.bond_to_row(spec, 0.0))
    state.set_free_rows(rows)
    msg = (
        f"Aggiunta {spec.display_name}. Stima al {info['date']}: prezzo secco "
        f"{fmt_num(float(info['clean']), 2)} (tel quel {fmt_num(float(info['price']), 2)}), "
        f"rendimento a scadenza {fmt_pct(float(info['ytm']), 2)} lordo e "
        f"{fmt_pct(float(info['ytm_net']), 2)} netto, duration "
        f"{fmt_num(float(info['duration']), 1)}. Assegna un peso."
    )
    if not spec.is_government and spec.extra_spread_bps <= 0:
        msg += (
            " Attenzione: con spread 0 la societaria è valutata come un titolo di Stato "
            "con rating AAA."
        )
    _flash(msg)
    st.rerun()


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
    "Scegli azioni, ETF, ETC e singole obbligazioni, assegna i pesi e verifica rendimento, "
    "rischio e coerenza con il profilo del cliente.",
)
profile = ui.require_profile()
st.caption(
    "I prezzi di azioni, ETF ed ETC vengono scaricati al momento da Yahoo Finance "
    "(rettificati per dividendi e split) e convertiti in euro. Le singole obbligazioni non "
    "hanno prezzi gratuiti: il loro prezzo è **stimato** dalla curva dei rendimenti BCE."
)

flash = st.session_state.pop(FLASH, None)
if flash:
    st.success(flash, icon=":material/check_circle:")

# 1. instruments ------------------------------------------------------------------
st.subheader("1. Scegli gli strumenti")
tab_search, tab_ticker, tab_bond, tab_model = st.tabs(
    [
        "Cerca per nome",
        "Inserisci il ticker",
        "Obbligazione singola",
        "Parti dal portafoglio modello",
    ]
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
with tab_bond:
    curve = _curve()
    if curve is None:
        st.warning("Curva dei rendimenti BCE non disponibile: obbligazioni non attive.")
    else:
        st.write(
            "Inserisci i dati del titolo (dal prospetto o dal sito della borsa). Il prezzo "
            "giornaliero viene **stimato** scontando cedole e rimborso sulle curve dei "
            "rendimenti dei titoli di Stato dell'area euro pubblicate dalla BCE: per BTP, "
            "Bonos, OAT e Bund lo spread del paese cambia con la scadenza e giorno per "
            "giorno; per le societarie si aggiunge alla curva AAA lo spread che indichi."
        )
        issuer_keys = list(bonds.ISSUERS)
        with st.form("free_bond"):
            c1, c2, c3 = st.columns(3)
            issuer = c1.selectbox(
                "Emittente", issuer_keys, format_func=lambda k: bonds.ISSUERS[k][0]
            )
            coupon = c2.number_input(
                "Cedola annua (%)",
                min_value=0.0,
                max_value=20.0,
                value=3.0,
                step=0.05,
                format="%.2f",
            )
            freq = c3.selectbox(
                "Pagamento cedole",
                list(bonds.FREQUENCIES),
                index=1,
                format_func=lambda k: bonds.FREQUENCIES[k],
            )
            issue = c1.date_input(
                "Data di emissione",
                value=date(2019, 3, 1),
                min_value=date(1990, 1, 1),
                max_value=curve.end.date(),
                format="DD/MM/YYYY",
            )
            maturity = c2.date_input(
                "Scadenza",
                value=date(2034, 3, 1),
                min_value=curve.end.date(),
                max_value=date(2076, 12, 31),
                format="DD/MM/YYYY",
            )
            spread = c3.number_input(
                "Spread aggiuntivo (punti base)",
                min_value=-200.0,
                max_value=2000.0,
                value=0.0,
                step=10.0,
                format="%.0f",
                help="Per una societaria è lo spread di credito ipotizzato sopra la curva "
                "dei titoli di Stato con rating AAA, vicina al Bund (es. 80-150 pb per un "
                "emittente investment grade). Per un titolo di Stato lascia 0: lo spread del "
                "paese è già incluso.",
            )
            isin = c1.text_input("ISIN (facoltativo)", max_chars=12)
            name = c2.text_input("Nome (facoltativo)", max_chars=60)
            add_bond = st.form_submit_button(
                "Aggiungi l'obbligazione", icon=":material/add:", type="primary"
            )
        st.caption(
            f"Curva BCE dal {fmt_date(curve.start)} al {fmt_date(curve.end)}: la storia "
            "parte dalla data di emissione (non prima di settembre 2004). Cedole fisse "
            "(annuali, semestrali o trimestrali; se il titolo nasce tra due date di stacco la "
            "prima cedola è ridotta in proporzione) e rimborso a 100 alla scadenza; titoli "
            "indicizzati, callable o con cedole variabili o crescenti non sono gestiti. ISIN e "
            "nome sono quelli che inserisci: l'app non li verifica."
        )
        if add_bond:
            try:
                spec = bonds.BondSpec(
                    issuer=issuer,
                    coupon=coupon / 100.0,
                    maturity=maturity,
                    issue_date=issue,
                    frequency=int(freq),
                    extra_spread_bps=spread,
                    isin=isin,
                    name=name,
                )
            except ValueError as exc:
                st.error(f"Dati non validi: {exc}")
            else:
                _add_bond(spec)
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
    for key in (RUN, GOAL_RUN, PDF):
        st.session_state.pop(key, None)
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
has_bonds = result.bonds is not None
st.caption(
    "Dati reali Yahoo Finance in euro"
    + (" e prezzi stimati delle obbligazioni (curva BCE)" if has_bonds else "")
    + f" · periodo {fmt_date(md.start)} – {fmt_date(md.end)} "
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
source = "Fonte: elaborazioni su prezzi rettificati Yahoo Finance convertiti in euro" + (
    " e su prezzi teorici dalla curva BCE" if has_bonds else ""
)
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
            result.correlation().rename(index=labels),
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
if result.bonds is not None:
    st.markdown("##### Obbligazioni singole: prezzi stimati")
    st.dataframe(
        result.bonds,
        hide_index=True,
        width="stretch",
        column_config={
            "Cedola": st.column_config.NumberColumn(format="percent"),
            "Prezzo secco": st.column_config.NumberColumn(format="%.2f"),
            "Rateo": st.column_config.NumberColumn(format="%.2f"),
            "Prezzo tel quel": st.column_config.NumberColumn(format="%.2f"),
            "Rendimento lordo": st.column_config.NumberColumn(format="percent"),
            "Rendimento netto": st.column_config.NumberColumn(format="percent"),
            "Duration modificata": st.column_config.NumberColumn(format="%.1f"),
            "Spread AAA (pb)": st.column_config.NumberColumn(format="%.0f"),
            "Spread aggiuntivo (pb)": st.column_config.NumberColumn(format="%.0f"),
        },
    )
    st.caption(
        "Stime del modello, non quotazioni, all'ultimo giorno delle curve BCE. Prezzi per 100 "
        "di nominale: il secco è quello quotato in borsa, il tel quel aggiunge il rateo "
        "(ACT/ACT). Rendimento a scadenza lordo e netto delle imposte (12,5% titoli di Stato, "
        "26% societarie, anche sul guadagno a scadenza). Spread in punti base sulla curva "
        "AAA alla scadenza del titolo. Il prezzo reale può differire (liquidità, offerta "
        "del singolo titolo)."
    )
with st.expander("Come funziona e quali sono i limiti"):
    st.markdown(
        """
- **Prezzi**: chiusure rettificate Yahoo Finance (dividendi reinvestiti, split), convertite
  in euro con il cambio Yahoo dello stesso giorno. Il periodo è quello comune a tutti gli
  strumenti, a mesi interi.
- **Obbligazioni singole**: prezzo *teorico*. Ogni giorno cedole e rimborso sono scontati
  sulle curve dei rendimenti dei titoli di Stato dell'area euro pubblicate dalla BCE
  (modello di Svensson, dal settembre 2004): quella di tutti i titoli e quella dei soli AAA.
  Lo spread del paese sulla curva AAA parte dal rendimento a 10 anni del paese (dato
  mensile BCE) e cambia con la scadenza e giorno per giorno, seguendo la distanza tra le
  due curve, cioè il premio per il rischio sovrano dell'area euro: un BTP a 2 anni paga
  meno spread di uno a 30. Le societarie usano la curva AAA più lo spread indicato. Prima
  cedola ridotta in proporzione, rateo ACT/ACT, cedole incassate reinvestite nel titolo.
  Verifica con due ETF sui BTP (maggio 2024 – novembre 2026): correlazione mensile 0,98;
  sul BTP 2028 il rendimento annuo stimato coincide con quello dell'ETF al lordo dei costi
  (3,3%), che il modello precedente sovrastimava di 0,2 punti; sui 10 anni resta uno scarto
  di circa 0,3 punti l'anno. Limiti: niente liquidità né rischio di insolvenza oltre allo
  spread, spread delle societarie costante, niente titoli indicizzati o con cedole variabili.
- **Tipo e categoria** sono proposti dal nome dello strumento: vanno controllati. La
  categoria determina la quota azionaria usata nella verifica del profilo.
- **Imposte (se attive)**: 26% sulle plusvalenze realizzate e sui proventi, 12,5% sulla
  quota di titoli di Stato indicata; dividendi e cedole tassati all'incasso; sulle azioni
  estere prima la ritenuta del paese d'origine, poi il 26% sul netto; le minusvalenze
  vanno nello zainetto fiscale per 4 anni e compensano solo plusvalenze di azioni,
  obbligazioni ed ETC (non degli ETF); bollo 0,20% annuo. Stima semplificata: non considera
  crediti d'imposta, rimborsi di ritenute eccedenti, il disaggio di emissione o la
  tassazione dei proventi reinvestiti negli ETF ad accumulazione, che avviene alla vendita.
- **TER**: già incluso nei prezzi degli ETF, non viene sottratto di nuovo.
- **Rischio di cambio**: la verifica considera la valuta di negoziazione; un ETF globale
  quotato in euro resta comunque esposto alle valute dei titoli che contiene.
- **Sopravvivenza**: si analizzano solo titoli oggi quotati; i risultati passati di una
  selezione fatta oggi sono ottimistici (survivorship e hindsight bias).
"""
    )

# 5. goals --------------------------------------------------------------------------
st.divider()
st.subheader("5. Obiettivi: simulazione Monte Carlo")
goal_res: analysis.GoalAnalysis | None = None
if not result.can_simulate_goals:
    st.info(
        f"La simulazione ricampiona i rendimenti mensili del portafoglio e richiede almeno "
        f"{builder.MIN_GOAL_MONTHS // 12} anni di storia comune: ora ce ne sono "
        f"{result.goal_months} mesi. Lo strumento con la storia più breve è "
        f"{result.limiting_ticker}: sostituiscilo o, se limita il periodo il confronto, "
        "disattiva il confronto con il modello.",
        icon=":material/hourglass_empty:",
    )
else:
    gp = {
        **analysis.GOAL_DEFAULTS,
        "initial_capital": float(params["initial_capital"]),
        "monthly_contribution": float(params["monthly_contribution"]),
        **st.session_state.get(GOAL_PARAMS, {}),
    }
    with st.form("free_goal"):
        c1, c2, c3 = st.columns(3)
        g_capital = c1.number_input(
            "Capitale iniziale (€)",
            min_value=0.0,
            max_value=100_000_000.0,
            value=float(gp["initial_capital"]),
            step=5_000.0,
            format="%.0f",
        )
        g_pac = c1.number_input(
            "Versamento mensile (€)",
            min_value=0.0,
            max_value=1_000_000.0,
            value=float(gp["monthly_contribution"]),
            step=100.0,
            format="%.0f",
        )
        g_years = c2.number_input(
            "Orizzonte (anni)",
            min_value=1,
            max_value=50,
            value=int(gp["horizon_years"]),
            step=1,
        )
        g_goal = c2.number_input(
            "Obiettivo (€)",
            min_value=1_000.0,
            max_value=1_000_000_000.0,
            value=float(gp["goal"]),
            step=10_000.0,
            format="%.0f",
        )
        g_infl = c3.number_input(
            "Inflazione attesa (%)",
            min_value=0.0,
            max_value=10.0,
            value=round(100 * float(gp["inflation"]), 2),
            step=0.25,
            format="%.2f",
        )
        g_haircut = c3.number_input(
            "Riduzione prudenziale del rendimento (punti %)",
            min_value=0.0,
            max_value=5.0,
            value=round(100 * float(gp["haircut"]), 2),
            step=0.25,
            format="%.2f",
            help="Sottratta al rendimento medio storico: i rendimenti passati di una "
            "selezione fatta oggi tendono a essere ottimistici.",
        )
        run_goal = st.form_submit_button("Simula", type="primary", icon=":material/insights:")
    if run_goal:
        if g_capital == 0 and g_pac == 0:
            st.error("Inserisci un capitale iniziale o un versamento mensile.")
        else:
            st.session_state[GOAL_PARAMS] = {
                "initial_capital": g_capital,
                "monthly_contribution": g_pac,
                "horizon_years": int(g_years),
                "goal": g_goal,
                "inflation": g_infl / 100.0,
                "haircut": g_haircut / 100.0,
            }
            st.session_state[GOAL_RUN] = True
    if st.session_state.get(GOAL_RUN):
        goal_params = {
            **analysis.GOAL_DEFAULTS,
            **st.session_state[GOAL_PARAMS],
            "apply_taxes": bool(params["apply_taxes"]),
        }
        with st.spinner("Simulazione in corso…"):
            goal_res = _goal(
                rows_key,
                tuple(sorted(params.items())),
                profile,
                tuple(sorted(goal_params.items())),
            )
    if goal_res is not None:
        gr = goal_res.result
        gc = gr.config
        st.caption(
            f"{fmt_num(gc.n_paths, 0)} percorsi · bootstrap a blocchi dei "
            f"{goal_res.history_months} rendimenti mensili del portafoglio"
            + (f" · imposte stimate al {fmt_pct(gc.tax_rate)} e bollo" if gc.tax_rate else "")
            + "."
        )
        k = st.columns(4)
        k[0].metric("Probabilità (nominale)", fmt_pct(gr.prob_nominal, 0), border=True)
        k[1].metric("Probabilità (reale)", fmt_pct(gr.prob_real, 0), border=True)
        k[2].metric("Mediana finale", fmt_eur(gr.median_final, 0), border=True)
        k[3].metric("Totale versato", fmt_eur(gc.total_contributed, 0), border=True)
        if goal_res.history_months < 120:
            st.warning(
                f"Solo {goal_res.history_months} mesi di storia: i percorsi simulati "
                "potrebbero non includere fasi di mercato sfavorevoli. Considera il "
                "risultato ottimistico.",
                icon=":material/warning:",
            )
        ui.chart(charts.fan_chart(gr.percentiles_nominal, gc.goal, real=False))
        with st.container(border=True):
            st.markdown("##### In parole semplici")
            for line in analysis.plain_language_summary(goal_res):
                st.markdown(f"- {line}")

# 6. report -------------------------------------------------------------------------
st.divider()
st.subheader("6. Report PDF")
c1, c2 = st.columns([3, 1], vertical_alignment="bottom")
client = c1.text_input("Nome del cliente (fittizio)", value="", max_chars=60)
pdf_key = (rows_key, tuple(sorted(params.items())), profile, client, goal_res is not None)
if c2.button("Prepara il report", icon=":material/picture_as_pdf:", width="stretch"):
    with st.spinner("Preparo il PDF…"):
        inputs = custom_report.default_inputs(result, profile, params, goal_res, client)
        st.session_state[PDF] = (pdf_key, custom_report.build_custom_report(inputs))
stored = st.session_state.get(PDF)
if stored and stored[0] == pdf_key:
    st.download_button(
        "Scarica il report PDF",
        stored[1],
        file_name="portafoglio_personalizzato.pdf",
        mime="application/pdf",
        icon=":material/download:",
        type="primary",
    )
st.caption(
    "Il report contiene composizione, verifica di coerenza, backtest con il confronto, "
    "la simulazione degli obiettivi (se eseguita), rischi, metodologia e glossario."
)
ui.disclaimer()
