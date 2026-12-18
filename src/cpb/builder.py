"""Custom-portfolio analysis: from instruments chosen by the user to backtest and suitability.

Pure functions (no Streamlit, no network): the page downloads prices through ``universe``
and passes them here. Single bonds have no market prices: they are valued from the ECB
yield curve (``cpb.bonds``) and then treated like any other instrument. The same backtest
engine of the model portfolios is used, with per-instrument tax rules and, when taxes are
on, dividends and coupons taxed when paid. Optionally the model portfolio of the client's
profile is backtested on exactly the same dates, with the same rules, for a like-for-like
comparison.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

import pandas as pd

from cpb import bonds, config, metrics, taxes
from cpb.analysis import _metric_rows
from cpb.backtest import BacktestConfig, BacktestResult, run_backtest
from cpb.data import DataMetadata, MarketData, build_market_data
from cpb.formatting import fmt_date
from cpb.suitability import SuitabilityReport, assess, category_shares
from cpb.universe import (
    BOND_KIND,
    KINDS,
    MAX_INSTRUMENTS,
    CustomInstrument,
    DownloadError,
    EuroPrices,
    PriceHistory,
    assemble_eur,
    model_instruments,
    model_weights_by_ticker,
    required_fx,
    with_currency,
    yields_on_index,
)

CASH_TICKER = config.INSTRUMENTS[config.CASH].ticker
WEIGHT_SUM_TOLERANCE = 0.001
# The goal simulation resamples the portfolio's own monthly returns: with a short history
# (a few good years) it would promise near-certain outcomes, so it needs at least 5 years.
MIN_GOAL_MONTHS = 60

BUILDER_DEFAULTS: dict[str, Any] = {
    "initial_capital": config.DEFAULT_INITIAL_CAPITAL,
    "monthly_contribution": 0.0,
    "rebalancing": config.DEFAULT_REBALANCING,
    "tc_bps": config.DEFAULT_TC_BPS,
    "band_threshold": 0.05,
    "apply_taxes": False,
    "compare_model": True,
}


# ---------------------------------------------------------------------------
# Input validation
# ---------------------------------------------------------------------------
def validate_weights(weights: Mapping[str, float]) -> list[str]:
    """Blocking problems of the weights (empty list if the portfolio can be analysed)."""
    problems: list[str] = []
    positive = {t: w for t, w in weights.items() if w > 0}
    if not positive:
        problems.append("Aggiungi almeno uno strumento con peso maggiore di zero.")
    if len(weights) > MAX_INSTRUMENTS:
        problems.append(f"Puoi inserire al massimo {MAX_INSTRUMENTS} strumenti.")
    if any(w < 0 for w in weights.values()):
        problems.append("I pesi non possono essere negativi (vendite allo scoperto escluse).")
    total = sum(weights.values())
    if positive and abs(total - 1.0) > WEIGHT_SUM_TOLERANCE:
        problems.append(f"I pesi sommano a {total:.1%} invece che a 100%.".replace(".", ","))
    return problems


def normalize_weights(weights: Mapping[str, float]) -> dict[str, float]:
    """Scale positive weights so that they sum to one (negative weights set to zero)."""
    clean = {t: max(float(w), 0.0) for t, w in weights.items()}
    total = sum(clean.values())
    if total <= 0:
        return clean
    return {t: w / total for t, w in clean.items()}


# ---------------------------------------------------------------------------
# Table rows <-> instruments (the page edits plain dicts)
# ---------------------------------------------------------------------------
COL_TICKER = "Ticker"
COL_NAME = "Nome"
COL_KIND = "Tipo"
COL_CATEGORY = "Categoria"
COL_CURRENCY = "Valuta"
COL_GOVT = "Titoli di Stato (%)"
COL_WHT = "Ritenuta estera (%)"
COL_WEIGHT = "Peso (%)"
BOND_KEY = "_bond"  # hidden row field holding the ``BondSpec`` of a single bond
ROW_COLUMNS: tuple[str, ...] = (
    COL_TICKER,
    COL_NAME,
    COL_WEIGHT,
    COL_KIND,
    COL_CATEGORY,
    COL_CURRENCY,
    COL_GOVT,
    COL_WHT,
)
KIND_BY_LABEL: dict[str, str] = {label: key for key, label in KINDS.items()}


def instrument_to_row(inst: CustomInstrument, weight: float = 0.0) -> dict[str, Any]:
    """Table row of an instrument (percentages as numbers from 0 to 100)."""
    return {
        COL_TICKER: inst.ticker,
        COL_NAME: inst.name,
        COL_KIND: KINDS[inst.kind],
        COL_CATEGORY: inst.category,
        COL_CURRENCY: inst.currency,
        COL_GOVT: round(100.0 * inst.govt_bond_share, 1),
        COL_WHT: round(100.0 * inst.foreign_withholding, 1),
        COL_WEIGHT: round(100.0 * weight, 2),
    }


def bond_to_row(spec: bonds.BondSpec, weight: float = 0.0) -> dict[str, Any]:
    """Table row of a single bond (the specification travels in a hidden field)."""
    inst = CustomInstrument(
        ticker=spec.ticker,
        name=spec.display_name,
        kind=BOND_KIND,
        category="Obbligazionario",
        currency="EUR",
        exchange="Stima BCE",
        govt_bond_share=1.0 if spec.is_government else 0.0,
    )
    return {**instrument_to_row(inst, weight), BOND_KEY: spec}


def bond_spec(value: object) -> bonds.BondSpec | None:
    """The ``BondSpec`` stored in a table row, ``None`` if the row is not a single bond.

    A specification created before a deploy belongs to the previous ``BondSpec`` class (the
    app imports its modules again when the code changes, see ``ui.reload_if_code_changed``):
    it is rebuilt with the current class from its fields.
    """
    if isinstance(value, bonds.BondSpec):
        return value
    if not (dataclasses.is_dataclass(value) and type(value).__name__ == "BondSpec"):
        return None
    names = {f.name for f in dataclasses.fields(bonds.BondSpec) if f.init}
    fields = {f.name: getattr(value, f.name) for f in dataclasses.fields(value) if f.name in names}
    try:
        return bonds.BondSpec(**fields)
    except (TypeError, ValueError):
        return None


def is_bond_row(row: Mapping[str, Any]) -> bool:
    """True for rows added as single bonds."""
    return bond_spec(row.get(BOND_KEY)) is not None


def _num(value: Any) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return 0.0
    return out if out == out else 0.0  # NaN -> 0


def row_to_instrument(row: Mapping[str, Any]) -> CustomInstrument:
    """Instrument described by a table row (raises ValueError on invalid values).

    The type of a single bond is always ``bond``; other rows cannot become bonds (they
    have no specification to value them), so they fall back to ETF.
    """
    kind = KIND_BY_LABEL.get(str(row.get(COL_KIND)), "etf")
    if is_bond_row(row):
        kind = BOND_KIND
    elif kind == BOND_KIND:
        kind = "etf"
    return CustomInstrument(
        ticker=str(row[COL_TICKER]),
        name=str(row.get(COL_NAME) or row[COL_TICKER]),
        kind=kind,
        category=str(row.get(COL_CATEGORY) or "Azionario"),
        currency=str(row.get(COL_CURRENCY) or "EUR"),
        govt_bond_share=_num(row.get(COL_GOVT)) / 100.0,
        foreign_withholding=_num(row.get(COL_WHT)) / 100.0,
    )


def rows_to_portfolio(
    rows: Iterable[Mapping[str, Any]],
) -> tuple[dict[str, CustomInstrument], dict[str, float]]:
    """Instruments and decimal weights keyed by ticker."""
    instruments: dict[str, CustomInstrument] = {}
    weights: dict[str, float] = {}
    for row in rows:
        inst = row_to_instrument(row)
        instruments[inst.ticker] = inst
        weights[inst.ticker] = _num(row.get(COL_WEIGHT)) / 100.0
    return instruments, weights


def rows_to_bonds(rows: Iterable[Mapping[str, Any]]) -> dict[str, bonds.BondSpec]:
    """Specifications of the single bonds in the table, keyed by ticker."""
    specs = ((str(r[COL_TICKER]), bond_spec(r.get(BOND_KEY))) for r in rows)
    return {ticker: spec for ticker, spec in specs if spec is not None}


def rows_total(rows: Iterable[Mapping[str, Any]]) -> float:
    """Sum of the weights of the rows, as a decimal."""
    return sum(_num(r.get(COL_WEIGHT)) for r in rows) / 100.0


def model_rows(profile: str) -> list[dict[str, Any]]:
    """Rows of the model portfolio of ``profile`` (starting point for the builder)."""
    insts = model_instruments()
    return [instrument_to_row(insts[t], w) for t, w in model_weights_by_ticker(profile).items()]


def rescale_rows(rows: list[dict[str, Any]], equal: bool = False) -> list[dict[str, Any]]:
    """Rows with weights rescaled to 100% (or set equal), rounded to two decimals."""
    if not rows:
        return rows
    raw = {i: (1.0 if equal else _num(r.get(COL_WEIGHT))) for i, r in enumerate(rows)}
    scaled = normalize_weights(raw)
    out = [dict(r) for r in rows]
    for i, r in enumerate(out):
        r[COL_WEIGHT] = round(100.0 * scaled.get(i, 0.0), 2)
    # put the rounding residual on the largest weight so that the total is exactly 100
    residual = round(100.0 - sum(r[COL_WEIGHT] for r in out), 2)
    if residual and any(r[COL_WEIGHT] > 0 for r in out):
        top = max(range(len(out)), key=lambda i: out[i][COL_WEIGHT])
        out[top][COL_WEIGHT] = round(out[top][COL_WEIGHT] + residual, 2)
    return out


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
@dataclass
class FetchResult:
    """Outcome of the price download for a set of tickers."""

    euro: EuroPrices | None
    histories: dict[str, PriceHistory]
    errors: dict[str, str] = field(default_factory=dict)


def fetch_euro_prices(
    tickers: Iterable[str],
    history_fn: Callable[[str], PriceHistory],
    fx_fn: Callable[[str], pd.Series],
    bond_specs: Mapping[str, bonds.BondSpec] | None = None,
    curve: bonds.CurveData | None = None,
) -> FetchResult:
    """Download histories and exchange rates and convert to euro.

    The download functions are injected (the page passes cached versions, tests pass fakes).
    Tickers found in ``bond_specs`` are valued from ``curve`` instead of being downloaded.
    """
    histories: dict[str, PriceHistory] = {}
    errors: dict[str, str] = {}
    specs = dict(bond_specs or {})
    for t in dict.fromkeys(tickers):
        try:
            if t in specs:
                if curve is None:
                    raise DownloadError("curva dei rendimenti BCE non disponibile")
                histories[t] = bonds.to_price_history(bonds.value_bond(specs[t], curve))
            else:
                histories[t] = history_fn(t)
        except (DownloadError, ValueError) as exc:
            errors[t] = str(exc)
    if errors:
        return FetchResult(None, histories, errors)
    fx: dict[str, pd.Series] = {}
    for iso in sorted(required_fx(histories)):
        try:
            fx[iso] = fx_fn(iso)
        except DownloadError as exc:
            errors[f"EUR/{iso}"] = str(exc)
    if errors:
        return FetchResult(None, histories, errors)
    return FetchResult(assemble_eur(histories, fx), histories, errors)


# ---------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------
@dataclass
class BuilderResult:
    """Everything the page shows for a custom portfolio."""

    md: MarketData
    instruments: dict[str, CustomInstrument]
    weights: pd.Series
    portfolio: BacktestResult
    summary: metrics.PerformanceSummary
    irr: float
    suitability: SuitabilityReport
    rf: float
    rf_note: str
    first_dates: dict[str, pd.Timestamp]
    limiting_ticker: str
    notes: list[str]
    model: BacktestResult | None = None
    model_summary: metrics.PerformanceSummary | None = None
    model_irr: float | None = None
    model_name: str | None = None
    bonds: pd.DataFrame | None = None

    @property
    def labels(self) -> dict[str, str]:
        """Display name of each instrument of the portfolio."""
        return {t: f"{i.name} ({t})" for t, i in self.instruments.items()}

    @property
    def goal_months(self) -> int:
        """Monthly returns available to the goal simulation."""
        return len(self.md.monthly_returns)

    @property
    def can_simulate_goals(self) -> bool:
        """True if the history is long enough for the Monte Carlo (``MIN_GOAL_MONTHS``)."""
        return self.goal_months >= MIN_GOAL_MONTHS

    @property
    def gain_tax_rate(self) -> float:
        """Weighted average tax rate on gains (used by the Monte Carlo on liquidation)."""
        return float(sum(w * self.instruments[t].gain_tax_rate for t, w in self.weights.items()))

    @property
    def categories(self) -> pd.Series:
        """Weight of each asset category."""
        return category_shares(self.weights.to_dict(), self.instruments)

    def metrics_table(self, formatted: bool = True) -> pd.DataFrame:
        """Headline metrics of the portfolio (and of the model portfolio, if compared)."""
        pos = 2 if formatted else 1
        rows = _metric_rows(self.summary, self.portfolio, self.irr)
        table = {"Metrica": [r[0] for r in rows], "Il tuo portafoglio": [r[pos] for r in rows]}
        if self.model is not None and self.model_summary is not None:
            model_rows = _metric_rows(self.model_summary, self.model, float(self.model_irr or 0))
            table[str(self.model_name)] = [r[pos] for r in model_rows]
        return pd.DataFrame(table)

    def instruments_table(self) -> pd.DataFrame:
        """Instruments with type, category, currency, tax rates and first available price."""
        rows = []
        for t, inst in self.instruments.items():
            rows.append(
                {
                    "Strumento": inst.name,
                    "Ticker": t,
                    "Tipo": KINDS[inst.kind],
                    "Categoria": inst.category,
                    "Valuta": inst.currency,
                    "Peso": float(self.weights.get(t, 0.0)),
                    "Aliquota plusvalenze": inst.gain_tax_rate,
                    "Aliquota proventi": inst.income_tax_rate,
                    "Primo prezzo": fmt_date(self.first_dates.get(t)),
                }
            )
        return pd.DataFrame(rows)

    def correlation(self) -> pd.DataFrame:
        """Correlation of monthly returns of the portfolio instruments."""
        cols = [t for t in self.weights.index if t in self.md.monthly_returns]
        return self.md.monthly_returns[cols].corr()


def bond_table(specs: Mapping[str, bonds.BondSpec], curve: bonds.CurveData) -> pd.DataFrame | None:
    """Estimated prices, yields, duration and spread of each single bond at the last curve date."""
    rows = []
    for ticker, spec in specs.items():
        info = bonds.describe(bonds.value_bond(spec, curve))
        rows.append(
            {
                "Obbligazione": spec.display_name,
                "Scadenza": spec.maturity.strftime("%d/%m/%Y"),
                "Prezzo secco": info["clean"],
                "Rateo": info["accrued"],
                "Prezzo tel quel": info["price"],
                "Rendimento lordo": info["ytm"],
                "Rendimento netto": info["ytm_net"],
                "Duration modificata": info["duration"],
                "Spread AAA (pb)": info["spread_bps"],
                "Codice": ticker,
                "Emittente": bonds.ISSUERS[spec.issuer][0],
                "Cedola": spec.coupon,
                "Cedole": bonds.FREQUENCIES[spec.frequency],
                "Emissione": spec.issue_date.strftime("%d/%m/%Y"),
                "Spread aggiuntivo (pb)": spec.extra_spread_bps,
                "Data della stima": info["date"],
            }
        )
    return pd.DataFrame(rows) if rows else None


def _income_drag(
    yields: pd.DataFrame, instruments: Mapping[str, CustomInstrument], columns: list[str]
) -> pd.DataFrame:
    rates = pd.Series({t: instruments[t].income_tax_rate for t in columns}, dtype=float)
    return yields[columns].mul(rates, axis=1)


def _config(
    weights: pd.Series,
    instruments: Mapping[str, CustomInstrument],
    yields: pd.DataFrame,
    p: Mapping[str, Any],
) -> BacktestConfig:
    cols = list(weights.index)
    apply_taxes = bool(p["apply_taxes"])
    return BacktestConfig(
        weights=weights,
        initial_capital=float(p["initial_capital"]),
        rebalancing=str(p["rebalancing"]),
        transaction_cost_bps=float(p["tc_bps"]),
        monthly_contribution=float(p["monthly_contribution"]),
        band_threshold=float(p["band_threshold"]),
        apply_taxes=apply_taxes,
        stamp_duty_rate=taxes.STAMP_DUTY_RATE if apply_taxes else 0.0,
        ters={t: 0.0 for t in cols},
        tax_rules={t: instruments[t].tax_rule for t in cols},
        income_tax_drag=_income_drag(yields, instruments, cols) if apply_taxes else None,
    )


def analyse(
    instruments: Mapping[str, CustomInstrument],
    weights: Mapping[str, float],
    euro: EuroPrices,
    profile: str,
    params: Mapping[str, Any] | None = None,
    bond_specs: Mapping[str, bonds.BondSpec] | None = None,
    curve: bonds.CurveData | None = None,
) -> BuilderResult:
    """Backtest a custom portfolio, check it against the profile, compare with the model.

    Args:
        instruments: Definitions keyed by ticker (currency is refreshed from the download).
        weights: Decimal weights keyed by ticker; must sum to one.
        euro: Prices in euro and dividend yields (from ``fetch_euro_prices``).
        profile: Client risk profile.
        params: Backtest parameters (see ``BUILDER_DEFAULTS``).
        bond_specs: Specifications of the single bonds (for the bond summary table).
        curve: ECB curve used to value the bonds.
    """
    p = {**BUILDER_DEFAULTS, **(params or {})}
    problems = validate_weights(weights)
    if problems:
        raise ValueError(" ".join(problems))
    w = pd.Series({t: float(v) for t, v in weights.items() if v > 0}, dtype=float)
    insts = {
        t: with_currency(instruments[t], euro.currencies.get(t, instruments[t].currency))
        for t in w.index
    }
    model_w = model_weights_by_ticker(profile) if p["compare_model"] else {}
    columns = list(dict.fromkeys([*w.index, *model_w]))
    missing = [c for c in columns if c not in euro.prices.columns]
    if missing:
        raise ValueError(f"Prezzi mancanti per: {', '.join(missing)}")

    has_bonds = any(i.kind == BOND_KIND for i in insts.values())
    meta = DataMetadata(
        source="Yahoo Finance (yfinance), prezzi rettificati convertiti in euro"
        + ("; obbligazioni: prezzi teorici dalla curva BCE" if has_bonds else ""),
        synthetic=False,
        updated_at=datetime.now(UTC).isoformat(timespec="seconds"),
        tickers={c: c for c in columns},
        notes=list(euro.notes),
    )
    md = build_market_data(euro.prices, meta, columns)
    yields = yields_on_index(
        euro.yields.reindex(columns=columns, fill_value=0.0), pd.DatetimeIndex(md.prices.index)
    )

    first = {c: pd.Timestamp(euro.prices[c].first_valid_index()) for c in columns}
    limiting = max(first, key=lambda c: first[c])
    notes = list(euro.notes)
    notes.append(
        f"Il periodo inizia il {fmt_date(md.start)}: lo strumento con la storia più breve è "
        f"{limiting} (primo prezzo il {fmt_date(first[limiting])})."
    )
    if has_bonds:
        notes.append(
            "Le obbligazioni singole hanno prezzi teorici stimati dalla curva dei rendimenti "
            "BCE più lo spread del paese (o lo spread indicato): non sono quotazioni di "
            "mercato e la loro storia parte dalla data di emissione."
        )
    if model_w and limiting in model_w and limiting not in w.index:
        notes.append(
            "Il confronto con il portafoglio modello accorcia il periodo: disattivalo per "
            "usare tutta la storia dei tuoi strumenti."
        )

    if CASH_TICKER in md.monthly_returns:
        rf = float(metrics.cagr_from_returns(md.monthly_returns[CASH_TICKER]))
        rf_note = "rendimento del monetario euro (XEON) nello stesso periodo"
    else:
        rf = 0.0
        rf_note = "0% (attiva il confronto con il modello per usare il monetario euro)"

    port = run_backtest(md.prices, _config(w, insts, yields, p))
    end = pd.Timestamp(md.prices.index[-1])
    summary = metrics.summarize(port.twr_index, port.monthly_returns, rf)
    result = BuilderResult(
        md=md,
        instruments=insts,
        weights=w,
        portfolio=port,
        summary=summary,
        irr=metrics.money_weighted_return(port.flows, port.final_value, end),
        suitability=assess(w.to_dict(), insts, profile, summary.volatility, md.n_years),
        rf=rf,
        rf_note=rf_note,
        first_dates={t: first[t] for t in w.index},
        limiting_ticker=limiting,
        notes=notes,
    )
    specs = {t: s for t, s in (bond_specs or {}).items() if t in w.index}
    if specs and curve is not None:
        result.bonds = bond_table(specs, curve)
    if model_w:
        mw = pd.Series(model_w, dtype=float)
        m_insts = model_instruments()
        model = run_backtest(md.prices, _config(mw, m_insts, yields, p))
        result.model = model
        result.model_summary = metrics.summarize(model.twr_index, model.monthly_returns, rf)
        result.model_irr = metrics.money_weighted_return(model.flows, model.final_value, end)
        result.model_name = f"Modello {profile}"
    return result
