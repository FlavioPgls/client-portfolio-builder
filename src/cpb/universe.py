"""Free instrument universe for the custom-portfolio builder.

The model portfolios use six fixed ETFs (``config.INSTRUMENTS``). The builder lets the user
pick any stock, ETF or ETC available on Yahoo Finance. This module covers:

* ``CustomInstrument``: what the engine needs to know about an instrument (type, asset
  category, listing currency, Italian tax treatment);
* search on Yahoo Finance and heuristic *guesses* of type and category from the name
  (always shown to the user, who can correct them);
* download of adjusted prices, raw prices and dividends, conversion to euro with Yahoo
  exchange rates, and the dividend yield on each ex-date (used to tax income when paid).

Network functions catch nothing silently: they raise ``DownloadError`` with a readable
message, so the page can tell the user which ticker failed.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, replace

import numpy as np
import pandas as pd

from cpb import config, taxes

logger = logging.getLogger(__name__)

KINDS: dict[str, str] = {
    "stock": "Azione",
    "etf": "ETF",
    "etc": "ETC / ETN",
    "bond": "Obbligazione (prezzo stimato)",
}
BOND_KIND = "bond"
CATEGORIES: tuple[str, ...] = config.BUCKETS  # Azionario, Obbligazionario, Alternativi, Monetario
MAX_INSTRUMENTS = 20

# Yahoo quote types that the builder accepts.
ACCEPTED_QUOTE_TYPES: frozenset[str] = frozenset({"EQUITY", "ETF"})

# Exchanges of US listings: dividends of US companies suffer a 15% US withholding tax for
# Italian residents under the Italy-US treaty (form W-8BEN), before the 26% Italian tax.
US_EXCHANGES: frozenset[str] = frozenset(
    {"NMS", "NYQ", "NGM", "NCM", "PCX", "ASE", "BTS", "NAS", "NYS", "NASDAQ", "NYSE"}
)
US_TREATY_WITHHOLDING = 0.15

# Sub-unit currencies quoted by Yahoo (prices in pence, cents...).
SUBUNIT_CURRENCIES: dict[str, tuple[str, float]] = {
    "GBp": ("GBP", 0.01),
    "GBX": ("GBP", 0.01),
    "ZAc": ("ZAR", 0.01),
    "ILA": ("ILS", 0.01),
}

_BOND_WORDS = (
    "BOND", "GOVT", "GOVERNMENT", "TREASUR", "AGGREGATE", "CORP", "BTP", "OBBLIG", "GILT",
    "FIXED INCOME", "INFLATION", "SOVEREIGN", "BUND", "CREDIT",
)  # fmt: skip
_GOVT_WORDS = ("GOVT", "GOVERNMENT", "TREASUR", "BTP", "SOVEREIGN", "GILT", "BUND")
_CASH_WORDS = ("MONEY MARKET", "OVERNIGHT", "€STR", "ESTR", "EONIA", "CASH", "SHORT-TERM RATE")
_ALT_WORDS = ("GOLD", "SILVER", "COMMODIT", "PHYSICAL", "PRECIOUS", "OIL", "BITCOIN", "CRYPTO")
_ETC_WORDS = (" ETC", "ETC ", " ETN", "ETN ", "PHYSICAL")


class DownloadError(RuntimeError):
    """A ticker could not be downloaded or has no usable prices."""


# ---------------------------------------------------------------------------
# Instruments
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class CustomInstrument:
    """An instrument chosen by the user.

    Attributes:
        ticker: Yahoo Finance symbol.
        name: Display name.
        kind: ``stock``, ``etf``, ``etc`` or ``bond`` (drives the tax treatment; bonds are
            valued from the ECB curve in ``cpb.bonds``).
        category: Asset category (one of ``CATEGORIES``), used for the equity share.
        currency: Listing currency as reported by Yahoo (prices are converted to euro).
        exchange: Yahoo exchange code.
        govt_bond_share: Share of white-list government bonds held (taxed at 12.5%):
            1 for a BTP or euro-government ETF, 0 for equities.
        foreign_withholding: Withholding tax applied abroad on dividends (stocks only).
    """

    ticker: str
    name: str
    kind: str
    category: str
    currency: str = "EUR"
    exchange: str = ""
    govt_bond_share: float = 0.0
    foreign_withholding: float = 0.0

    def __post_init__(self) -> None:
        if not self.ticker.strip():
            raise ValueError("Il ticker non può essere vuoto")
        if self.kind not in KINDS:
            raise ValueError(f"Tipo di strumento non valido: {self.kind}")
        if self.category not in CATEGORIES:
            raise ValueError(f"Categoria non valida: {self.category}")
        if not 0.0 <= self.govt_bond_share <= 1.0:
            raise ValueError("La quota di titoli di Stato deve essere tra 0% e 100%")
        if not 0.0 <= self.foreign_withholding < 1.0:
            raise ValueError("La ritenuta estera deve essere tra 0% e 100%")

    @property
    def gain_tax_rate(self) -> float:
        """Tax rate on realised gains: 12.5% on the government-bond share, 26% on the rest."""
        g = self.govt_bond_share
        return g * taxes.GOVT_BOND_RATE + (1.0 - g) * taxes.CAPITAL_GAINS_RATE

    @property
    def income_tax_rate(self) -> float:
        """Total tax on dividends/distributions: foreign withholding, then Italian tax on the net.

        For UCITS ETFs the foreign withholding is borne inside the fund (already in the
        price), so only the Italian tax applies to the distribution.
        """
        italian = self.gain_tax_rate
        if self.kind != "stock":
            return italian
        w = self.foreign_withholding
        return w + (1.0 - w) * italian

    @property
    def tax_rule(self) -> taxes.TaxRule:
        """Treatment of realised gains: stocks, bonds and ETCs are *redditi diversi*, ETFs not."""
        return taxes.TaxRule(rate=self.gain_tax_rate, offsets_losses=self.kind != "etf")

    @property
    def is_foreign_currency(self) -> bool:
        """True if the instrument trades in a currency other than the euro."""
        return self.currency.upper() != "EUR"


def model_instruments() -> dict[str, CustomInstrument]:
    """The six ETFs of the model portfolios as custom instruments (keyed by ticker)."""
    out: dict[str, CustomInstrument] = {}
    for key, inst in config.INSTRUMENTS.items():
        out[inst.ticker] = CustomInstrument(
            ticker=inst.ticker,
            name=inst.name,
            kind="etc" if key == config.GOLD else "etf",
            category=config.ASSET_CLASS_BUCKET[key],
            currency="EUR",
            exchange="MIL",
            govt_bond_share=1.0 if key == config.BOND_GOV else 0.0,
        )
    return out


def model_weights_by_ticker(profile: str) -> dict[str, float]:
    """Model-portfolio weights of a profile keyed by ticker (zero weights dropped)."""
    pct = config.MODEL_WEIGHTS_PCT[profile]
    return {config.INSTRUMENTS[k].ticker: v / 100.0 for k, v in pct.items() if v > 0}


# ---------------------------------------------------------------------------
# Heuristics (suggestions only: the user can always correct them)
# ---------------------------------------------------------------------------
def _has(name: str, words: Iterable[str]) -> bool:
    upper = f" {name.upper()} "
    return any(w in upper for w in words)


def guess_kind(quote_type: str, name: str) -> str:
    """Instrument type from the Yahoo quote type and the name (ETCs are listed as ETF)."""
    if quote_type.upper() == "EQUITY" and not _has(name, _ETC_WORDS):
        return "stock"
    if _has(name, _ETC_WORDS):
        return "etc"
    return "etf"


def guess_category(kind: str, name: str) -> str:
    """Asset category suggested from the type and the name."""
    if kind == "stock":
        return "Azionario"
    if kind == "etc" or _has(name, _ALT_WORDS):
        return "Alternativi"
    if _has(name, _CASH_WORDS):
        return "Monetario"
    if _has(name, _BOND_WORDS):
        return "Obbligazionario"
    return "Azionario"


def guess_govt_share(category: str, name: str) -> float:
    """1.0 for funds that look like government-bond funds, else 0."""
    return 1.0 if category == "Obbligazionario" and _has(name, _GOVT_WORDS) else 0.0


def default_withholding(kind: str, exchange: str, currency: str) -> float:
    """Foreign withholding on dividends suggested for a stock (15% for US listings)."""
    if kind != "stock":
        return 0.0
    if exchange.upper() in US_EXCHANGES or currency.upper() == "USD":
        return US_TREATY_WITHHOLDING
    return 0.0


def suggest_instrument(
    ticker: str, name: str, quote_type: str, currency: str = "EUR", exchange: str = ""
) -> CustomInstrument:
    """A ``CustomInstrument`` filled with the heuristic guesses."""
    kind = guess_kind(quote_type, name)
    category = guess_category(kind, name)
    return CustomInstrument(
        ticker=ticker.strip().upper(),
        name=name.strip() or ticker,
        kind=kind,
        category=category,
        currency=currency or "EUR",
        exchange=exchange,
        govt_bond_share=guess_govt_share(category, name),
        foreign_withholding=default_withholding(kind, exchange, currency or "EUR"),
    )


# ---------------------------------------------------------------------------
# Search
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class SearchHit:
    """One result of a Yahoo Finance search."""

    symbol: str
    name: str
    quote_type: str
    exchange: str
    exchange_name: str

    @property
    def label(self) -> str:
        """One-line description for a select box."""
        kind = "ETF/ETC" if self.quote_type == "ETF" else "Azione"
        return f"{self.symbol} · {self.name} · {self.exchange_name} · {kind}"


def parse_search_quotes(quotes: Iterable[Mapping[str, object]]) -> list[SearchHit]:
    """Keep stocks and ETFs from raw Yahoo search results."""
    hits: list[SearchHit] = []
    for q in quotes:
        quote_type = str(q.get("quoteType") or "").upper()
        symbol = str(q.get("symbol") or "").strip()
        if quote_type not in ACCEPTED_QUOTE_TYPES or not symbol:
            continue
        name = str(q.get("longname") or q.get("shortname") or symbol)
        exchange = str(q.get("exchange") or "")
        hits.append(
            SearchHit(symbol, name, quote_type, exchange, str(q.get("exchDisp") or exchange))
        )
    return hits


def search_instruments(query: str, max_results: int = 12) -> list[SearchHit]:
    """Search Yahoo Finance by name, ticker or ISIN (network)."""
    query = query.strip()
    if len(query) < 2:
        return []
    import yfinance as yf

    try:
        quotes = yf.Search(query, max_results=max_results, news_count=0).quotes
    except Exception as exc:  # network errors, rate limits
        raise DownloadError(f"Ricerca non riuscita: {type(exc).__name__}") from exc
    return parse_search_quotes(quotes)


# ---------------------------------------------------------------------------
# Prices
# ---------------------------------------------------------------------------
@dataclass
class PriceHistory:
    """Daily history of one instrument in its listing currency."""

    ticker: str
    adj_close: pd.Series
    close: pd.Series
    dividends: pd.Series
    currency: str
    name: str = ""
    quote_type: str = ""
    exchange: str = ""
    notes: list[str] = field(default_factory=list)


def _normalize_index(index: pd.Index) -> pd.DatetimeIndex:
    idx = pd.DatetimeIndex(index)
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    return idx.normalize()


def download_history(ticker: str, timeout: int = config.DOWNLOAD_TIMEOUT_S) -> PriceHistory:
    """Full daily history (adjusted and raw closes, dividends) of one ticker (network)."""
    import yfinance as yf

    try:
        tk = yf.Ticker(ticker)
        hist = tk.history(
            period="max", interval="1d", auto_adjust=False, actions=True, timeout=timeout
        )
        meta = dict(tk.history_metadata or {})
    except Exception as exc:
        raise DownloadError(f"{ticker}: download non riuscito ({type(exc).__name__})") from exc
    if hist is None or hist.empty or "Close" not in hist:
        raise DownloadError(f"{ticker}: nessun prezzo disponibile su Yahoo Finance")
    hist.index = _normalize_index(hist.index)
    hist = hist[~hist.index.duplicated(keep="last")].sort_index()
    adj_col = "Adj Close" if "Adj Close" in hist else "Close"
    dividends = (
        hist["Dividends"].astype(float) if "Dividends" in hist else pd.Series(0.0, index=hist.index)
    )
    return PriceHistory(
        ticker=ticker,
        adj_close=hist[adj_col].astype(float),
        close=hist["Close"].astype(float),
        dividends=dividends[dividends > 0],
        currency=str(meta.get("currency") or "EUR"),
        name=str(meta.get("longName") or meta.get("shortName") or ticker),
        quote_type=str(meta.get("instrumentType") or ""),
        exchange=str(meta.get("exchangeName") or ""),
    )


def currency_unit(currency: str) -> tuple[str, float]:
    """ISO currency and price multiplier (e.g. GBp -> GBP, 0.01)."""
    if currency in SUBUNIT_CURRENCIES:
        return SUBUNIT_CURRENCIES[currency]
    return currency.upper(), 1.0


def fx_ticker(iso: str) -> str:
    """Yahoo symbol of the rate EUR/<iso> (units of ``iso`` per one euro)."""
    return f"EUR{iso.upper()}=X"


def download_fx(iso: str, timeout: int = config.DOWNLOAD_TIMEOUT_S) -> pd.Series:
    """Daily EUR/<iso> exchange rate from Yahoo Finance (network)."""
    import yfinance as yf

    symbol = fx_ticker(iso)
    try:
        hist = yf.Ticker(symbol).history(period="max", interval="1d", timeout=timeout)
    except Exception as exc:
        raise DownloadError(f"Cambio {symbol}: download non riuscito") from exc
    if hist is None or hist.empty:
        raise DownloadError(f"Cambio {symbol}: nessun dato disponibile")
    rate = hist["Close"].astype(float)
    rate.index = _normalize_index(rate.index)
    rate = rate[~rate.index.duplicated(keep="last")].sort_index()
    return rate[rate > 0]


def to_eur(
    prices: pd.Series, fx: pd.Series | None, multiplier: float = 1.0, max_ffill: int = 5
) -> pd.Series:
    """Convert prices to euro dividing by the EUR/<ccy> rate of the same (or last) day.

    The rate is carried forward over at most ``max_ffill`` missing days (holidays of the
    currency market); prices without a recent rate are dropped.
    """
    p = prices.dropna() * multiplier
    if fx is None:
        return p
    rate = fx.reindex(fx.index.union(p.index)).ffill(limit=max_ffill).reindex(p.index)
    out = p / rate
    return out.dropna()


def dividend_yields(close: pd.Series, dividends: pd.Series) -> pd.Series:
    """Dividend yield on each ex-date: dividend / raw close of the previous trading day."""
    close = close.dropna()
    if dividends.empty or close.empty:
        return pd.Series(dtype=float)
    prev_close = close.shift(1)
    out: dict[pd.Timestamp, float] = {}
    for date, amount in dividends.items():
        ts = pd.Timestamp(date)
        pos = close.index.searchsorted(ts)
        if pos == 0 or pos >= len(close):
            continue
        base = prev_close.iloc[pos]
        if np.isfinite(base) and base > 0:
            key = pd.Timestamp(close.index[pos])
            out[key] = out.get(key, 0.0) + float(amount) / float(base)
    return pd.Series(out, dtype=float).sort_index()


def yields_on_index(yields: pd.DataFrame, index: pd.DatetimeIndex) -> pd.DataFrame:
    """Move each yield to the first date of ``index`` on or after its ex-date and sum.

    Ex-dates can be missing from the aligned index (holiday on another exchange): the
    income is then booked on the next common trading day instead of being lost.
    """
    out = pd.DataFrame(0.0, index=index, columns=yields.columns)
    if yields.empty or len(index) == 0:
        return out
    for col in yields.columns:
        s = yields[col].dropna()
        s = s[s != 0]
        for date, value in s.items():
            pos = index.searchsorted(pd.Timestamp(date))
            if pos < len(index):
                out.iloc[pos, out.columns.get_loc(col)] += float(value)
    return out


@dataclass
class EuroPrices:
    """Prices in euro and dividend yields of a set of instruments, before alignment."""

    prices: pd.DataFrame
    yields: pd.DataFrame
    currencies: dict[str, str]
    notes: list[str] = field(default_factory=list)


def assemble_eur(
    histories: Mapping[str, PriceHistory], fx_rates: Mapping[str, pd.Series]
) -> EuroPrices:
    """Convert every history to euro and collect dividend yields (no network)."""
    prices: dict[str, pd.Series] = {}
    yields: dict[str, pd.Series] = {}
    currencies: dict[str, str] = {}
    notes: list[str] = []
    for ticker, h in histories.items():
        iso, mult = currency_unit(h.currency)
        currencies[ticker] = iso
        fx = None
        if iso != "EUR":
            if iso not in fx_rates:
                raise DownloadError(f"{ticker}: manca il cambio EUR/{iso}")
            fx = fx_rates[iso]
            notes.append(f"{ticker}: prezzi in {h.currency} convertiti in euro (EUR/{iso})")
        prices[ticker] = to_eur(h.adj_close, fx, mult)
        yields[ticker] = dividend_yields(h.close, h.dividends)
    return EuroPrices(
        prices=pd.DataFrame(prices).sort_index(),
        yields=pd.DataFrame(yields).sort_index().fillna(0.0),
        currencies=currencies,
        notes=notes,
    )


def required_fx(histories: Mapping[str, PriceHistory]) -> set[str]:
    """ISO currencies other than the euro needed to convert the histories."""
    return {currency_unit(h.currency)[0] for h in histories.values()} - {"EUR"}


def with_currency(inst: CustomInstrument, currency: str) -> CustomInstrument:
    """Copy of ``inst`` with the listing currency reported by the price download."""
    return replace(inst, currency=currency_unit(currency)[0])
