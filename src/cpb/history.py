"""Extended monthly history (from 2000) built by splicing index proxies before the ETFs.

The six ETFs share only about twelve years of history. To include the dot-com crash, the
2008 financial crisis and the 2011 sovereign debt crisis, each asset class is extended
backwards with a *proxy* and then spliced with the real ETF from the ETF's first full month:

==================  ==========================================================  =========
Asset class         Proxy before the ETF (monthly, converted to EUR)            Source
==================  ==========================================================  =========
Az. Globale         55% Vanguard 500 Index (VFINX) + 45% Vanguard Developed     Yahoo
                    Markets Index (VTMGX), total return in USD
Az. Emergenti       Vanguard Emerging Markets Stock Index (VEIEX), USD           Yahoo
Gov. Euro           Return estimated from euro-area 10-year government yields    ECB
                    (yield curve from 2004, benchmark before):
                    ``y_{t-1}/12 - D·Δy`` with duration D = 7
Corp. Euro          iShares € Corp Bond Large Cap (IBCX, EUR) from 2008;         Yahoo/ECB
                    before: like Gov. Euro with D = 4.5 plus a 0.75% spread carry
Oro                 COMEX gold futures (GC=F), USD                               Yahoo
Monetario           OECD euro-area 3-month interbank rate: ``y_{t-1}/12``        OECD/FRED
EUR/USD             ECB reference rate, end of month                             ECB
==================  ==========================================================  =========

The extended series start at the end of August 2000 (first return: September 2000),
limited by the gold futures series; free reliable gold prices before then were not
available. Everything is **monthly**: daily drawdowns are not observable before the ETFs.
How closely each proxy tracks its ETF over their common period is measured and shown.
"""

from __future__ import annotations

import io
import json
import logging
import time
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from cpb import config
from cpb.data import (
    DataMetadata,
    MarketData,
    ValidationReport,
    clean_prices,
    full_month_window,
    monthly_prices_from_daily,
)

logger = logging.getLogger(__name__)

PROXIES_FILE = "proxies.parquet"
PROXIES_METADATA_FILE = "proxies_metadata.json"

YAHOO_PROXIES: dict[str, str] = {
    "VFINX": "Vanguard 500 Index Investor (USD, rendimento totale)",
    "VTMGX": "Vanguard Developed Markets Index Admiral (USD, rendimento totale)",
    "VEIEX": "Vanguard Emerging Markets Stock Index Investor (USD, rendimento totale)",
    "GC=F": "Future COMEX sull'oro, contratto continuo (USD)",
    "IBCX.DE": "iShares € Corp Bond Large Cap UCITS ETF (EUR, Xetra)",
}
ECB_SERIES: dict[str, str] = {
    # spot rate at 10 years of the euro-area yield curve, all central government bonds
    # (daily from September 2004): tracks SEGA closely
    "govt_curve_10y": "YC/B.U2.EUR.4F.G_N_C.SV_C_YM.SR_10Y",
    # euro-area 10-year benchmark yield (monthly, end of period): used only before 2004
    "govt_10y": "FM/M.U2.EUR.4F.BB.U2_10Y.YLD",
    "usd_per_eur": "EXR/M.USD.EUR.SP00.E",
}
FRED_SERIES: dict[str, str] = {
    "rate_3m": "IR3TIB01EZM156N",
}
ECB_URL = "https://data-api.ecb.europa.eu/service/data/{key}?format=csvdata&startPeriod=1999-01-01"
FRED_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={key}"

US_WEIGHT_IN_GLOBAL = 0.55
GOVT_DURATION = 7.0
CORP_DURATION = 4.5
CORP_SPREAD = 0.0075

PROXY_DESCRIPTIONS: dict[str, str] = {
    config.EQ_GLOBAL: "55% Vanguard 500 Index + 45% Vanguard Developed Markets (USD → EUR)",
    config.EQ_EM: "Vanguard Emerging Markets Stock Index (USD → EUR)",
    config.BOND_GOV: (
        "Stima dai rendimenti BCE dei titoli di Stato dell'area euro a 10 anni (curva dal "
        "2004, benchmark prima), durata 7"
    ),
    config.BOND_CORP: (
        "iShares € Corp Bond Large Cap dal 2008; prima stima da rendimento governativo "
        "(durata 4,5) + spread fisso 0,75%"
    ),
    config.GOLD: "Future COMEX sull'oro (USD → EUR)",
    config.CASH: "Tasso interbancario area euro a 3 mesi (OCSE)",
}


@dataclass
class SpliceInfo:
    """How one asset class was extended."""

    asset_class: str
    proxy: str
    etf_from: str  # first month (YYYY-MM) using the real ETF return
    overlap_months: int
    correlation: float
    tracking_error: float
    return_gap: float  # annualised proxy return minus ETF return over the overlap


@dataclass
class ExtendedInfo:
    """Provenance of the extended dataset."""

    start: str
    splices: list[SpliceInfo] = field(default_factory=list)
    proxy_updated_at: str = ""

    def table(self) -> pd.DataFrame:
        """Display table (raw numbers)."""
        rows = [
            {
                "Classe di attivo": config.ASSET_CLASS_LABELS[s.asset_class],
                "Proxy prima dell'ETF": s.proxy,
                "ETF reale dal": s.etf_from,
                "Mesi di sovrapposizione": s.overlap_months,
                "Correlazione mensile": s.correlation,
                "Tracking error annuo": s.tracking_error,
                "Differenza di rendimento annuo": s.return_gap,
            }
            for s in self.splices
        ]
        return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Download
# ---------------------------------------------------------------------------
def _month_index(index: pd.Index) -> pd.DatetimeIndex:
    """Calendar month-end timestamps."""
    return pd.DatetimeIndex(index).to_period("M").to_timestamp(how="end").normalize()


def _read_csv_url(url: str, timeout: int) -> pd.DataFrame:
    import requests  # dependency of yfinance/streamlit; verifies TLS with certifi

    last_error: Exception | None = None
    for attempt in range(3):
        try:
            response = requests.get(url, timeout=timeout)
            response.raise_for_status()
            return pd.read_csv(io.BytesIO(response.content))
        except requests.RequestException as exc:  # transient network errors: retry
            last_error = exc
            time.sleep(2.0 * (attempt + 1))
    assert last_error is not None
    raise last_error


def fetch_ecb(key: str, timeout: int = config.DOWNLOAD_TIMEOUT_S) -> pd.Series:
    """ECB series sampled at month end (last observation of each month)."""
    frame = _read_csv_url(ECB_URL.format(key=key), timeout)
    s = (
        pd.Series(
            pd.to_numeric(frame["OBS_VALUE"], errors="coerce").to_numpy(),
            index=pd.to_datetime(frame["TIME_PERIOD"]),
        )
        .dropna()
        .sort_index()
    )
    monthly = s.groupby(s.index.to_period("M")).last()
    monthly.index = _month_index(monthly.index.to_timestamp())
    return monthly


def fetch_fred(key: str, timeout: int = config.DOWNLOAD_TIMEOUT_S) -> pd.Series:
    """Monthly FRED series (index: calendar month end)."""
    frame = _read_csv_url(FRED_URL.format(key=key), timeout)
    date_col, value_col = frame.columns[0], frame.columns[1]
    s = pd.Series(
        pd.to_numeric(frame[value_col], errors="coerce").to_numpy(),
        index=_month_index(pd.to_datetime(frame[date_col])),
    )
    return s.dropna().sort_index()


def download_proxy_sources(
    timeout: int = config.DOWNLOAD_TIMEOUT_S,
) -> tuple[pd.DataFrame, dict[str, str]]:
    """Download all proxy sources as month-end values; return ``(frame, errors)``."""
    import yfinance as yf

    columns: dict[str, pd.Series] = {}
    errors: dict[str, str] = {}
    for ticker in YAHOO_PROXIES:
        try:
            hist = yf.Ticker(ticker).history(period="max", auto_adjust=True, timeout=timeout)
            close = hist["Close"].astype(float)
            idx = pd.DatetimeIndex(close.index)
            close.index = (idx.tz_localize(None) if idx.tz is not None else idx).normalize()
            monthly = monthly_prices_from_daily(close.to_frame("p"))["p"]
            monthly.index = _month_index(monthly.index)
            columns[ticker] = monthly
        except Exception as exc:  # network, parsing
            errors[ticker] = f"{type(exc).__name__}: {exc}"
    for name, key in ECB_SERIES.items():
        try:
            columns[name] = fetch_ecb(key, timeout)
        except Exception as exc:
            errors[name] = f"{type(exc).__name__}: {exc}"
    for name, key in FRED_SERIES.items():
        try:
            columns[name] = fetch_fred(key, timeout)
        except Exception as exc:
            errors[name] = f"{type(exc).__name__}: {exc}"
    return pd.DataFrame(columns).sort_index(), errors


def save_proxies(frame: pd.DataFrame, directory: Path) -> None:
    """Persist proxy sources (parquet) and their provenance (JSON)."""
    directory.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(directory / PROXIES_FILE)
    meta = {
        "updated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "yahoo": YAHOO_PROXIES,
        "ecb": ECB_SERIES,
        "fred": FRED_SERIES,
        "synthetic": False,
    }
    (directory / PROXIES_METADATA_FILE).write_text(json.dumps(meta, indent=2), encoding="utf-8")


def load_proxies(directory: Path) -> tuple[pd.DataFrame, dict] | None:
    """Load proxy sources saved by ``save_proxies``; None if missing or unreadable."""
    path, meta_path = directory / PROXIES_FILE, directory / PROXIES_METADATA_FILE
    if not path.exists() or not meta_path.exists():
        return None
    try:
        frame = pd.read_parquet(path)
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except Exception as exc:
        logger.warning("Could not read proxies in %s: %s", directory, exc)
        return None
    frame.index = pd.DatetimeIndex(frame.index)
    return frame, meta


# ---------------------------------------------------------------------------
# Proxy returns
# ---------------------------------------------------------------------------
def _usd_to_eur(returns_usd: pd.Series, usd_per_eur: pd.Series) -> pd.Series:
    """Convert USD returns to EUR: ``(1 + r) × fx_{t-1} / fx_t - 1`` (fx = USD per EUR)."""
    fx = usd_per_eur.reindex(returns_usd.index.union(usd_per_eur.index)).ffill()
    fx_ratio = (fx.shift(1) / fx).reindex(returns_usd.index)
    return (1.0 + returns_usd) * fx_ratio - 1.0


def yield_based_returns(yields_pct: pd.Series, duration: float, spread: float = 0.0) -> pd.Series:
    """Approximate monthly bond returns from a yield series (percent).

    ``r_t = (y_{t-1} + spread) / 12 - D × (y_t - y_{t-1})`` — carry plus price effect.
    """
    y = yields_pct / 100.0
    return (y.shift(1) + spread) / config.MONTHS_PER_YEAR - duration * y.diff()


def proxy_returns(sources: pd.DataFrame) -> pd.DataFrame:
    """Monthly EUR proxy returns for each asset class from the raw sources."""
    fx = sources["usd_per_eur"].dropna()
    r = sources[["VFINX", "VTMGX", "VEIEX", "GC=F", "IBCX.DE"]].pct_change(fill_method=None)
    global_usd = US_WEIGHT_IN_GLOBAL * r["VFINX"] + (1 - US_WEIGHT_IN_GLOBAL) * r["VTMGX"]
    curve, bench = sources["govt_curve_10y"].dropna(), sources["govt_10y"].dropna()
    # returns are computed on each yield series separately and then spliced, so that the
    # level difference between the two series never shows up as a yield change
    govt = yield_based_returns(curve, GOVT_DURATION).combine_first(
        yield_based_returns(bench, GOVT_DURATION)
    )
    corp_model = yield_based_returns(curve, CORP_DURATION, CORP_SPREAD).combine_first(
        yield_based_returns(bench, CORP_DURATION, CORP_SPREAD)
    )
    corp = r["IBCX.DE"].combine_first(corp_model.reindex(r.index))
    cash = (sources["rate_3m"].dropna() / 100.0).shift(1) / config.MONTHS_PER_YEAR
    out = pd.DataFrame(
        {
            config.EQ_GLOBAL: _usd_to_eur(global_usd, fx),
            config.EQ_EM: _usd_to_eur(r["VEIEX"], fx),
            config.BOND_GOV: govt,
            config.BOND_CORP: corp,
            config.GOLD: _usd_to_eur(r["GC=F"], fx),
            config.CASH: cash,
        }
    )
    return out.sort_index()


# ---------------------------------------------------------------------------
# Splicing
# ---------------------------------------------------------------------------
def etf_monthly_returns(raw_daily: pd.DataFrame) -> pd.DataFrame:
    """Monthly returns of each ETF over its own full history (full months only)."""
    cleaned, _ = clean_prices(raw_daily)
    out = {}
    for col in config.ASSET_CLASSES:
        s = cleaned[col].dropna()
        if len(s) < 40:
            continue
        window = full_month_window(s.to_frame(col))
        monthly = monthly_prices_from_daily(window)[col]
        monthly.index = _month_index(monthly.index)
        out[col] = monthly.pct_change(fill_method=None).iloc[1:]
    return pd.DataFrame(out)


def _tracking(proxy: pd.Series, etf: pd.Series) -> tuple[int, float, float, float]:
    both = pd.concat([proxy, etf], axis=1, keys=["p", "e"]).dropna()
    n = len(both)
    if n < 12:
        return n, float("nan"), float("nan"), float("nan")
    diff = both["p"] - both["e"]
    corr = float(both["p"].corr(both["e"]))
    te = float(diff.std(ddof=1) * np.sqrt(config.MONTHS_PER_YEAR))
    ann = lambda x: float(np.prod(1 + x) ** (config.MONTHS_PER_YEAR / len(x)) - 1)  # noqa: E731
    return n, corr, te, ann(both["p"]) - ann(both["e"])


def splice_returns(
    proxies: pd.DataFrame, etfs: pd.DataFrame
) -> tuple[pd.DataFrame, list[SpliceInfo]]:
    """Proxy returns before each ETF's first full month, real ETF returns afterwards."""
    combined = {}
    infos = []
    for col in config.ASSET_CLASSES:
        etf = etfs[col].dropna() if col in etfs else pd.Series(dtype=float)
        proxy = proxies[col].dropna()
        if etf.empty:
            combined[col] = proxy
            first = "—"
        else:
            first_month = etf.index[0]
            combined[col] = pd.concat([proxy[proxy.index < first_month], etf])
            first = first_month.strftime("%m/%Y")
        n, corr, te, gap = _tracking(proxy, etf)
        infos.append(SpliceInfo(col, PROXY_DESCRIPTIONS[col], first, n, corr, te, gap))
    return pd.DataFrame(combined).sort_index(), infos


def build_extended_market_data(
    raw_daily: pd.DataFrame,
    daily_meta: DataMetadata,
    sources: pd.DataFrame,
    sources_meta: dict | None = None,
) -> MarketData:
    """Monthly ``MarketData`` from 2000 onwards (proxies spliced with the ETFs)."""
    returns, infos = splice_returns(proxy_returns(sources), etf_monthly_returns(raw_daily))
    returns = returns.dropna(how="any")
    if len(returns) < 24:
        raise ValueError("Storia estesa troppo breve")
    # keep consecutive months only, up to the last complete month of the ETF data
    expected = pd.date_range(returns.index[0], returns.index[-1], freq="ME")
    returns = returns.reindex(expected).dropna(how="any")
    base_date = returns.index[0] - pd.offsets.MonthEnd(1)
    prices = 100.0 * (1.0 + returns).cumprod()
    prices = pd.concat(
        [
            pd.DataFrame(
                [[100.0] * len(prices.columns)], index=[base_date], columns=prices.columns
            ),
            prices,
        ]
    )
    prices = prices[list(config.ASSET_CLASSES)]
    returns = returns[list(config.ASSET_CLASSES)]
    meta = DataMetadata(
        source=f"{daily_meta.source} + indici e proxy (Yahoo Finance, BCE, OCSE/FRED)",
        synthetic=daily_meta.synthetic,
        updated_at=(sources_meta or {}).get("updated_at", daily_meta.updated_at),
        tickers=dict(daily_meta.tickers),
        first_dates=dict(daily_meta.first_dates),
        last_dates=dict(daily_meta.last_dates),
        price_field="Indici mensili in EUR: proxy prima degli ETF, ETF reali dopo",
        notes=list(daily_meta.notes),
    )
    info = ExtendedInfo(
        start=base_date.strftime("%Y-%m-%d"),
        splices=infos,
        proxy_updated_at=(sources_meta or {}).get("updated_at", ""),
    )
    return MarketData(
        prices=prices,
        daily_returns=returns,
        monthly_prices=prices,
        monthly_returns=returns,
        metadata=meta,
        validation=ValidationReport(),
        common_start=pd.Timestamp(base_date),
        frequency="M",
        extended=asdict(info),
    )


def extended_info(md: MarketData) -> ExtendedInfo | None:
    """Typed view of ``md.extended`` (None for daily ETF data)."""
    if not md.extended:
        return None
    payload = dict(md.extended)
    payload["splices"] = [SpliceInfo(**s) for s in payload.get("splices", [])]
    return ExtendedInfo(**payload)


def load_extended_market_data(allow_download: bool = False) -> MarketData | None:
    """Extended data from cached/sample proxies (optionally downloading them); else None."""
    from cpb.data import load_raw_prices

    try:
        raw, meta = load_raw_prices(allow_download=False, allow_synthetic=False)
    except RuntimeError:  # no real ETF data: the extended history is not offered
        return None
    loaded = None
    for directory in (config.CACHE_DIR, config.SAMPLE_DIR):
        loaded = load_proxies(directory)
        if loaded is not None:
            break
    if loaded is None and allow_download:
        frame, errors = download_proxy_sources()
        if not errors:
            loaded = frame, {"updated_at": datetime.now(UTC).isoformat(timespec="seconds")}
    if loaded is None:
        return None
    sources, sources_meta = loaded
    return build_extended_market_data(raw, meta, sources, sources_meta)
