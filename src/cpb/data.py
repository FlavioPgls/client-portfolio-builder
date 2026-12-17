"""Market data download, local cache, validation, alignment and return computation.

Pipeline::

    raw prices (cache / sample / download / synthetic)
        -> clean_prices()          sort, de-duplicate, drop non-positive, limited forward-fill
        -> detect jumps            flag daily moves above JUMP_THRESHOLD
        -> align_common_period()   keep only dates where every instrument has a price
        -> full-month window       start on a month end, stop at the last complete month
        -> MarketData              daily/monthly prices and returns, computed once

Prices are *adjusted* closes (``auto_adjust=True`` in yfinance): for distributing ETFs the
adjustment folds distributions back into the series, so returns approximate total returns.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from cpb import config

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data containers
# ---------------------------------------------------------------------------
@dataclass
class DataMetadata:
    """Provenance of a price dataset."""

    source: str
    synthetic: bool
    updated_at: str
    tickers: dict[str, str]
    first_dates: dict[str, str] = field(default_factory=dict)
    last_dates: dict[str, str] = field(default_factory=dict)
    price_field: str = "Close rettificato per dividendi e split (yfinance auto_adjust=True)"
    notes: list[str] = field(default_factory=list)

    def to_json(self) -> str:
        """Serialise to a JSON string."""
        return json.dumps(asdict(self), indent=2, ensure_ascii=False)

    @classmethod
    def from_dict(cls, payload: Mapping[str, object]) -> DataMetadata:
        """Build from a parsed JSON payload, ignoring unknown keys."""
        known = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in payload.items() if k in known})  # type: ignore[arg-type]


@dataclass(frozen=True)
class JumpEvent:
    """A daily price move above the anomaly threshold."""

    date: pd.Timestamp
    asset_class: str
    daily_return: float


@dataclass
class ValidationReport:
    """Outcome of data cleaning and validation."""

    duplicates_removed: int = 0
    non_positive_removed: int = 0
    values_forward_filled: dict[str, int] = field(default_factory=dict)
    rows_dropped_in_alignment: int = 0
    jumps: list[JumpEvent] = field(default_factory=list)
    messages: list[str] = field(default_factory=list)

    @property
    def has_warnings(self) -> bool:
        """True if anything noteworthy happened during validation."""
        return bool(self.jumps) or self.non_positive_removed > 0 or self.duplicates_removed > 0


@dataclass
class MarketData:
    """Validated, aligned market data with returns computed once.

    Columns of every frame are asset-class keys (see ``config.ASSET_CLASSES``) for the
    model portfolios, or tickers for a custom portfolio (``builder.py``).
    """

    prices: pd.DataFrame
    daily_returns: pd.DataFrame
    monthly_prices: pd.DataFrame
    monthly_returns: pd.DataFrame
    metadata: DataMetadata
    validation: ValidationReport
    common_start: pd.Timestamp
    frequency: str = "D"  # "D" daily ETF prices, "M" monthly extended history
    extended: dict | None = None  # provenance of the extended history (history.py)

    @property
    def is_extended(self) -> bool:
        """True for the monthly history extended with index proxies."""
        return self.extended is not None

    @property
    def start(self) -> pd.Timestamp:
        """First date of the analysis window (a month end)."""
        return pd.Timestamp(self.prices.index[0])

    @property
    def end(self) -> pd.Timestamp:
        """Last date of the analysis window (last trading day of a complete month)."""
        return pd.Timestamp(self.prices.index[-1])

    @property
    def is_synthetic(self) -> bool:
        """True if the dataset is synthetic (never to be presented as real)."""
        return self.metadata.synthetic

    @property
    def n_years(self) -> float:
        """Length of the analysis window in years."""
        return (self.end - self.start).days / config.DAYS_PER_YEAR


# ---------------------------------------------------------------------------
# Download
# ---------------------------------------------------------------------------
def download_prices(
    tickers: Mapping[str, str],
    timeout: int = config.DOWNLOAD_TIMEOUT_S,
) -> tuple[pd.DataFrame, dict[str, str]]:
    """Download the full daily history of adjusted closes from Yahoo Finance.

    Args:
        tickers: Mapping asset-class key -> Yahoo ticker.
        timeout: Per-request timeout in seconds.

    Returns:
        A tuple ``(prices, errors)``: prices with one column per asset class that succeeded,
        and a mapping asset-class key -> error message for the failures.
    """
    import yfinance as yf  # local import: optional at runtime when using the cache

    series: dict[str, pd.Series] = {}
    errors: dict[str, str] = {}
    for key, ticker in tickers.items():
        try:
            hist = yf.Ticker(ticker).history(
                period="max", interval="1d", auto_adjust=True, timeout=timeout
            )
        except Exception as exc:  # network errors, JSON errors, rate limits...
            errors[key] = f"{type(exc).__name__}: {exc}"
            logger.warning("Download failed for %s (%s): %s", key, ticker, exc)
            continue
        if hist is None or hist.empty or "Close" not in hist:
            errors[key] = "nessun dato restituito"
            logger.warning("No data for %s (%s)", key, ticker)
            continue
        close = hist["Close"].astype(float)
        close.index = _normalize_index(close.index)
        series[key] = close
        logger.info("Downloaded %s (%s): %d rows", key, ticker, len(close))
    prices = pd.DataFrame(series)
    return prices, errors


def download_dividends(tickers: Mapping[str, str]) -> dict[str, pd.Series]:
    """Download the distribution history (used only to document data coverage)."""
    import yfinance as yf

    out: dict[str, pd.Series] = {}
    for key, ticker in tickers.items():
        try:
            div = yf.Ticker(ticker).dividends
        except Exception as exc:
            logger.warning("Dividend download failed for %s: %s", ticker, exc)
            continue
        if div is not None and not div.empty:
            div.index = _normalize_index(div.index)
            out[key] = div
    return out


def _normalize_index(index: pd.Index) -> pd.DatetimeIndex:
    """Convert to a tz-naive, midnight-normalised DatetimeIndex."""
    idx = pd.DatetimeIndex(index)
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    return idx.normalize()


# ---------------------------------------------------------------------------
# Cache
# ---------------------------------------------------------------------------
def save_prices(prices: pd.DataFrame, metadata: DataMetadata, directory: Path) -> None:
    """Write prices (parquet) and metadata (JSON) to ``directory``."""
    directory.mkdir(parents=True, exist_ok=True)
    prices.to_parquet(directory / config.PRICES_FILE)
    (directory / config.METADATA_FILE).write_text(metadata.to_json(), encoding="utf-8")
    logger.info("Saved %d rows to %s", len(prices), directory)


def load_prices(directory: Path) -> tuple[pd.DataFrame, DataMetadata] | None:
    """Load prices and metadata from ``directory``; return None if absent or unreadable."""
    prices_path = directory / config.PRICES_FILE
    meta_path = directory / config.METADATA_FILE
    if not prices_path.exists() or not meta_path.exists():
        return None
    try:
        prices = pd.read_parquet(prices_path)
        metadata = DataMetadata.from_dict(json.loads(meta_path.read_text(encoding="utf-8")))
    except Exception as exc:
        logger.warning("Could not read cached data in %s: %s", directory, exc)
        return None
    prices.index = _normalize_index(prices.index)
    return prices, metadata


# ---------------------------------------------------------------------------
# Validation and alignment
# ---------------------------------------------------------------------------
def clean_prices(
    raw: pd.DataFrame,
    max_ffill: int = config.MAX_FFILL_DAYS,
    jump_threshold: float = config.JUMP_THRESHOLD,
) -> tuple[pd.DataFrame, ValidationReport]:
    """Sort, de-duplicate and sanitise raw prices; flag anomalous daily jumps.

    Rules:
        * the index is converted to tz-naive dates and sorted; duplicate dates keep the last;
        * prices <= 0 (and non-finite values) are treated as missing;
        * internal gaps of at most ``max_ffill`` consecutive days are forward-filled
          (stale price convention); leading NaNs (before inception) are left untouched;
        * daily moves larger than ``jump_threshold`` in absolute value are reported, not altered.
    """
    report = ValidationReport()
    prices = raw.copy()
    prices.index = _normalize_index(prices.index)
    prices = prices.sort_index()

    dup_mask = prices.index.duplicated(keep="last")
    report.duplicates_removed = int(dup_mask.sum())
    prices = prices[~dup_mask]

    prices = prices.apply(pd.to_numeric, errors="coerce").astype(float)
    bad = ~np.isfinite(prices.to_numpy()) | (prices.to_numpy() <= 0)
    existing = prices.notna().to_numpy()
    report.non_positive_removed = int((bad & existing).sum())
    prices = prices.mask(bad)

    for col in prices.columns:
        series = prices[col]
        first = series.first_valid_index()
        if first is None:
            report.messages.append(f"{col}: nessun prezzo valido")
            continue
        before = int(series.loc[first:].isna().sum())
        filled = series.loc[first:].ffill(limit=max_ffill)
        prices.loc[first:, col] = filled
        after = int(prices.loc[first:, col].isna().sum())
        report.values_forward_filled[col] = before - after

    returns = prices.pct_change(fill_method=None)
    for col in returns.columns:
        big = returns[col][returns[col].abs() > jump_threshold]
        for date, value in big.items():
            report.jumps.append(JumpEvent(pd.Timestamp(date), str(col), float(value)))
    if report.jumps:
        report.messages.append(
            f"{len(report.jumps)} variazioni giornaliere superiori al "
            f"{jump_threshold:.0%} segnalate per verifica"
        )
    return prices, report


def first_valid_dates(prices: pd.DataFrame) -> dict[str, pd.Timestamp]:
    """First date with a valid price for each column."""
    return {
        str(c): pd.Timestamp(prices[c].first_valid_index())
        for c in prices.columns
        if prices[c].first_valid_index() is not None
    }


def align_common_period(
    prices: pd.DataFrame, report: ValidationReport | None = None
) -> pd.DataFrame:
    """Restrict to the period where every instrument has data and drop incomplete rows."""
    if prices.empty:
        raise ValueError("Nessun prezzo disponibile")
    starts = [prices[c].first_valid_index() for c in prices.columns]
    ends = [prices[c].last_valid_index() for c in prices.columns]
    if any(s is None for s in starts):
        raise ValueError("Almeno uno strumento non ha prezzi validi")
    start, end = max(starts), min(ends)
    window = prices.loc[start:end]
    aligned = window.dropna(how="any")
    if report is not None:
        report.rows_dropped_in_alignment = len(window) - len(aligned)
    return aligned


def full_month_window(prices: pd.DataFrame) -> pd.DataFrame:
    """Trim to whole calendar months.

    The window starts on the last trading day of the first month (the base date for the
    first full monthly return) and ends on the last trading day of the last *complete* month.
    """
    if prices.empty:
        return prices
    idx = pd.DatetimeIndex(prices.index)
    month_ends = prices.groupby(idx.to_period("M")).tail(1).index
    if len(month_ends) < 2:
        raise ValueError("Storia troppo breve: servono almeno due fine mese")
    start = month_ends[0]
    last_date = idx[-1]
    last_bday = (last_date + pd.offsets.BMonthEnd(0)).normalize()
    end = month_ends[-1] if last_date >= last_bday else month_ends[-2]
    return prices.loc[start:end]


def monthly_prices_from_daily(prices: pd.DataFrame) -> pd.DataFrame:
    """Last available price of each calendar month (index = trading date of the month end)."""
    idx = pd.DatetimeIndex(prices.index)
    return prices.groupby(idx.to_period("M")).tail(1)


def build_market_data(
    raw: pd.DataFrame, metadata: DataMetadata, columns: Sequence[str] | None = None
) -> MarketData:
    """Run the whole validation pipeline and compute daily and monthly returns once.

    Args:
        raw: Raw prices, one column per instrument.
        metadata: Provenance of the prices.
        columns: Columns to keep, in order (default: the six model asset classes).
    """
    wanted = list(config.ASSET_CLASSES if columns is None else columns)
    missing = [c for c in wanted if c not in raw.columns]
    if missing:
        label = "Classi di attivo" if columns is None else "Strumenti"
        raise ValueError(f"{label} mancanti nei dati: {', '.join(missing)}")
    raw = raw[wanted]
    cleaned, report = clean_prices(raw)
    metadata.first_dates = {k: v.strftime("%Y-%m-%d") for k, v in first_valid_dates(raw).items()}
    metadata.last_dates = {
        str(c): pd.Timestamp(raw[c].last_valid_index()).strftime("%Y-%m-%d") for c in raw.columns
    }
    aligned = align_common_period(cleaned, report)
    common_start = pd.Timestamp(aligned.index[0])
    window = full_month_window(aligned)
    daily_returns = window.pct_change(fill_method=None).iloc[1:]
    monthly_prices = monthly_prices_from_daily(window)
    monthly_returns = monthly_prices.pct_change(fill_method=None).iloc[1:]
    return MarketData(
        prices=window,
        daily_returns=daily_returns,
        monthly_prices=monthly_prices,
        monthly_returns=monthly_returns,
        metadata=metadata,
        validation=report,
        common_start=common_start,
    )


# ---------------------------------------------------------------------------
# Synthetic fallback (clearly labelled, development and tests only)
# ---------------------------------------------------------------------------
_SYNTHETIC_PARAMS: dict[str, tuple[float, float]] = {
    # (annual drift, annual volatility) — arbitrary, plausible-looking, NOT market data
    config.EQ_GLOBAL: (0.07, 0.15),
    config.EQ_EM: (0.06, 0.18),
    config.BOND_GOV: (0.02, 0.05),
    config.BOND_CORP: (0.025, 0.045),
    config.GOLD: (0.04, 0.14),
    config.CASH: (0.01, 0.003),
}


def generate_synthetic_prices(
    start: str = "2012-01-02", end: str = "2024-12-31", seed: int = 7
) -> pd.DataFrame:
    """Generate SYNTHETIC daily prices (geometric Brownian motion, fixed correlations).

    For development and tests only: these numbers are not market data and must always be
    shown with an explicit "dati sintetici" warning.
    """
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start, end)
    keys = list(config.ASSET_CLASSES)
    corr = np.eye(len(keys))
    pairs = {
        (0, 1): 0.75,
        (0, 2): 0.0,
        (0, 3): 0.3,
        (2, 3): 0.7,
        (0, 4): 0.1,
        (1, 4): 0.15,
    }
    for (i, j), rho in pairs.items():
        corr[i, j] = corr[j, i] = rho
    vols = np.array([_SYNTHETIC_PARAMS[k][1] for k in keys])
    drifts = np.array([_SYNTHETIC_PARAMS[k][0] for k in keys])
    dt = 1.0 / config.TRADING_DAYS_PER_YEAR
    cov = np.outer(vols, vols) * corr * dt
    shocks = rng.multivariate_normal(np.zeros(len(keys)), cov, size=len(dates))
    log_ret = (drifts - 0.5 * vols**2) * dt + shocks
    log_ret[0] = 0.0
    prices = 100.0 * np.exp(np.cumsum(log_ret, axis=0))
    return pd.DataFrame(prices, index=dates, columns=keys)


def synthetic_metadata() -> DataMetadata:
    """Metadata for the synthetic dataset."""
    return DataMetadata(
        source="SINTETICO (moto browniano geometrico, parametri arbitrari)",
        synthetic=True,
        updated_at=datetime.now(UTC).isoformat(timespec="seconds"),
        tickers={k: i.ticker for k, i in config.INSTRUMENTS.items()},
        price_field="Prezzi simulati — NON sono dati di mercato",
        notes=["Dataset sintetico per sviluppo e test: non rappresenta dati reali."],
    )


# ---------------------------------------------------------------------------
# Entry point used by the app
# ---------------------------------------------------------------------------
def snapshot_signature(directories: Sequence[Path] | None = None) -> str:
    """Fingerprint of the saved data files (name, size, modification time).

    The app caches the loaded data for the whole process; passing this signature as a cache
    key makes it reload the files as soon as they change (e.g. after the monthly automatic
    refresh is pulled by the hosting service), without a restart.
    """
    dirs = directories if directories is not None else (config.CACHE_DIR, config.SAMPLE_DIR)
    parts: list[str] = []
    for directory in dirs:
        if not directory.is_dir():
            continue
        for path in sorted(directory.iterdir()):
            if path.suffix in {".parquet", ".json"}:
                stat = path.stat()
                parts.append(f"{directory.name}/{path.name}:{stat.st_size}:{stat.st_mtime_ns}")
    return "|".join(parts)


def load_raw_prices(
    allow_download: bool = False, allow_synthetic: bool = True
) -> tuple[pd.DataFrame, DataMetadata]:
    """Return raw prices from the first available source.

    Order: local cache (``data/cache``) -> committed snapshot (``data/sample``) ->
    live download (if allowed) -> synthetic dataset (if allowed, always labelled).
    """
    for directory in (config.CACHE_DIR, config.SAMPLE_DIR):
        loaded = load_prices(directory)
        if loaded is not None:
            logger.info("Loaded prices from %s", directory)
            return loaded
    if allow_download:
        tickers = {k: i.ticker for k, i in config.INSTRUMENTS.items()}
        prices, errors = download_prices(tickers)
        if not errors and not prices.empty:
            meta = DataMetadata(
                source="Yahoo Finance (yfinance)",
                synthetic=False,
                updated_at=datetime.now(UTC).isoformat(timespec="seconds"),
                tickers=tickers,
            )
            return prices, meta
        logger.warning("Live download incomplete: %s", errors)
    if allow_synthetic:
        logger.warning("Falling back to SYNTHETIC data")
        return generate_synthetic_prices(), synthetic_metadata()
    raise RuntimeError("Nessuna fonte dati disponibile")


def load_market_data(allow_download: bool = False, allow_synthetic: bool = True) -> MarketData:
    """Load raw prices from the best available source and build ``MarketData``."""
    raw, meta = load_raw_prices(allow_download=allow_download, allow_synthetic=allow_synthetic)
    return build_market_data(raw, meta)
