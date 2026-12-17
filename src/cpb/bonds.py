"""Single bonds valued from the ECB yield curve (theoretical prices, not market quotes).

Free daily prices of individual bonds (BTP, Bund, corporate bonds) are not available from
Yahoo Finance. This module *estimates* them:

1. the euro-area government yield curve published daily by the ECB since September 2004
   (Svensson model, six parameters, all central-government bonds of the euro area) gives
   a zero-coupon rate for every maturity;
2. a country spread is added: the monthly 10-year yield of the issuer's country (ECB
   long-term interest-rate statistics) minus the 10-year rate of the euro-area curve,
   interpolated day by day and applied to every maturity (flat spread);
3. corporate bonds use the euro-area curve plus a constant credit spread chosen by the
   user (an assumption, shown as such);
4. each remaining cash flow is discounted at its maturity: the result is the theoretical
   dirty price; the total-return index reinvests coupons in the bond.

The price is a model estimate: it ignores liquidity, the issuer's own curve shape, the
cheapest-to-deliver and benchmark effects and any change in the issuer's credit quality
not reflected in the country spread. It is always labelled as an estimate in the app.
"""

from __future__ import annotations

import io
import json
import logging
import time
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from cpb import config
from cpb.universe import DownloadError, PriceHistory

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Data sources (ECB Data Portal)
# ---------------------------------------------------------------------------
SVENSSON_PARAMS: tuple[str, ...] = ("BETA0", "BETA1", "BETA2", "BETA3", "TAU1", "TAU2")
CURVE_KEY = "YC/B.U2.EUR.4F.G_N_C.SV_C_YM.{param}"
COUNTRY_KEY = "IRS/M.{country}.L.L40.CI.0000.EUR.N.Z"
ECB_URL = (
    "https://data-api.ecb.europa.eu/service/data/{key}"
    "?format=csvdata&detail=dataonly&startPeriod=2004-01-01"
)
CURVE_FILE = "ecb_curve.parquet"
COUNTRY_FILE = "ecb_country_10y.parquet"
META_FILE = "ecb_curve_metadata.json"

# Issuers: label, ECB country code for the spread (None = euro-area curve), government?
ISSUERS: dict[str, tuple[str, str | None, bool]] = {
    "IT": ("Italia (BTP)", "IT", True),
    "DE": ("Germania (Bund)", "DE", True),
    "FR": ("Francia (OAT)", "FR", True),
    "ES": ("Spagna (Bonos)", "ES", True),
    "EA": ("Altro Stato dell'area euro (curva media)", None, True),
    "CORP": ("Obbligazione societaria in euro", None, False),
}
FREQUENCIES: dict[int, str] = {1: "Annuale", 2: "Semestrale"}
DAYS_PER_YEAR = 365.25
MAX_YEARS_TO_MATURITY = 50.0
CURVE_RELIABLE_YEARS = 30.0
NOMINAL = 100.0


@dataclass(frozen=True)
class CurveData:
    """Daily Svensson parameters and monthly country 10-year yields (both in percent)."""

    params: pd.DataFrame
    country_10y: pd.DataFrame
    updated_at: str = ""

    @property
    def start(self) -> pd.Timestamp:
        return pd.Timestamp(self.params.index[0])

    @property
    def end(self) -> pd.Timestamp:
        return pd.Timestamp(self.params.index[-1])


def _read_ecb(key: str, timeout: int) -> pd.Series:
    import requests  # verifies TLS with certifi (urllib fails with uv's Python)

    url = ECB_URL.format(key=key)
    last: Exception | None = None
    for attempt in range(4):
        try:
            response = requests.get(url, timeout=timeout)
            response.raise_for_status()
            frame = pd.read_csv(io.BytesIO(response.content))
            return pd.Series(
                pd.to_numeric(frame["OBS_VALUE"], errors="coerce").to_numpy(),
                index=frame["TIME_PERIOD"].astype(str),
            ).dropna()
        except requests.RequestException as exc:  # the ECB API is slow at times: retry
            last = exc
            time.sleep(3.0 * (attempt + 1))
    raise DownloadError(f"BCE {key}: download non riuscito ({type(last).__name__})")


def download_curve(timeout: int = 120) -> CurveData:
    """Download Svensson parameters and country yields from the ECB (network, slow)."""
    params = {}
    for p in SVENSSON_PARAMS:
        s = _read_ecb(CURVE_KEY.format(param=p), timeout)
        s.index = pd.to_datetime(s.index)
        params[p] = s
    countries = {}
    for code in sorted({c for _, c, _ in ISSUERS.values() if c}):
        s = _read_ecb(COUNTRY_KEY.format(country=code), timeout)
        s.index = pd.PeriodIndex(s.index, freq="M").to_timestamp(how="start")
        countries[code] = s
    return CurveData(
        params=pd.DataFrame(params).sort_index().dropna(),
        country_10y=pd.DataFrame(countries).sort_index(),
        updated_at=datetime.now(UTC).isoformat(timespec="seconds"),
    )


def save_curve(curve: CurveData, directory: Path) -> None:
    """Persist the curve snapshot (parquet + metadata JSON)."""
    directory.mkdir(parents=True, exist_ok=True)
    curve.params.to_parquet(directory / CURVE_FILE)
    curve.country_10y.to_parquet(directory / COUNTRY_FILE)
    meta = {
        "updated_at": curve.updated_at,
        "source": "BCE Data Portal",
        "curve": CURVE_KEY,
        "country_10y": COUNTRY_KEY,
        "start": str(curve.start.date()),
        "end": str(curve.end.date()),
    }
    (directory / META_FILE).write_text(json.dumps(meta, indent=2), encoding="utf-8")


def load_curve(directory: Path | None = None) -> CurveData | None:
    """Load the curve (local cache first, then the committed snapshot; ``None`` if missing)."""
    if directory is None:
        for candidate in (config.CACHE_DIR, config.SAMPLE_DIR):
            if (candidate / CURVE_FILE).exists():
                return load_curve(candidate)
        return None
    try:
        params = pd.read_parquet(directory / CURVE_FILE)
        country = pd.read_parquet(directory / COUNTRY_FILE)
        meta = json.loads((directory / META_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        logger.warning("ECB curve snapshot not available: %s", exc)
        return None
    params.index = pd.DatetimeIndex(params.index)
    country.index = pd.DatetimeIndex(country.index)
    return CurveData(params=params, country_10y=country, updated_at=str(meta.get("updated_at")))


# ---------------------------------------------------------------------------
# Curve maths
# ---------------------------------------------------------------------------
def svensson_spot(params: np.ndarray, maturities: np.ndarray) -> np.ndarray:
    """Continuously compounded zero rates (percent) of the Svensson model.

    Args:
        params: Array ``(..., 6)`` with beta0..beta3, tau1, tau2.
        maturities: Years to maturity, broadcastable against ``params[..., 0]``.
    """
    p = np.asarray(params, dtype=float)
    m = np.maximum(np.asarray(maturities, dtype=float), 1e-6)
    b0, b1, b2, b3, t1, t2 = (p[..., i] for i in range(6))
    x1 = m / t1
    x2 = m / t2
    f1 = (1.0 - np.exp(-x1)) / x1
    f2 = f1 - np.exp(-x1)
    f3 = (1.0 - np.exp(-x2)) / x2 - np.exp(-x2)
    return b0 + b1 * f1 + b2 * f2 + b3 * f3


def curve_10y(curve: CurveData) -> pd.Series:
    """Daily 10-year spot rate of the euro-area curve (percent)."""
    return pd.Series(
        svensson_spot(curve.params[list(SVENSSON_PARAMS)].to_numpy(), 10.0),
        index=curve.params.index,
    )


def country_spread(curve: CurveData, country: str | None, index: pd.DatetimeIndex) -> pd.Series:
    """Daily spread (percentage points, continuous compounding) of a country over the curve.

    The ECB country yield is a monthly average with annual compounding: it is converted to
    continuous compounding, compared with the monthly average of the curve's 10-year rate,
    placed in the middle of the month and interpolated linearly between months (no jumps
    at month ends). Before the first and after the last month the nearest value is used.
    """
    if country is None:
        return pd.Series(0.0, index=index)
    if country not in curve.country_10y:
        raise ValueError(f"Rendimenti a 10 anni non disponibili per {country}")
    y = curve.country_10y[country].dropna()
    y_cont = 100.0 * np.log1p(y / 100.0)
    z10 = curve_10y(curve)
    z10_m = z10.groupby(z10.index.to_period("M")).mean()
    months = pd.PeriodIndex(y_cont.index, freq="M")
    spread = pd.Series(y_cont.to_numpy() - z10_m.reindex(months).to_numpy(), index=months)
    spread = spread.dropna()
    if spread.empty:
        return pd.Series(0.0, index=index)
    mid = spread.index.to_timestamp(how="start") + pd.Timedelta(days=14)
    s = pd.Series(spread.to_numpy(), index=mid)
    full = s.reindex(s.index.union(index)).interpolate(method="time").ffill().bfill()
    return full.reindex(index)


# ---------------------------------------------------------------------------
# Bonds
# ---------------------------------------------------------------------------
def _add_months(d: date, months: int) -> date:
    ts = pd.Timestamp(d) + pd.DateOffset(months=months)
    return ts.date()


@dataclass(frozen=True)
class BondSpec:
    """A fixed-rate bullet bond described by the user.

    Attributes:
        issuer: Key of ``ISSUERS``.
        coupon: Annual coupon as a decimal (0.035 for 3.5%).
        maturity: Redemption date (at 100).
        issue_date: First day the bond exists (prices start from here).
        frequency: Coupons per year (1 or 2).
        extra_spread_bps: Spread added to the curve, in basis points (credit spread of a
            corporate bond, or an adjustment for a government bond).
        isin: Optional ISIN typed by the user (not verified by the app).
        name: Optional display name.
    """

    issuer: str
    coupon: float
    maturity: date
    issue_date: date
    frequency: int = 2
    extra_spread_bps: float = 0.0
    isin: str = ""
    name: str = ""

    def __post_init__(self) -> None:
        if self.issuer not in ISSUERS:
            raise ValueError(f"Emittente non valido: {self.issuer}")
        if not 0.0 <= self.coupon <= 0.20:
            raise ValueError("La cedola deve essere tra 0% e 20%")
        if self.frequency not in FREQUENCIES:
            raise ValueError("La frequenza delle cedole deve essere annuale o semestrale")
        if self.maturity <= self.issue_date:
            raise ValueError("La scadenza deve essere successiva alla data di emissione")
        years = (self.maturity - self.issue_date).days / DAYS_PER_YEAR
        if years > MAX_YEARS_TO_MATURITY:
            raise ValueError(f"Durata superiore a {MAX_YEARS_TO_MATURITY:.0f} anni")
        if not -200.0 <= self.extra_spread_bps <= 2000.0:
            raise ValueError("Lo spread aggiuntivo deve essere tra -200 e 2.000 punti base")

    @property
    def is_government(self) -> bool:
        return ISSUERS[self.issuer][2]

    @property
    def country(self) -> str | None:
        return ISSUERS[self.issuer][1]

    @property
    def ticker(self) -> str:
        """Identifier used as column name: the ISIN if given, else a readable code."""
        if self.isin.strip():
            return self.isin.strip().upper()
        return f"{self.issuer}-{100 * self.coupon:.2f}-{self.maturity:%Y%m%d}"

    @property
    def display_name(self) -> str:
        if self.name.strip():
            return self.name.strip()
        prefix = {"IT": "BTP", "DE": "Bund", "FR": "OAT", "ES": "Bonos", "EA": "Titolo di Stato"}
        label = prefix.get(self.issuer, "Obbligazione societaria")
        coupon = f"{100 * self.coupon:.2f}".replace(".", ",")
        return f"{label} {coupon}% {self.maturity:%m/%Y} (stima)"

    def coupon_dates(self) -> list[date]:
        """Regular coupon dates after the issue date, counted back from maturity."""
        step = 12 // self.frequency
        dates: list[date] = []
        k = 0
        while True:
            d = _add_months(self.maturity, -step * k)
            if d <= self.issue_date:
                break
            dates.append(d)
            k += 1
        return sorted(dates)

    def cash_flows(self) -> pd.Series:
        """Cash flows per 100 of nominal: coupons, plus 100 at maturity."""
        cpn = NOMINAL * self.coupon / self.frequency
        dates = self.coupon_dates()
        flows = pd.Series(cpn, index=pd.DatetimeIndex(dates), dtype=float)
        flows.iloc[-1] += NOMINAL
        return flows


@dataclass
class BondValuation:
    """Theoretical price history of a bond."""

    spec: BondSpec
    dirty: pd.Series
    total_return: pd.Series
    coupons_paid: pd.Series
    discount_rate: pd.Series  # 10-year rate + spreads applied (percent, for display)

    @property
    def last_price(self) -> float:
        return float(self.dirty.iloc[-1])


def value_bond(spec: BondSpec, curve: CurveData) -> BondValuation:
    """Daily theoretical dirty price and total-return index of ``spec``.

    Raises:
        ValueError: if the bond has already matured or did not exist in the curve period.
    """
    flows = spec.cash_flows()
    start = max(pd.Timestamp(spec.issue_date), curve.start)
    end = min(pd.Timestamp(spec.maturity) - pd.Timedelta(days=1), curve.end)
    if pd.Timestamp(spec.maturity) <= curve.end:
        raise ValueError(
            f"Il titolo scade il {spec.maturity:%d/%m/%Y}, prima della fine dei dati della "
            f"curva ({curve.end:%d/%m/%Y}): scegli un titolo ancora in circolazione."
        )
    if start > end:
        raise ValueError("Il titolo non esiste nel periodo coperto dalla curva BCE")
    params = curve.params.loc[start:end, list(SVENSSON_PARAMS)]
    index = pd.DatetimeIndex(params.index)
    spread = country_spread(curve, spec.country, index).to_numpy() + spec.extra_spread_bps / 100

    cf_dates = flows.index.to_numpy(dtype="datetime64[D]")
    days = (cf_dates[None, :] - index.to_numpy(dtype="datetime64[D]")[:, None]).astype(float)
    t = days / DAYS_PER_YEAR
    alive = t > 0
    z = svensson_spot(params.to_numpy()[:, None, :], np.where(alive, t, 1.0))
    rate = (z + spread[:, None]) / 100.0
    pv = np.where(alive, flows.to_numpy()[None, :] * np.exp(-rate * np.where(alive, t, 0.0)), 0.0)
    dirty = pd.Series(pv.sum(axis=1), index=index)

    # coupons paid between two consecutive pricing dates (credited on the later one)
    paid = np.zeros(len(index))
    positions = index.searchsorted(flows.index)
    for pos, amount in zip(positions, flows.to_numpy(), strict=True):
        if 0 < pos < len(index):
            paid[pos] += amount
    coupons = pd.Series(paid, index=index)
    growth = (dirty + coupons) / dirty.shift(1)
    tr = dirty.iloc[0] * growth.fillna(1.0).cumprod()
    z10 = svensson_spot(params.to_numpy(), 10.0)
    return BondValuation(
        spec=spec,
        dirty=dirty,
        total_return=tr,
        coupons_paid=coupons[coupons > 0],
        discount_rate=pd.Series(z10 + spread, index=index),
    )


def yield_to_maturity(spec: BondSpec, price: float, on: pd.Timestamp) -> float:
    """Annual-compounding yield that equates the remaining cash flows to ``price``."""
    from scipy.optimize import brentq

    flows = spec.cash_flows()
    flows = flows[flows.index > on]
    t = (flows.index - on).days.to_numpy() / DAYS_PER_YEAR
    cf = flows.to_numpy()

    def f(y: float) -> float:
        return float((cf / (1.0 + y) ** t).sum() - price)

    return float(brentq(f, -0.5, 2.0))


def modified_duration(spec: BondSpec, price: float, on: pd.Timestamp) -> float:
    """Modified duration (years) at the yield implied by ``price``."""
    y = yield_to_maturity(spec, price, on)
    flows = spec.cash_flows()
    flows = flows[flows.index > on]
    t = (flows.index - on).days.to_numpy() / DAYS_PER_YEAR
    pv = flows.to_numpy() / (1.0 + y) ** t
    return float((t * pv).sum() / pv.sum() / (1.0 + y))


def to_price_history(valuation: BondValuation) -> PriceHistory:
    """The valuation as a ``PriceHistory`` (euro), so the builder treats it like any ticker.

    ``adj_close`` is the total-return index (coupons reinvested), ``close`` the dirty price
    and ``dividends`` the coupons: coupon yields are then taxed when paid, as dividends.
    """
    spec = valuation.spec
    return PriceHistory(
        ticker=spec.ticker,
        adj_close=valuation.total_return,
        close=valuation.dirty,
        dividends=valuation.coupons_paid,
        currency="EUR",
        name=spec.display_name,
        quote_type="BOND",
        exchange="Stima BCE",
        notes=[f"{spec.ticker}: prezzo teorico stimato dalla curva BCE, non una quotazione"],
    )


def describe(valuation: BondValuation) -> Mapping[str, float | str]:
    """Headline figures at the last curve date (price, yield, duration)."""
    on = pd.Timestamp(valuation.dirty.index[-1])
    price = valuation.last_price
    years = (pd.Timestamp(valuation.spec.maturity) - on).days / DAYS_PER_YEAR
    return {
        "date": on.strftime("%d/%m/%Y"),
        "price": price,
        "ytm": yield_to_maturity(valuation.spec, price, on),
        "duration": modified_duration(valuation.spec, price, on),
        "years_to_maturity": years,
    }


__all__ = [
    "FREQUENCIES",
    "ISSUERS",
    "BondSpec",
    "BondValuation",
    "CurveData",
    "country_spread",
    "describe",
    "download_curve",
    "load_curve",
    "modified_duration",
    "save_curve",
    "svensson_spot",
    "to_price_history",
    "value_bond",
    "yield_to_maturity",
]
