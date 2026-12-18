"""Single bonds valued from the ECB yield curves (theoretical prices, not market quotes).

Free daily prices of individual bonds (BTP, Bund, corporate bonds) are not available from
Yahoo Finance. This module *estimates* them from two zero-coupon curves the ECB publishes
every business day since September 2004 (Svensson model, six parameters each): the curve of
all euro-area central-government bonds (the *average* curve) and the curve of the AAA-rated
ones (close to the Bund curve).

Issuer curves:

1. **Governments with a country spread** (Italy, Spain, France, Germany): the country's
   spread over the AAA curve follows the gap between the two ECB curves, which measures the
   euro-area sovereign risk premium at each maturity on each day::

       z_country(t, m) = z_AAA(t, m) + s(t) * gap(t, m) / gap10(t)

   ``s`` is the country's 10-year spread over the AAA curve (ECB monthly long-term yield
   statistics, interpolated by day) and ``gap10`` the monthly average of the gap at 10
   years. The spread therefore differs by maturity and moves daily, while its monthly
   average at 10 years matches the published country yield. Guards: when the gap is too
   small to measure its shape (2004-2008) the spread tends to be the same at all
   maturities; issuers that yield less than the AAA curve (Germany) keep a constant spread;
   the shape factor is capped.
2. **Other euro-area governments**: the average curve.
3. **Corporate bonds**: the AAA curve plus a constant credit spread chosen by the user (an
   assumption, shown as such).

Each remaining cash flow is discounted at its own maturity: the result is the theoretical
dirty (*tel quel*) price. The clean (*secco*) price subtracts the interest accrued since the
last coupon (ACT/ACT ICMA, the BTP convention; a short first coupon is paid pro rata). The
total-return index reinvests coupons in the bond.

The price is a model estimate: it ignores liquidity, benchmark and cheapest-to-deliver
effects and any change in an issuer's credit quality not reflected in its spread. It is
always labelled as an estimate in the app. Snapshots saved without the AAA curve fall back to
the earlier model (country 10-year spread over the average curve, equal at all maturities).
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

from cpb import config, taxes
from cpb.universe import DownloadError, PriceHistory

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Data sources (ECB Data Portal)
# ---------------------------------------------------------------------------
SVENSSON_PARAMS: tuple[str, ...] = ("BETA0", "BETA1", "BETA2", "BETA3", "TAU1", "TAU2")
CURVE_KEY = "YC/B.U2.EUR.4F.{curve}.SV_C_YM.{param}"
AVERAGE_CURVE = "G_N_C"  # all euro-area central-government bonds
AAA_CURVE = "G_N_A"  # AAA-rated euro-area central-government bonds
COUNTRY_KEY = "IRS/M.{country}.L.L40.CI.0000.EUR.N.Z"
ECB_URL = (
    "https://data-api.ecb.europa.eu/service/data/{key}"
    "?format=csvdata&detail=dataonly&startPeriod=2004-01-01"
)
CURVE_FILE = "ecb_curve.parquet"
AAA_FILE = "ecb_curve_aaa.parquet"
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
FREQUENCIES: dict[int, str] = {1: "Annuale", 2: "Semestrale", 4: "Trimestrale"}
DAYS_PER_YEAR = 365.25
MAX_YEARS_TO_MATURITY = 50.0
CURVE_RELIABLE_YEARS = 30.0
NOMINAL = 100.0
GAP_MIN = 0.15  # pp: below this the average-minus-AAA gap is too small to read its shape
SHAPE_MAX = 3.0  # cap on the maturity shape factor of the country spread


@dataclass(frozen=True)
class CurveData:
    """Daily Svensson parameters and monthly country 10-year yields (all in percent).

    Attributes:
        params: Parameters of the average curve (all euro-area government bonds).
        country_10y: Monthly 10-year yields by country (annual compounding).
        updated_at: Download time (ISO format).
        aaa_params: Parameters of the AAA curve; ``None`` in snapshots saved before it was
            used (bonds are then valued with the earlier flat-spread model).
    """

    params: pd.DataFrame
    country_10y: pd.DataFrame
    updated_at: str = ""
    aaa_params: pd.DataFrame | None = None

    @property
    def has_aaa(self) -> bool:
        return self.aaa_params is not None and not self.aaa_params.empty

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


def _download_params(curve_code: str, timeout: int) -> pd.DataFrame:
    params = {}
    for p in SVENSSON_PARAMS:
        s = _read_ecb(CURVE_KEY.format(curve=curve_code, param=p), timeout)
        s.index = pd.to_datetime(s.index)
        params[p] = s
    return pd.DataFrame(params).sort_index().dropna()


def download_curve(timeout: int = 120) -> CurveData:
    """Download both ECB curves and the country yields (network, slow)."""
    params = _download_params(AVERAGE_CURVE, timeout)
    aaa = _download_params(AAA_CURVE, timeout)
    countries = {}
    for code in sorted({c for _, c, _ in ISSUERS.values() if c}):
        s = _read_ecb(COUNTRY_KEY.format(country=code), timeout)
        s.index = pd.PeriodIndex(s.index, freq="M").to_timestamp(how="start")
        countries[code] = s
    return CurveData(
        params=params,
        country_10y=pd.DataFrame(countries).sort_index(),
        updated_at=datetime.now(UTC).isoformat(timespec="seconds"),
        aaa_params=aaa,
    )


def save_curve(curve: CurveData, directory: Path) -> None:
    """Persist the curve snapshot (parquet + metadata JSON)."""
    directory.mkdir(parents=True, exist_ok=True)
    curve.params.to_parquet(directory / CURVE_FILE)
    curve.country_10y.to_parquet(directory / COUNTRY_FILE)
    if curve.aaa_params is not None:
        curve.aaa_params.to_parquet(directory / AAA_FILE)
    meta = {
        "updated_at": curve.updated_at,
        "source": "BCE Data Portal",
        "curve": CURVE_KEY.format(curve=AVERAGE_CURVE, param="{param}"),
        "curve_aaa": CURVE_KEY.format(curve=AAA_CURVE, param="{param}"),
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
    aaa: pd.DataFrame | None = None
    if (directory / AAA_FILE).exists():
        try:
            aaa = pd.read_parquet(directory / AAA_FILE)
            aaa.index = pd.DatetimeIndex(aaa.index)
        except (OSError, ValueError) as exc:
            logger.warning("ECB AAA curve not available, flat spreads used: %s", exc)
            aaa = None
    return CurveData(
        params=params,
        country_10y=country,
        updated_at=str(meta.get("updated_at")),
        aaa_params=aaa,
    )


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


K = list(SVENSSON_PARAMS)


def curve_10y(curve: CurveData) -> pd.Series:
    """Daily 10-year spot rate of the average euro-area curve (percent)."""
    return pd.Series(svensson_spot(curve.params[K].to_numpy(), 10.0), index=curve.params.index)


def aaa_params(curve: CurveData) -> pd.DataFrame:
    """AAA curve parameters on the dates of the average curve (last value carried forward)."""
    if curve.aaa_params is None:
        raise ValueError("Curva AAA non disponibile")
    return curve.aaa_params[K].reindex(curve.params.index).ffill().bfill()


def _monthly_mean(series: pd.Series) -> pd.Series:
    return series.groupby(series.index.to_period("M")).mean()


def _mid_month_daily(monthly: pd.Series, index: pd.DatetimeIndex) -> pd.Series:
    """Monthly values placed mid-month and interpolated linearly day by day.

    No jumps at month ends; before the first and after the last month the nearest value is
    used. All ``NaN`` if there are no values.
    """
    monthly = monthly.dropna()
    if monthly.empty:
        return pd.Series(np.nan, index=index)
    mid = pd.PeriodIndex(monthly.index, freq="M").to_timestamp(how="start") + pd.Timedelta(days=14)
    s = pd.Series(monthly.to_numpy(), index=mid)
    full = s.reindex(s.index.union(index)).interpolate(method="time").ffill().bfill()
    return full.reindex(index)


def _country_yield(curve: CurveData, country: str) -> pd.Series:
    """Monthly 10-year yield of ``country``, continuous compounding (percent, PeriodIndex)."""
    if country not in curve.country_10y:
        raise ValueError(f"Rendimenti a 10 anni non disponibili per {country}")
    y = curve.country_10y[country].dropna()
    return pd.Series(
        100.0 * np.log1p(y.to_numpy() / 100.0), index=pd.PeriodIndex(y.index, freq="M")
    )


def country_spread(curve: CurveData, country: str | None, index: pd.DatetimeIndex) -> pd.Series:
    """Daily 10-year spread (percentage points, continuous) of a country over the average curve.

    Used by the earlier flat-spread model (snapshots without the AAA curve). The ECB country
    yield is a monthly average with annual compounding: it is converted to continuous
    compounding, compared with the monthly average of the curve's 10-year rate and
    interpolated day by day.
    """
    if country is None:
        return pd.Series(0.0, index=index)
    y = _country_yield(curve, country)
    z10_m = _monthly_mean(curve_10y(curve))
    spread = pd.Series(y.to_numpy() - z10_m.reindex(y.index).to_numpy(), index=y.index)
    return _mid_month_daily(spread, index).fillna(0.0)


def aaa_spread_inputs(
    curve: CurveData, country: str, index: pd.DatetimeIndex
) -> tuple[pd.Series, pd.Series]:
    """Inputs of the country spread model, day by day (percentage points).

    Returns:
        The country's 10-year spread over the AAA curve and the monthly average gap between
        the average and the AAA curves at 10 years, both interpolated mid-month.
    """
    y = _country_yield(curve, country)
    a10 = pd.Series(svensson_spot(aaa_params(curve).to_numpy(), 10.0), index=curve.params.index)
    gap10 = curve_10y(curve) - a10
    spread = pd.Series(y.to_numpy() - _monthly_mean(a10).reindex(y.index).to_numpy(), index=y.index)
    return _mid_month_daily(spread, index), _mid_month_daily(_monthly_mean(gap10), index)


def issuer_zero_rates(
    spec: BondSpec, curve: CurveData, index: pd.DatetimeIndex, maturities: np.ndarray
) -> np.ndarray:
    """Zero rates (percent, continuous compounding) of the issuer of ``spec``.

    Args:
        spec: The bond (issuer and extra spread).
        curve: ECB curves.
        index: Pricing days (dates of ``curve.params``).
        maturities: Years to maturity, shape ``(len(index), n)``.

    Returns:
        Array ``(len(index), n)``: see the module docstring for the model.
    """
    t = np.asarray(maturities, dtype=float)
    z_avg = svensson_spot(curve.params.loc[index, K].to_numpy()[:, None, :], t)
    extra = spec.extra_spread_bps / 100.0
    if not curve.has_aaa:  # earlier model: flat 10-year spread over the average curve
        flat = country_spread(curve, spec.country, index).to_numpy()[:, None]
        return z_avg + flat + extra
    z_aaa = svensson_spot(aaa_params(curve).loc[index].to_numpy()[:, None, :], t)
    if not spec.is_government:
        return z_aaa + extra
    if spec.country is None:
        return z_avg + extra
    s10, gap10 = (
        x.fillna(0.0).to_numpy()[:, None] for x in aaa_spread_inputs(curve, spec.country, index)
    )
    shape = np.clip((z_avg - z_aaa) / np.maximum(gap10, 1e-6), 0.0, SHAPE_MAX)
    weight = np.clip(gap10 / GAP_MIN, 0.0, 1.0) * (s10 > 0)
    return z_aaa + s10 * (1.0 + weight * (shape - 1.0)) + extra


# ---------------------------------------------------------------------------
# Bonds
# ---------------------------------------------------------------------------
def _add_months(d: date, months: int) -> date:
    ts = pd.Timestamp(d) + pd.DateOffset(months=months)
    return ts.date()


def _days(later: np.ndarray, earlier: np.ndarray) -> np.ndarray:
    return (
        np.asarray(later, dtype="datetime64[D]") - np.asarray(earlier, dtype="datetime64[D]")
    ).astype(float)


@dataclass(frozen=True)
class BondSpec:
    """A fixed-rate bullet bond described by the user.

    Attributes:
        issuer: Key of ``ISSUERS``.
        coupon: Annual coupon as a decimal (0.035 for 3.5%).
        maturity: Redemption date (at 100).
        issue_date: Start of interest accrual (prices start from here). If it falls between
            two coupon dates, the first coupon is short and paid pro rata.
        frequency: Coupons per year (1, 2 or 4).
        extra_spread_bps: Spread added to the issuer curve, in basis points (credit spread
            of a corporate bond over the AAA curve, or an adjustment for a government bond).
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
            raise ValueError(
                "La frequenza delle cedole deve essere annuale, semestrale o trimestrale"
            )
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
    def tax_rate(self) -> float:
        """Italian rate on coupons and gains: 12.5% for euro-area governments, else 26%."""
        return taxes.GOVT_BOND_RATE if self.is_government else taxes.CAPITAL_GAINS_RATE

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

    @property
    def regular_coupon(self) -> float:
        """Coupon paid on each regular date, per 100 of nominal."""
        return NOMINAL * self.coupon / self.frequency

    def regular_dates(self) -> list[date]:
        """Regular coupon dates counted back from maturity.

        The first date is the last one on or before the issue date (start of the first
        coupon period), the last one is the maturity.
        """
        step = 12 // self.frequency
        dates: list[date] = []
        k = 0
        while True:
            d = _add_months(self.maturity, -step * k)
            dates.append(d)
            if d <= self.issue_date:
                break
            k += 1
        return sorted(dates)

    def coupon_dates(self) -> list[date]:
        """Coupon payment dates after the issue date."""
        return self.regular_dates()[1:]

    def cash_flows(self) -> pd.Series:
        """Cash flows per 100 of nominal: coupons, plus 100 at maturity.

        A short first period (issue date between two coupon dates) pays the coupon pro rata
        of the days elapsed (ACT/ACT ICMA).
        """
        regular = self.regular_dates()
        amounts = np.full(len(regular) - 1, self.regular_coupon)
        first_start, first_end = regular[0], regular[1]
        if first_start < self.issue_date:
            amounts[0] *= (first_end - self.issue_date).days / (first_end - first_start).days
        flows = pd.Series(amounts, index=pd.DatetimeIndex(regular[1:]), dtype=float)
        flows.iloc[-1] += NOMINAL
        return flows

    def accrued_interest(self, on: pd.DatetimeIndex) -> np.ndarray:
        """Interest accrued since the last coupon (ACT/ACT ICMA), per 100 of nominal.

        Zero on coupon dates and outside the life of the bond. In the first period interest
        accrues from the issue date.
        """
        on = pd.DatetimeIndex(on)
        regular = pd.DatetimeIndex(self.regular_dates())
        nxt = regular.searchsorted(on, side="right")
        alive = (nxt > 0) & (nxt < len(regular)) & (on >= pd.Timestamp(self.issue_date))
        nxt = np.clip(nxt, 1, len(regular) - 1)
        end = regular[nxt].to_numpy()
        prev = regular[nxt - 1].to_numpy()
        start = np.maximum(prev, np.datetime64(self.issue_date, "ns"))
        accrued = self.regular_coupon * _days(on.to_numpy(), start) / _days(end, prev)
        return np.where(alive, accrued, 0.0)


@dataclass
class BondValuation:
    """Theoretical price history of a bond (per 100 of nominal)."""

    spec: BondSpec
    dirty: pd.Series
    clean: pd.Series
    total_return: pd.Series
    coupons_paid: pd.Series
    spread_bps: float  # issuer spread over the AAA curve at the bond's maturity, last day

    @property
    def last_price(self) -> float:
        return float(self.dirty.iloc[-1])


def value_bond(spec: BondSpec, curve: CurveData) -> BondValuation:
    """Daily theoretical prices (dirty and clean) and total-return index of ``spec``.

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
    index = pd.DatetimeIndex(curve.params.loc[start:end].index)

    t = _days(flows.index.to_numpy()[None, :], index.to_numpy()[:, None]) / DAYS_PER_YEAR
    alive = t > 0
    rate = issuer_zero_rates(spec, curve, index, np.where(alive, t, 1.0)) / 100.0
    pv = np.where(alive, flows.to_numpy()[None, :] * np.exp(-rate * np.where(alive, t, 0.0)), 0.0)
    dirty = pd.Series(pv.sum(axis=1), index=index)
    clean = dirty - spec.accrued_interest(index)

    # coupons paid between two consecutive pricing dates (credited on the later one)
    paid = np.zeros(len(index))
    positions = index.searchsorted(flows.index)
    for pos, amount in zip(positions, flows.to_numpy(), strict=True):
        if 0 < pos < len(index):
            paid[pos] += amount
    coupons = pd.Series(paid, index=index)
    growth = (dirty + coupons) / dirty.shift(1)
    tr = dirty.iloc[0] * growth.fillna(1.0).cumprod()

    last = index[-1:]
    years = np.array([[(pd.Timestamp(spec.maturity) - last[0]).days / DAYS_PER_YEAR]])
    spread = float("nan")
    if curve.has_aaa:
        z_aaa = svensson_spot(aaa_params(curve).loc[last].to_numpy()[:, None, :], years)
        spread = 100.0 * float((issuer_zero_rates(spec, curve, last, years) - z_aaa)[0, 0])
    return BondValuation(
        spec=spec,
        dirty=dirty,
        clean=clean,
        total_return=tr,
        coupons_paid=coupons[coupons > 0],
        spread_bps=spread,
    )


def _remaining(spec: BondSpec, on: pd.Timestamp) -> tuple[np.ndarray, np.ndarray]:
    flows = spec.cash_flows()
    flows = flows[flows.index > on]
    return (flows.index - on).days.to_numpy() / DAYS_PER_YEAR, flows.to_numpy()


def _solve_yield(t: np.ndarray, cf: np.ndarray, price: float) -> float:
    from scipy.optimize import brentq

    def f(y: float) -> float:
        return float((cf / (1.0 + y) ** t).sum() - price)

    return float(brentq(f, -0.5, 2.0))


def yield_to_maturity(spec: BondSpec, price: float, on: pd.Timestamp) -> float:
    """Gross annual-compounding yield that equates the remaining cash flows to ``price``.

    ``price`` is the dirty (tel quel) price, the amount actually paid.
    """
    t, cf = _remaining(spec, on)
    return _solve_yield(t, cf, price)


def net_yield_to_maturity(spec: BondSpec, dirty: float, clean: float, on: pd.Timestamp) -> float:
    """Yield after Italian taxes for a buyer on ``on`` (simplified *regime amministrato*).

    Coupons are taxed at ``spec.tax_rate``; the next coupon only on the part accrued after
    the purchase (the accrued interest paid to the seller is the seller's income). At
    maturity the gain ``100 - clean price``, if positive, is taxed at the same rate; a loss
    is not used (it would need other gains to offset).
    """
    t, cf = _remaining(spec, on)
    coupons = cf.copy()
    coupons[-1] -= NOMINAL
    accrued = float(spec.accrued_interest(pd.DatetimeIndex([on]))[0])
    coupons[0] = max(coupons[0] - accrued, 0.0)
    net = cf - spec.tax_rate * coupons
    net[-1] -= spec.tax_rate * max(NOMINAL - clean, 0.0)
    return _solve_yield(t, net, dirty)


def modified_duration(spec: BondSpec, price: float, on: pd.Timestamp) -> float:
    """Modified duration (years) at the yield implied by the dirty ``price``."""
    y = yield_to_maturity(spec, price, on)
    t, cf = _remaining(spec, on)
    pv = cf / (1.0 + y) ** t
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
        notes=[f"{spec.ticker}: prezzo teorico stimato dalle curve BCE, non una quotazione"],
    )


def describe(valuation: BondValuation) -> Mapping[str, float | str]:
    """Headline figures at the last curve date.

    Keys: ``date``, ``price`` (dirty, the amount paid), ``clean``, ``accrued``, ``ytm``
    (gross), ``ytm_net`` (after taxes), ``duration``, ``years_to_maturity``, ``spread_bps``
    (over the AAA curve at the bond's maturity; ``nan`` without the AAA curve).
    """
    spec = valuation.spec
    on = pd.Timestamp(valuation.dirty.index[-1])
    price = valuation.last_price
    clean = float(valuation.clean.iloc[-1])
    years = (pd.Timestamp(spec.maturity) - on).days / DAYS_PER_YEAR
    return {
        "date": on.strftime("%d/%m/%Y"),
        "price": price,
        "clean": clean,
        "accrued": price - clean,
        "ytm": yield_to_maturity(spec, price, on),
        "ytm_net": net_yield_to_maturity(spec, price, clean, on),
        "duration": modified_duration(spec, price, on),
        "years_to_maturity": years,
        "spread_bps": valuation.spread_bps,
    }


__all__ = [
    "FREQUENCIES",
    "ISSUERS",
    "BondSpec",
    "BondValuation",
    "CurveData",
    "aaa_spread_inputs",
    "country_spread",
    "describe",
    "download_curve",
    "issuer_zero_rates",
    "load_curve",
    "modified_duration",
    "net_yield_to_maturity",
    "save_curve",
    "svensson_spot",
    "to_price_history",
    "value_bond",
    "yield_to_maturity",
]
