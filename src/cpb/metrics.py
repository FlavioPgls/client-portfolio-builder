"""Performance and risk metrics.

Conventions (documented on the "Metodologia e Limiti" page):

* returns are simple (arithmetic) period returns, e.g. monthly ``r_t = P_t / P_{t-1} - 1``;
* volatility, Sharpe, Sortino and VaR/CVaR use **monthly** returns, annualised with 12;
* CAGR uses calendar time: ``(V_end / V_start) ** (365.25 / days) - 1``;
* drawdowns use the daily value series;
* VaR and CVaR are reported as positive numbers (a loss of 3% -> 0.03).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from cpb import config

PPY_MONTHLY = config.MONTHS_PER_YEAR


# ---------------------------------------------------------------------------
# Returns and growth
# ---------------------------------------------------------------------------
def periodic_rate(annual_rate: float, periods_per_year: int = PPY_MONTHLY) -> float:
    """Convert an annual compound rate to the equivalent per-period rate."""
    return float((1.0 + annual_rate) ** (1.0 / periods_per_year) - 1.0)


def total_return(values: pd.Series) -> float:
    """Total return of a value (or index) series: ``V_end / V_start - 1``."""
    v = values.dropna()
    if len(v) < 2:
        return float("nan")
    return float(v.iloc[-1] / v.iloc[0] - 1.0)


def cagr(values: pd.Series) -> float:
    """Compound annual growth rate of a value series using calendar days."""
    v = values.dropna()
    if len(v) < 2:
        return float("nan")
    days = (pd.Timestamp(v.index[-1]) - pd.Timestamp(v.index[0])).days
    if days <= 0:
        return float("nan")
    growth = v.iloc[-1] / v.iloc[0]
    if growth <= 0:
        return -1.0
    return float(growth ** (config.DAYS_PER_YEAR / days) - 1.0)


def cagr_from_returns(returns: pd.Series, periods_per_year: int = PPY_MONTHLY) -> float:
    """CAGR from a series of periodic returns."""
    r = returns.dropna()
    if r.empty:
        return float("nan")
    growth = float(np.prod(1.0 + r.to_numpy()))
    if growth <= 0:
        return -1.0
    return growth ** (periods_per_year / len(r)) - 1.0


def annualized_volatility(returns: pd.Series, periods_per_year: int = PPY_MONTHLY) -> float:
    """Sample standard deviation (ddof=1) of periodic returns times sqrt(periods per year)."""
    r = returns.dropna()
    if len(r) < 2:
        return float("nan")
    return float(r.std(ddof=1) * np.sqrt(periods_per_year))


def sharpe_ratio(
    returns: pd.Series, rf_annual: float = 0.0, periods_per_year: int = PPY_MONTHLY
) -> float:
    """Annualised Sharpe ratio: ``mean(r - rf) / std(r - rf) * sqrt(periods_per_year)``."""
    r = returns.dropna()
    if len(r) < 2:
        return float("nan")
    excess = r - periodic_rate(rf_annual, periods_per_year)
    sd = excess.std(ddof=1)
    if sd == 0 or not np.isfinite(sd):
        return float("nan")
    return float(excess.mean() / sd * np.sqrt(periods_per_year))


def downside_deviation(
    returns: pd.Series, mar_annual: float = 0.0, periods_per_year: int = PPY_MONTHLY
) -> float:
    """Annualised downside deviation below a minimum acceptable return (MAR)."""
    r = returns.dropna()
    if r.empty:
        return float("nan")
    shortfall = np.minimum(r - periodic_rate(mar_annual, periods_per_year), 0.0)
    return float(np.sqrt(np.mean(shortfall**2)) * np.sqrt(periods_per_year))


def sortino_ratio(
    returns: pd.Series, rf_annual: float = 0.0, periods_per_year: int = PPY_MONTHLY
) -> float:
    """Annualised Sortino ratio: annualised mean excess return over downside deviation."""
    r = returns.dropna()
    if len(r) < 2:
        return float("nan")
    excess_mean = (r - periodic_rate(rf_annual, periods_per_year)).mean() * periods_per_year
    dd = downside_deviation(r, rf_annual, periods_per_year)
    if dd == 0 or not np.isfinite(dd):
        return float("nan")
    return float(excess_mean / dd)


# ---------------------------------------------------------------------------
# Drawdowns
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class DrawdownInfo:
    """Maximum drawdown with its key dates.

    Attributes:
        max_drawdown: Worst peak-to-trough decline (negative number, e.g. -0.25).
        peak_date: Date of the peak preceding the trough.
        trough_date: Date of the minimum.
        recovery_date: First date the previous peak is regained (None if not recovered).
    """

    max_drawdown: float
    peak_date: pd.Timestamp | None
    trough_date: pd.Timestamp | None
    recovery_date: pd.Timestamp | None

    @property
    def recovered(self) -> bool:
        """True if the series regained its previous peak."""
        return self.recovery_date is not None

    @property
    def decline_days(self) -> int | None:
        """Calendar days from peak to trough."""
        if self.peak_date is None or self.trough_date is None:
            return None
        return (self.trough_date - self.peak_date).days

    @property
    def recovery_days(self) -> int | None:
        """Calendar days from trough to recovery (None if not recovered)."""
        if self.recovery_date is None or self.trough_date is None:
            return None
        return (self.recovery_date - self.trough_date).days


def drawdown_series(values: pd.Series) -> pd.Series:
    """Drawdown from the running maximum: ``V_t / max_{s<=t} V_s - 1`` (<= 0)."""
    v = values.dropna()
    return v / v.cummax() - 1.0


def max_drawdown(values: pd.Series) -> DrawdownInfo:
    """Maximum drawdown and its peak, trough and recovery dates."""
    dd = drawdown_series(values)
    if dd.empty or dd.min() >= 0:
        return DrawdownInfo(0.0, None, None, None)
    trough = pd.Timestamp(dd.idxmin())
    v = values.dropna()
    peak_value = v.loc[:trough].max()
    peak = pd.Timestamp(v.loc[:trough].idxmax())
    after = v.loc[trough:]
    recovered = after[after >= peak_value]
    recovery = pd.Timestamp(recovered.index[0]) if not recovered.empty else None
    return DrawdownInfo(float(dd.min()), peak, trough, recovery)


def calmar_ratio(cagr_value: float, max_dd: float) -> float:
    """Calmar ratio: CAGR divided by the absolute maximum drawdown."""
    if max_dd == 0 or not np.isfinite(max_dd) or not np.isfinite(cagr_value):
        return float("nan")
    return float(cagr_value / abs(max_dd))


# ---------------------------------------------------------------------------
# Tail risk
# ---------------------------------------------------------------------------
def historical_var(returns: pd.Series, level: float = 0.95) -> float:
    """Historical Value at Risk at ``level``: ``-quantile(r, 1 - level)`` (linear interp.)."""
    r = returns.dropna().to_numpy()
    if r.size == 0:
        return float("nan")
    return float(-np.quantile(r, 1.0 - level))


def historical_cvar(returns: pd.Series, level: float = 0.95) -> float:
    """Historical CVaR (expected shortfall): mean loss of returns at or below the VaR quantile."""
    r = returns.dropna().to_numpy()
    if r.size == 0:
        return float("nan")
    threshold = np.quantile(r, 1.0 - level)
    tail = r[r <= threshold]
    return float(-tail.mean())


# ---------------------------------------------------------------------------
# Calendar and rolling statistics
# ---------------------------------------------------------------------------
def calendar_year_returns(monthly_returns: pd.Series) -> pd.Series:
    """Compounded return for each calendar year (index = year)."""
    r = monthly_returns.dropna()
    idx = pd.DatetimeIndex(r.index)
    return r.groupby(idx.year).apply(lambda x: float(np.prod(1.0 + x.to_numpy()) - 1.0))


def months_per_year(monthly_returns: pd.Series) -> pd.Series:
    """Number of monthly observations in each calendar year (to flag partial years)."""
    idx = pd.DatetimeIndex(monthly_returns.dropna().index)
    return pd.Series(idx.year).value_counts().sort_index()


def positive_share(returns: pd.Series) -> float:
    """Share of periods with a strictly positive return."""
    r = returns.dropna()
    if r.empty:
        return float("nan")
    return float((r > 0).mean())


def rolling_returns(
    monthly_returns: pd.Series, window_months: int, annualize: bool = True
) -> pd.Series:
    """Rolling compounded return over ``window_months`` (annualised if requested)."""
    r = monthly_returns.dropna()
    growth = (1.0 + r).rolling(window_months).apply(np.prod, raw=True)
    if annualize and window_months != PPY_MONTHLY:
        return (growth ** (PPY_MONTHLY / window_months) - 1.0).dropna()
    return (growth - 1.0).dropna()


def correlation_matrix(returns: pd.DataFrame) -> pd.DataFrame:
    """Pearson correlation matrix of returns."""
    return returns.dropna().corr()


# ---------------------------------------------------------------------------
# Money-weighted return
# ---------------------------------------------------------------------------
def money_weighted_return(flows: pd.Series, final_value: float, final_date: pd.Timestamp) -> float:
    """Annualised money-weighted return (XIRR) of an investment plan.

    Args:
        flows: Amounts invested (positive) indexed by date.
        final_value: Portfolio value at ``final_date``.
        final_date: Valuation date.

    Returns:
        The annual rate ``x`` solving ``sum(F_i (1+x)^{(T - t_i)/365.25}) = final_value``;
        NaN if no solution exists in (-99%, +1000%).
    """
    f = flows[flows != 0].dropna()
    if f.empty or final_value <= 0:
        return float("nan")
    years = np.array([(final_date - pd.Timestamp(d)).days for d in f.index]) / config.DAYS_PER_YEAR
    amounts = f.to_numpy(dtype=float)

    def npv(rate: float) -> float:
        return float(np.sum(amounts * (1.0 + rate) ** years) - final_value)

    try:
        return float(brentq(npv, -0.99, 10.0, xtol=1e-10))
    except ValueError:
        return float("nan")


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class PerformanceSummary:
    """All headline metrics for one strategy (computed on time-weighted returns)."""

    total_return: float
    cagr: float
    volatility: float
    sharpe: float
    sortino: float
    drawdown: DrawdownInfo
    calmar: float
    var_95: float
    cvar_95: float
    best_month: float
    worst_month: float
    best_month_date: pd.Timestamp | None
    worst_month_date: pd.Timestamp | None
    best_year: float
    worst_year: float
    best_year_label: int | None
    worst_year_label: int | None
    positive_months: float
    n_months: int


def summarize(index_daily: pd.Series, monthly: pd.Series, rf_annual: float) -> PerformanceSummary:
    """Compute the headline metrics.

    Args:
        index_daily: Daily time-weighted value index (flows excluded).
        monthly: Monthly time-weighted returns.
        rf_annual: Annual risk-free rate used for Sharpe and Sortino.
    """
    dd = max_drawdown(index_daily)
    growth = cagr(index_daily)
    yearly = calendar_year_returns(monthly)
    counts = months_per_year(monthly)
    full_years = yearly[counts.reindex(yearly.index).fillna(0).to_numpy() == 12]
    yearly_for_extremes = full_years if not full_years.empty else yearly
    m = monthly.dropna()
    return PerformanceSummary(
        total_return=total_return(index_daily),
        cagr=growth,
        volatility=annualized_volatility(m),
        sharpe=sharpe_ratio(m, rf_annual),
        sortino=sortino_ratio(m, rf_annual),
        drawdown=dd,
        calmar=calmar_ratio(growth, dd.max_drawdown),
        var_95=historical_var(m, 0.95),
        cvar_95=historical_cvar(m, 0.95),
        best_month=float(m.max()) if not m.empty else float("nan"),
        worst_month=float(m.min()) if not m.empty else float("nan"),
        best_month_date=pd.Timestamp(m.idxmax()) if not m.empty else None,
        worst_month_date=pd.Timestamp(m.idxmin()) if not m.empty else None,
        best_year=float(yearly_for_extremes.max()) if not yearly.empty else float("nan"),
        worst_year=float(yearly_for_extremes.min()) if not yearly.empty else float("nan"),
        best_year_label=int(yearly_for_extremes.idxmax()) if not yearly.empty else None,
        worst_year_label=int(yearly_for_extremes.idxmin()) if not yearly.empty else None,
        positive_months=positive_share(m),
        n_months=len(m),
    )
