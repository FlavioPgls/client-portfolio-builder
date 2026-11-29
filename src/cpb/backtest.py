"""Vectorised backtest engine with rebalancing, transaction costs, fees and contributions.

Mechanics
---------
* Events (rebalancing and monthly contributions) happen at the close of the **last trading
  day of a month**. Rebalancing is anniversary-based: every 12 / 6 / 3 months from the start.
* Between two events holdings drift with market prices; the path inside each segment is
  computed in one vectorised step (``cumprod`` of the daily growth factors), so the Python
  loop runs once per event (about 12 times per year), not once per day.
* **Transaction costs** (bps) are charged on the traded value: the initial purchase, every
  contribution (invested at target weights) and every rebalancing trade. At a rebalancing
  the cost is computed on the trades needed to restore the target weights and deducted
  from the portfolio before re-weighting (a first-order approximation, error O(cost²)).
* **Fees** accrue pro-rata on calendar days: ``fee × Δdays / 365.25`` per day. Market
  prices of ETFs are already net of their TER, so the TER is *not* deducted by default
  (``apply_ter=False``) to avoid double counting; it can be switched on as a conservative
  stress. ``extra_annual_fee`` models an additional charge on the whole portfolio (e.g. an
  advisory fee).
* Performance is measured with **time-weighted returns** (contributions excluded):
  ``r_t = (V_t - F_t) / V_{t-1} - 1``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from cpb import config

REBALANCE_EVERY_MONTHS: dict[str, int | None] = {
    "none": None,
    "annual": 12,
    "semiannual": 6,
    "quarterly": 3,
}


@dataclass(frozen=True)
class BacktestConfig:
    """Backtest parameters.

    Attributes:
        weights: Target weights (decimals) indexed by asset class; must sum to 1.
        initial_capital: Amount invested on the first day (euro).
        rebalancing: One of ``none``, ``annual``, ``semiannual``, ``quarterly``.
        transaction_cost_bps: Cost per unit of traded value, in basis points.
        apply_ter: Deduct each instrument's TER (already embedded in ETF prices).
        extra_annual_fee: Additional annual fee on the whole portfolio (decimal).
        monthly_contribution: Amount added at each month end (PAC), invested at target.
    """

    weights: pd.Series
    initial_capital: float = config.DEFAULT_INITIAL_CAPITAL
    rebalancing: str = config.DEFAULT_REBALANCING
    transaction_cost_bps: float = config.DEFAULT_TC_BPS
    apply_ter: bool = False
    extra_annual_fee: float = 0.0
    monthly_contribution: float = 0.0

    def __post_init__(self) -> None:
        if self.rebalancing not in REBALANCE_EVERY_MONTHS:
            raise ValueError(f"Frequenza di ribilanciamento non valida: {self.rebalancing}")
        if self.initial_capital <= 0:
            raise ValueError("Il capitale iniziale deve essere positivo")
        if self.monthly_contribution < 0:
            raise ValueError("Il versamento mensile non può essere negativo")
        if self.transaction_cost_bps < 0 or self.extra_annual_fee < 0:
            raise ValueError("Costi e commissioni non possono essere negativi")
        w = self.weights
        if (w < -1e-9).any() or abs(float(w.sum()) - 1.0) > 1e-6:
            raise ValueError("I pesi devono essere non negativi e sommare a 100%")


@dataclass
class BacktestResult:
    """Daily output of a backtest (all series share the price index)."""

    values: pd.Series
    holdings: pd.DataFrame
    twr_returns: pd.Series
    twr_index: pd.Series
    monthly_returns: pd.Series
    flows: pd.Series
    invested: pd.Series
    transaction_costs: pd.Series
    fees: pd.Series
    pnl_by_asset: pd.Series
    rebalance_dates: list[pd.Timestamp] = field(default_factory=list)
    rebalance_traded: float = 0.0
    config: BacktestConfig | None = None

    @property
    def weights(self) -> pd.DataFrame:
        """Daily weights of each asset class (end of day, after events)."""
        return self.holdings.div(self.values, axis=0)

    @property
    def final_value(self) -> float:
        """Portfolio value on the last day."""
        return float(self.values.iloc[-1])

    @property
    def total_invested(self) -> float:
        """Initial capital plus all contributions."""
        return float(self.flows.sum())

    @property
    def total_costs(self) -> float:
        """Total transaction costs paid (euro)."""
        return float(self.transaction_costs.sum())

    @property
    def total_fees(self) -> float:
        """Total fees paid (euro)."""
        return float(self.fees.sum())

    @property
    def annual_turnover(self) -> float:
        """Average yearly rebalancing turnover (traded value / average portfolio value)."""
        years = (self.values.index[-1] - self.values.index[0]).days / config.DAYS_PER_YEAR
        if years <= 0:
            return 0.0
        return float(self.rebalance_traded / self.values.mean() / years)


def event_schedule(dates: pd.DatetimeIndex, rebalancing: str) -> tuple[np.ndarray, np.ndarray]:
    """Boolean masks of contribution days and rebalancing days.

    Contribution days are the last trading day of every month after the first day;
    rebalancing days are every 12/6/3-th of them (anniversary based).
    """
    idx = pd.DatetimeIndex(dates)
    periods = idx.to_period("M")
    month_end = ~pd.Series(periods).duplicated(keep="last").to_numpy()
    month_end[0] = False
    contrib = month_end.copy()
    rebalance = np.zeros(len(idx), dtype=bool)
    every = REBALANCE_EVERY_MONTHS[rebalancing]
    if every is not None:
        positions = np.flatnonzero(month_end)
        k = np.arange(1, len(positions) + 1)
        rebalance[positions[k % every == 0]] = True
    return contrib, rebalance


def _daily_fee_fractions(
    dates: pd.DatetimeIndex, cfg: BacktestConfig, columns: list[str]
) -> np.ndarray:
    """Fee accrued each day as a fraction of value, per asset (shape T x N)."""
    annual = np.full(len(columns), cfg.extra_annual_fee, dtype=float)
    if cfg.apply_ter:
        annual += np.array([config.INSTRUMENTS[c].ter for c in columns])
    days = np.diff(dates.to_numpy()).astype("timedelta64[D]").astype(float)
    days = np.r_[0.0, days]
    return np.outer(days / config.DAYS_PER_YEAR, annual)


def run_backtest(prices: pd.DataFrame, cfg: BacktestConfig) -> BacktestResult:
    """Run the backtest of a constant-mix portfolio on daily prices.

    Args:
        prices: Daily prices (columns = asset classes) without missing values.
        cfg: Backtest parameters.

    Returns:
        A ``BacktestResult`` with daily values, holdings, costs, fees and TWR returns.
    """
    weights = cfg.weights[cfg.weights.abs() > 0]
    columns = [c for c in weights.index]
    missing = [c for c in columns if c not in prices.columns]
    if missing:
        raise ValueError(f"Prezzi mancanti per: {', '.join(missing)}")
    px = prices[columns]
    if px.isna().any().any():
        raise ValueError("I prezzi contengono valori mancanti")
    if len(px) < 2:
        raise ValueError("Servono almeno due date di prezzo")

    dates = pd.DatetimeIndex(px.index)
    w = weights.to_numpy(dtype=float)
    growth = px.to_numpy() / np.vstack([px.to_numpy()[:1], px.to_numpy()[:-1]])
    fee_frac = _daily_fee_fractions(dates, cfg, columns)
    net_growth = growth * (1.0 - fee_frac)
    contrib_mask, rebal_mask = event_schedule(dates, cfg.rebalancing)
    if cfg.monthly_contribution <= 0:
        contrib_mask = np.zeros_like(contrib_mask)
    tc = cfg.transaction_cost_bps / 10_000.0

    n_days, n_assets = growth.shape
    holdings = np.empty((n_days, n_assets))
    costs = np.zeros(n_days)
    flows = np.zeros(n_days)
    traded_rebal = 0.0

    initial_cost = tc * cfg.initial_capital
    holdings[0] = w * (cfg.initial_capital - initial_cost)
    costs[0] = initial_cost
    flows[0] = cfg.initial_capital

    boundaries = np.flatnonzero(contrib_mask | rebal_mask).tolist()
    if not boundaries or boundaries[-1] != n_days - 1:
        boundaries.append(n_days - 1)  # final segment (no event on the last day)
    prev = 0
    for e in boundaries:
        if e > prev:
            path = np.cumprod(net_growth[prev + 1 : e + 1], axis=0)
            holdings[prev + 1 : e + 1] = holdings[prev] * path
        h = holdings[e]
        flow = cfg.monthly_contribution if contrib_mask[e] else 0.0
        if rebal_mask[e]:
            total = h.sum() + flow
            trades = w * total - h
            cost = tc * np.abs(trades).sum()
            traded_rebal += float(np.abs(trades).sum()) - flow
            holdings[e] = w * (total - cost)
            costs[e] += cost
        elif flow > 0:
            cost = tc * flow
            holdings[e] = h + w * (flow - cost)
            costs[e] += cost
        flows[e] += flow
        prev = e

    values = holdings.sum(axis=1)
    prev_holdings = np.vstack([holdings[:1], holdings[:-1]])
    fees = (prev_holdings * growth * fee_frac).sum(axis=1)
    fees[0] = 0.0
    pnl = (prev_holdings * (growth - 1.0)).sum(axis=0)

    twr = np.zeros(n_days)
    twr[1:] = (values[1:] - flows[1:]) / values[:-1] - 1.0
    # fold the initial purchase cost into the first day's return
    twr[1] = (1.0 + twr[1]) * (values[0] / cfg.initial_capital) - 1.0

    values_s = pd.Series(values, index=dates, name="valore")
    twr_s = pd.Series(twr, index=dates, name="rendimento_twr")
    twr_index = 100.0 * (1.0 + twr_s).cumprod()
    monthly = _monthly_from_daily(twr_s)
    holdings_df = pd.DataFrame(holdings, index=dates, columns=columns)
    full_holdings = holdings_df.reindex(columns=cfg.weights.index, fill_value=0.0)
    flows_s = pd.Series(flows, index=dates, name="versamenti")
    return BacktestResult(
        values=values_s,
        holdings=full_holdings,
        twr_returns=twr_s,
        twr_index=twr_index,
        monthly_returns=monthly,
        flows=flows_s,
        invested=flows_s.cumsum(),
        transaction_costs=pd.Series(costs, index=dates, name="costi"),
        fees=pd.Series(fees, index=dates, name="commissioni"),
        pnl_by_asset=pd.Series(pnl, index=columns).reindex(cfg.weights.index, fill_value=0.0),
        rebalance_dates=[pd.Timestamp(d) for d in dates[rebal_mask]],
        rebalance_traded=traded_rebal,
        config=cfg,
    )


def _monthly_from_daily(daily_returns: pd.Series) -> pd.Series:
    """Compound daily returns into calendar-month returns (first day excluded).

    The first observation is the inception date (return 0 by construction) and the month
    it belongs to is dropped when it contains only that date.
    """
    r = daily_returns.iloc[1:]
    idx = pd.DatetimeIndex(r.index)
    grouped = (1.0 + r).groupby(idx.to_period("M")).prod() - 1.0
    last_dates = r.groupby(idx.to_period("M")).apply(lambda s: s.index[-1])
    grouped.index = pd.DatetimeIndex(last_dates.to_numpy())
    grouped.name = "rendimento_mensile"
    return grouped


def benchmark_weights(name: str) -> pd.Series:
    """Weights of a named benchmark from ``config.BENCHMARKS``."""
    if name not in config.BENCHMARKS:
        raise ValueError(f"Benchmark sconosciuto: {name}")
    raw = config.BENCHMARKS[name]
    return pd.Series({k: float(raw.get(k, 0.0)) for k in config.ASSET_CLASSES}, dtype=float)


def contribution_table(result: BacktestResult) -> pd.DataFrame:
    """Euro P&L by asset class, plus costs and fees, reconciling to the total gain."""
    labels = {k: config.ASSET_CLASS_LABELS[k] for k in result.pnl_by_asset.index}
    rows = [
        {"Voce": labels[k], "Euro": float(v)}
        for k, v in result.pnl_by_asset.items()
        if abs(v) > 1e-9 or float(result.holdings[k].abs().sum()) > 0
    ]
    rows.append({"Voce": "Costi di transazione", "Euro": -result.total_costs})
    if result.total_fees > 0:
        rows.append({"Voce": "Commissioni (TER / consulenza)", "Euro": -result.total_fees})
    table = pd.DataFrame(rows)
    gain = result.final_value - result.total_invested
    table["Quota del risultato"] = table["Euro"] / gain if gain != 0 else np.nan
    return table
