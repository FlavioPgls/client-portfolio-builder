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
* **Tolerance bands** (``rebalancing="bands"``): at every month end the weights are
  checked and the portfolio is rebalanced only if one of them deviates from its target by
  more than ``band_threshold`` (absolute, e.g. 5 percentage points).
* **Italian taxes** (optional, see ``taxes.py``): gains realised by rebalancing sales are
  taxed immediately (regime amministrato) with average-cost basis; the tax is paid from the
  portfolio. The tax that would be due on liquidation is reported separately. The
  **imposta di bollo** is charged pro-rata at each year end and on the last day.
* **Taxes on income** (optional ``income_tax_drag``): for custom portfolios, dividends and
  distributions are taxed when paid. The drag is the tax paid on each date as a fraction of
  the position value of the previous day; it reduces the holdings like a fee.
* Performance is measured with **time-weighted returns** (contributions excluded):
  ``r_t = (V_t - F_t) / V_{t-1} - 1``. Costs, fees, taxes and stamp duty paid from the
  portfolio reduce it.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from cpb import config
from cpb.taxes import TaxLedger, TaxRule

REBALANCE_EVERY_MONTHS: dict[str, int | None] = {
    "none": None,
    "annual": 12,
    "semiannual": 6,
    "quarterly": 3,
    "bands": None,  # checked monthly, see band_threshold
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
        band_threshold: Absolute weight deviation that triggers a rebalance in "bands" mode.
        apply_taxes: Apply simplified Italian capital-gains taxation to realised gains.
        stamp_duty_rate: Annual stamp duty on portfolio value (0.002 = 0.20%), 0 = none.
        ters: TER of each instrument (decimal); missing keys fall back to the model ETFs.
        tax_rules: Tax rule of each instrument; missing keys fall back to asset classes.
        income_tax_drag: Tax on dividends/distributions paid on each date, as a fraction of
            the previous day's position value (index = dates, columns = instruments).
    """

    weights: pd.Series
    initial_capital: float = config.DEFAULT_INITIAL_CAPITAL
    rebalancing: str = config.DEFAULT_REBALANCING
    transaction_cost_bps: float = config.DEFAULT_TC_BPS
    apply_ter: bool = False
    extra_annual_fee: float = 0.0
    monthly_contribution: float = 0.0
    band_threshold: float = 0.05
    apply_taxes: bool = False
    stamp_duty_rate: float = 0.0
    ters: Mapping[str, float] | None = None
    tax_rules: Mapping[str, TaxRule] | None = None
    income_tax_drag: pd.DataFrame | None = None

    def __post_init__(self) -> None:
        if self.rebalancing not in REBALANCE_EVERY_MONTHS:
            raise ValueError(f"Frequenza di ribilanciamento non valida: {self.rebalancing}")
        if self.initial_capital <= 0:
            raise ValueError("Il capitale iniziale deve essere positivo")
        if self.monthly_contribution < 0:
            raise ValueError("Il versamento mensile non può essere negativo")
        if self.transaction_cost_bps < 0 or self.extra_annual_fee < 0:
            raise ValueError("Costi e commissioni non possono essere negativi")
        if self.stamp_duty_rate < 0:
            raise ValueError("L'imposta di bollo non può essere negativa")
        if not 0 < self.band_threshold < 1:
            raise ValueError("La banda di tolleranza deve essere tra 0% e 100%")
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
    taxes: pd.Series | None = None
    stamp_duty: pd.Series | None = None
    cost_basis: pd.Series | None = None
    liquidation_tax: float = 0.0
    loss_carryforward: float = 0.0
    income_taxes: pd.Series | None = None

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
    def total_taxes(self) -> float:
        """Capital-gains taxes paid during the backtest (excluding liquidation)."""
        return 0.0 if self.taxes is None else float(self.taxes.sum())

    @property
    def total_income_taxes(self) -> float:
        """Taxes paid on dividends and distributions (euro)."""
        return 0.0 if self.income_taxes is None else float(self.income_taxes.sum())

    @property
    def total_stamp_duty(self) -> float:
        """Stamp duty paid (euro)."""
        return 0.0 if self.stamp_duty is None else float(self.stamp_duty.sum())

    @property
    def net_liquidation_value(self) -> float:
        """Final value minus the tax that a full liquidation would trigger."""
        return self.final_value - self.liquidation_tax

    @property
    def n_rebalances(self) -> int:
        """Number of rebalancing operations performed."""
        return len(self.rebalance_dates)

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
    rebalancing days are every 12/6/3-th of them (anniversary based). In "bands" mode every
    month end is a *candidate* rebalancing day, checked against the tolerance band.
    """
    idx = pd.DatetimeIndex(dates)
    periods = idx.to_period("M")
    month_end = ~pd.Series(periods).duplicated(keep="last").to_numpy()
    month_end[0] = False
    contrib = month_end.copy()
    rebalance = np.zeros(len(idx), dtype=bool)
    every = REBALANCE_EVERY_MONTHS[rebalancing]
    if rebalancing == "bands":
        rebalance = month_end.copy()  # candidate dates: checked against the bands
    elif every is not None:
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
        annual += np.array([_ter(c, cfg.ters) for c in columns])
    days = np.diff(dates.to_numpy()).astype("timedelta64[D]").astype(float)
    days = np.r_[0.0, days]
    return np.outer(days / config.DAYS_PER_YEAR, annual)


def _ter(key: str, ters: Mapping[str, float] | None) -> float:
    """TER of an instrument: explicit value, else the model ETF of the asset class, else 0."""
    if ters is not None and key in ters:
        return float(ters[key])
    inst = config.INSTRUMENTS.get(key)
    return inst.ter if inst is not None else 0.0


def _rebalance_trades(
    h: np.ndarray,
    basis: np.ndarray,
    flow: float,
    w: np.ndarray,
    tc: float,
    columns: list[str],
    ledger: TaxLedger | None,
    year: int,
) -> tuple[np.ndarray, float, float, np.ndarray, np.ndarray]:
    """Trades restoring target weights after paying costs and taxes (fixed point).

    Returns ``(new_holdings, cost, tax, sells, buys)``. The tax depends on the sales, which
    depend on the amount left after the tax: a few fixed-point iterations converge because
    cost and tax are small fractions of the portfolio.
    """
    total = h.sum() + flow
    cost = tax = 0.0
    sells = buys = np.zeros_like(h)
    gains: dict[str, float] = {}
    for _ in range(6):
        target = w * (total - cost - tax)
        trades = target - h
        sells = np.maximum(-trades, 0.0)
        buys = np.maximum(trades, 0.0)
        new_cost = tc * float(np.abs(trades).sum())
        with np.errstate(divide="ignore", invalid="ignore"):
            gain_frac = np.where(h > 0, 1.0 - basis / h, 0.0)
        gains = {c: float(sells[i] * gain_frac[i]) for i, c in enumerate(columns)}
        new_tax = ledger.tax_due(gains, year, commit=False) if ledger is not None else 0.0
        converged = abs(new_cost - cost) < 1e-9 and abs(new_tax - tax) < 1e-9
        cost, tax = new_cost, new_tax
        if converged:
            break
    if ledger is not None:
        tax = ledger.tax_due(gains, year, commit=True)
    return w * (total - cost - tax), cost, tax, sells, buys


def run_backtest(prices: pd.DataFrame, cfg: BacktestConfig) -> BacktestResult:
    """Run the backtest of a constant-mix portfolio on daily (or monthly) prices.

    Args:
        prices: Prices (columns = asset classes) without missing values.
        cfg: Backtest parameters.

    Returns:
        A ``BacktestResult`` with values, holdings, costs, fees, taxes and TWR returns.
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
    drag = np.zeros_like(growth)
    if cfg.income_tax_drag is not None:
        drag = (
            cfg.income_tax_drag.reindex(index=dates, columns=columns)
            .fillna(0.0)
            .to_numpy(dtype=float, copy=True)
        )
        drag[0] = 0.0  # income before the first purchase does not belong to the portfolio
    net_growth = growth * (1.0 - fee_frac) - drag
    contrib_mask, rebal_mask = event_schedule(dates, cfg.rebalancing)
    if cfg.monthly_contribution <= 0:
        contrib_mask = np.zeros_like(contrib_mask)
    stamp_mask = np.zeros(len(dates), dtype=bool)
    if cfg.stamp_duty_rate > 0:
        year_end = ~pd.Series(dates.year).duplicated(keep="last").to_numpy()
        stamp_mask = year_end.copy()
        stamp_mask[0] = False
        stamp_mask[-1] = True  # pro-rata charge on the last day
    tc = cfg.transaction_cost_bps / 10_000.0
    ledger = TaxLedger(rules=dict(cfg.tax_rules or {})) if cfg.apply_taxes else None

    n_days, n_assets = growth.shape
    holdings = np.empty((n_days, n_assets))
    costs = np.zeros(n_days)
    flows = np.zeros(n_days)
    taxes = np.zeros(n_days)
    stamps = np.zeros(n_days)
    traded_rebal = 0.0
    rebalance_dates: list[pd.Timestamp] = []

    initial_cost = tc * cfg.initial_capital
    holdings[0] = w * (cfg.initial_capital - initial_cost)
    basis = holdings[0].copy()  # average cost, net of transaction costs
    costs[0] = initial_cost
    flows[0] = cfg.initial_capital
    last_stamp_date = dates[0]

    boundaries = np.flatnonzero(contrib_mask | rebal_mask | stamp_mask).tolist()
    if not boundaries or boundaries[-1] != n_days - 1:
        boundaries.append(n_days - 1)  # final segment (no event on the last day)
    prev = 0
    for e in boundaries:
        if e > prev:
            path = np.cumprod(net_growth[prev + 1 : e + 1], axis=0)
            holdings[prev + 1 : e + 1] = holdings[prev] * path
        h = holdings[e].copy()
        flow = cfg.monthly_contribution if contrib_mask[e] else 0.0
        do_rebalance = bool(rebal_mask[e])
        if do_rebalance and cfg.rebalancing == "bands":
            current = h / h.sum()
            do_rebalance = bool(np.max(np.abs(current - w)) > cfg.band_threshold + 1e-12)
        if do_rebalance:
            new_h, cost, tax, sells, buys = _rebalance_trades(
                h, basis, flow, w, tc, columns, ledger, dates[e].year
            )
            with np.errstate(divide="ignore", invalid="ignore"):
                sold_frac = np.where(h > 0, sells / h, 0.0)
            basis = basis * (1.0 - sold_frac) + buys
            traded_rebal += float(sells.sum() + buys.sum()) - flow
            h = new_h
            costs[e] += cost
            taxes[e] += tax
            rebalance_dates.append(pd.Timestamp(dates[e]))
        elif flow > 0:
            cost = tc * flow
            h = h + w * (flow - cost)
            basis = basis + w * (flow - cost)
            costs[e] += cost
        if stamp_mask[e] and h.sum() > 0:
            days = (dates[e] - last_stamp_date).days
            stamp = cfg.stamp_duty_rate * h.sum() * days / config.DAYS_PER_YEAR
            scale = 1.0 - stamp / h.sum()
            h = h * scale
            basis = basis * scale
            stamps[e] += stamp
            last_stamp_date = dates[e]
        holdings[e] = h
        flows[e] += flow
        prev = e

    values = holdings.sum(axis=1)
    prev_holdings = np.vstack([holdings[:1], holdings[:-1]])
    fees = (prev_holdings * growth * fee_frac).sum(axis=1)
    fees[0] = 0.0
    income_taxes = (prev_holdings * drag).sum(axis=1)
    pnl = (prev_holdings * (growth - 1.0)).sum(axis=0)

    liquidation_tax = 0.0
    carry = 0.0
    if ledger is not None:
        final_gains = {c: float(holdings[-1, i] - basis[i]) for i, c in enumerate(columns)}
        liquidation_tax = ledger.tax_due(final_gains, dates[-1].year, commit=False)
        ledger.losses.expire(dates[-1].year)
        carry = ledger.losses.total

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
        rebalance_dates=rebalance_dates,
        rebalance_traded=traded_rebal,
        config=cfg,
        taxes=pd.Series(taxes, index=dates, name="imposte"),
        stamp_duty=pd.Series(stamps, index=dates, name="bollo"),
        cost_basis=pd.Series(basis, index=columns).reindex(cfg.weights.index, fill_value=0.0),
        liquidation_tax=liquidation_tax,
        loss_carryforward=carry,
        income_taxes=(
            pd.Series(income_taxes, index=dates, name="imposte_proventi")
            if cfg.income_tax_drag is not None
            else None
        ),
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


def contribution_table(
    result: BacktestResult, labels: Mapping[str, str] | None = None
) -> pd.DataFrame:
    """Euro P&L by instrument, plus costs, fees and taxes, reconciling to the total gain.

    ``labels`` maps instrument keys to display names (default: asset-class labels).
    """
    names = dict(labels or {})
    labels = {
        k: names.get(k, config.ASSET_CLASS_LABELS.get(k, k)) for k in result.pnl_by_asset.index
    }
    rows = [
        {"Voce": labels[k], "Euro": float(v)}
        for k, v in result.pnl_by_asset.items()
        if abs(v) > 1e-9 or float(result.holdings[k].abs().sum()) > 0
    ]
    rows.append({"Voce": "Costi di transazione", "Euro": -result.total_costs})
    if result.total_fees > 0:
        rows.append({"Voce": "Commissioni (TER / consulenza)", "Euro": -result.total_fees})
    if result.total_taxes > 0:
        rows.append({"Voce": "Imposte sulle plusvalenze realizzate", "Euro": -result.total_taxes})
    if result.total_income_taxes > 0:
        rows.append({"Voce": "Imposte su dividendi e cedole", "Euro": -result.total_income_taxes})
    if result.total_stamp_duty > 0:
        rows.append({"Voce": "Imposta di bollo", "Euro": -result.total_stamp_duty})
    table = pd.DataFrame(rows)
    gain = result.final_value - result.total_invested
    table["Quota del risultato"] = table["Euro"] / gain if gain != 0 else np.nan
    return table
