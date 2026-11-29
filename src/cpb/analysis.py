"""High-level analyses shared by the Streamlit pages and the PDF report.

Pure functions (no Streamlit): they take ``MarketData``, weights and plain parameter
dictionaries, and return result objects and display-ready tables.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from cpb import config, metrics
from cpb import montecarlo as mc
from cpb.backtest import BacktestConfig, BacktestResult, benchmark_weights, run_backtest
from cpb.data import MarketData
from cpb.formatting import fmt_date, fmt_eur, fmt_num, fmt_pct

BACKTEST_DEFAULTS: dict[str, Any] = {
    "initial_capital": config.DEFAULT_INITIAL_CAPITAL,
    "rebalancing": config.DEFAULT_REBALANCING,
    "tc_bps": config.DEFAULT_TC_BPS,
    "monthly_contribution": 0.0,
    "apply_ter": False,
    "extra_fee": 0.0,
    "benchmark": "60/40 Az. Globale / Gov. Euro",
    "rf": None,  # None -> money-market CAGR over the window
}

GOAL_DEFAULTS: dict[str, Any] = {
    "initial_capital": 50_000.0,
    "monthly_contribution": 300.0,
    "horizon_years": 15,
    "goal": 150_000.0,
    "inflation": config.MC_DEFAULT_INFLATION,
    "method": "bootstrap",
    "haircut": config.MC_DEFAULT_HAIRCUT,
    "vol_multiplier": 1.0,
    "block_months": config.MC_DEFAULT_BLOCK_MONTHS,
    "scenario": "Base",
    "target_probability": 0.70,
    "n_paths": config.MC_DEFAULT_PATHS,
}


# ---------------------------------------------------------------------------
# Backtest
# ---------------------------------------------------------------------------
def default_risk_free(md: MarketData) -> float:
    """Annual compound return of the money-market ETF over the analysis window."""
    return float(metrics.cagr_from_returns(md.monthly_returns[config.CASH]))


@dataclass
class BacktestBundle:
    """Portfolio and benchmark backtests with their summaries."""

    portfolio: BacktestResult
    benchmark: BacktestResult
    benchmark_name: str
    summary: metrics.PerformanceSummary
    benchmark_summary: metrics.PerformanceSummary
    rf: float
    irr: float
    benchmark_irr: float


def _backtest_config(weights: pd.Series, p: Mapping[str, Any]) -> BacktestConfig:
    return BacktestConfig(
        weights=weights,
        initial_capital=float(p["initial_capital"]),
        rebalancing=str(p["rebalancing"]),
        transaction_cost_bps=float(p["tc_bps"]),
        apply_ter=bool(p["apply_ter"]),
        extra_annual_fee=float(p["extra_fee"]),
        monthly_contribution=float(p["monthly_contribution"]),
    )


def run_backtests(
    md: MarketData, weights: pd.Series, params: Mapping[str, Any] | None = None
) -> BacktestBundle:
    """Backtest the portfolio and the selected benchmark with identical parameters."""
    p = {**BACKTEST_DEFAULTS, **(params or {})}
    rf = default_risk_free(md) if p["rf"] is None else float(p["rf"])
    port = run_backtest(md.prices, _backtest_config(weights, p))
    bench_w = benchmark_weights(str(p["benchmark"]))
    bench = run_backtest(md.prices, _backtest_config(bench_w, p))
    end = pd.Timestamp(md.prices.index[-1])
    return BacktestBundle(
        portfolio=port,
        benchmark=bench,
        benchmark_name=str(p["benchmark"]),
        summary=metrics.summarize(port.twr_index, port.monthly_returns, rf),
        benchmark_summary=metrics.summarize(bench.twr_index, bench.monthly_returns, rf),
        rf=rf,
        irr=metrics.money_weighted_return(port.flows, port.final_value, end),
        benchmark_irr=metrics.money_weighted_return(bench.flows, bench.final_value, end),
    )


def _metric_rows(
    s: metrics.PerformanceSummary, r: BacktestResult, irr: float
) -> list[tuple[str, Any, str]]:
    """(label, raw value, formatted value) for every headline metric."""
    dd = s.drawdown
    recovery = fmt_date(dd.recovery_date) if dd.recovered else "non recuperato"
    return [
        ("Valore finale", r.final_value, fmt_eur(r.final_value, 0)),
        ("Capitale versato", r.total_invested, fmt_eur(r.total_invested, 0)),
        ("Rendimento totale (TWR)", s.total_return, fmt_pct(s.total_return)),
        ("Rendimento annuo composto (CAGR)", s.cagr, fmt_pct(s.cagr, 2)),
        ("Rendimento money-weighted (IRR)", irr, fmt_pct(irr, 2)),
        ("Volatilità annua", s.volatility, fmt_pct(s.volatility)),
        ("Indice di Sharpe", s.sharpe, fmt_num(s.sharpe, 2)),
        ("Indice di Sortino", s.sortino, fmt_num(s.sortino, 2)),
        ("Massimo drawdown", dd.max_drawdown, fmt_pct(dd.max_drawdown)),
        ("Inizio drawdown (picco)", fmt_date(dd.peak_date), fmt_date(dd.peak_date)),
        ("Minimo del drawdown", fmt_date(dd.trough_date), fmt_date(dd.trough_date)),
        ("Recupero del picco", recovery, recovery),
        ("Indice di Calmar", s.calmar, fmt_num(s.calmar, 2)),
        ("VaR storico 95% (mensile)", s.var_95, fmt_pct(s.var_95)),
        ("CVaR storico 95% (mensile)", s.cvar_95, fmt_pct(s.cvar_95)),
        (
            "Miglior mese",
            s.best_month,
            f"{fmt_pct(s.best_month)} ({_month_label(s.best_month_date)})",
        ),
        (
            "Peggior mese",
            s.worst_month,
            f"{fmt_pct(s.worst_month)} ({_month_label(s.worst_month_date)})",
        ),
        ("Miglior anno solare", s.best_year, f"{fmt_pct(s.best_year)} ({s.best_year_label})"),
        ("Peggior anno solare", s.worst_year, f"{fmt_pct(s.worst_year)} ({s.worst_year_label})"),
        ("Mesi positivi", s.positive_months, fmt_pct(s.positive_months, 0)),
        ("Costi di transazione totali", r.total_costs, fmt_eur(r.total_costs, 0)),
        ("Commissioni totali (TER / consulenza)", r.total_fees, fmt_eur(r.total_fees, 0)),
        ("Turnover annuo medio", r.annual_turnover, fmt_pct(r.annual_turnover)),
    ]


def _month_label(ts: pd.Timestamp | None) -> str:
    return "—" if ts is None else ts.strftime("%m/%Y")


def metrics_table(bundle: BacktestBundle, formatted: bool = True) -> pd.DataFrame:
    """Side-by-side metrics of portfolio and benchmark (formatted strings or raw values)."""
    pos = 2 if formatted else 1
    rows_p = _metric_rows(bundle.summary, bundle.portfolio, bundle.irr)
    rows_b = _metric_rows(bundle.benchmark_summary, bundle.benchmark, bundle.benchmark_irr)
    return pd.DataFrame(
        {
            "Metrica": [r[0] for r in rows_p],
            "Portafoglio": [r[pos] for r in rows_p],
            f"Benchmark ({bundle.benchmark_name})": [r[pos] for r in rows_b],
        }
    )


def metrics_csv(bundle: BacktestBundle) -> bytes:
    """CSV (Italian Excel conventions: ';' separator, ',' decimals) of the raw metrics."""
    table = metrics_table(bundle, formatted=False)
    return table.to_csv(index=False, sep=";", decimal=",").encode("utf-8-sig")


def yearly_returns_table(bundle: BacktestBundle) -> tuple[pd.DataFrame, set[int]]:
    """Calendar-year returns of portfolio and benchmark, plus the set of partial years."""
    yearly = pd.DataFrame(
        {
            "Portafoglio": metrics.calendar_year_returns(bundle.portfolio.monthly_returns),
            bundle.benchmark_name: metrics.calendar_year_returns(bundle.benchmark.monthly_returns),
        }
    )
    counts = metrics.months_per_year(bundle.portfolio.monthly_returns)
    partial = {int(y) for y, n in counts.items() if n < 12}
    return yearly, partial


# ---------------------------------------------------------------------------
# Monte Carlo
# ---------------------------------------------------------------------------
@dataclass
class GoalAnalysis:
    """Monte Carlo result plus sensitivity grid and required contribution."""

    result: mc.MonteCarloResult
    grid: pd.DataFrame
    required_contribution: float | None
    target_probability: float
    history_months: int


def goal_config(params: Mapping[str, Any]) -> mc.MonteCarloConfig:
    """Build a ``MonteCarloConfig`` from a parameter dictionary (defaults filled in)."""
    p = {**GOAL_DEFAULTS, **params}
    return mc.MonteCarloConfig(
        initial_capital=float(p["initial_capital"]),
        monthly_contribution=float(p["monthly_contribution"]),
        horizon_years=int(p["horizon_years"]),
        goal=float(p["goal"]),
        inflation=float(p["inflation"]),
        method=str(p["method"]),
        n_paths=int(p["n_paths"]),
        block_months=int(p["block_months"]),
        haircut=float(p["haircut"]),
        vol_multiplier=float(p["vol_multiplier"]),
    )


def run_goal_analysis(
    md: MarketData, weights: pd.Series, params: Mapping[str, Any] | None = None
) -> GoalAnalysis:
    """Run the simulation, the sensitivity grid and the required-contribution search."""
    p = {**GOAL_DEFAULTS, **(params or {})}
    cfg = goal_config(p)
    history = mc.portfolio_monthly_returns(md.monthly_returns, weights)
    contributions, horizons = mc.default_grid(cfg)
    extra = max(0, max(horizons) - cfg.horizon_years) * config.MONTHS_PER_YEAR
    result = mc.run_simulation(history, cfg, extra_months=extra)
    grid = mc.sensitivity_grid(
        result.returns, cfg.initial_capital, contributions, horizons, cfg.goal
    )
    target = float(p["target_probability"])
    required = mc.required_contribution(
        result.returns, cfg.initial_capital, cfg.months, cfg.goal, target
    )
    return GoalAnalysis(
        result=result,
        grid=grid,
        required_contribution=required,
        target_probability=target,
        history_months=len(history),
    )


def plain_language_summary(goal: GoalAnalysis) -> list[str]:
    """Sentences that explain the simulation to a client."""
    r = goal.result
    cfg = r.config
    p30 = float(np.percentile(r.final_nominal, 30))
    cases = round(r.prob_nominal * 10)
    lines = [
        f"In 7 casi su 10 il patrimonio finale dopo {cfg.horizon_years} anni supera "
        f"{fmt_eur(p30, 0)} (valore nominale).",
        f"Nello scenario mediano il patrimonio arriva a {fmt_eur(r.median_final, 0)}, a fronte "
        f"di {fmt_eur(cfg.total_contributed, 0)} versati complessivamente.",
        f"L'obiettivo di {fmt_eur(cfg.goal, 0)} viene raggiunto in circa {cases} casi su 10 "
        f"({fmt_pct(r.prob_nominal, 0)}) in termini nominali e nel {fmt_pct(r.prob_real, 0)} "
        f"dei casi se lo si misura in potere d'acquisto di oggi (inflazione "
        f"{fmt_pct(cfg.inflation)} annua).",
        "Nel 5% dei casi peggiori il patrimonio finale è in media "
        f"{fmt_eur(r.expected_shortfall, 0)}.",
    ]
    if goal.required_contribution is None:
        lines.append(
            f"Con questo portafoglio e questo orizzonte l'obiettivo non è raggiungibile con una "
            f"probabilità del {fmt_pct(goal.target_probability, 0)} entro versamenti realistici."
        )
    elif goal.required_contribution == 0:
        lines.append(
            f"Il capitale iniziale è sufficiente per raggiungere l'obiettivo con probabilità "
            f"del {fmt_pct(goal.target_probability, 0)} anche senza versamenti."
        )
    else:
        lines.append(
            f"Per raggiungere l'obiettivo con probabilità del "
            f"{fmt_pct(goal.target_probability, 0)} servirebbe un versamento mensile di circa "
            f"{fmt_eur(goal.required_contribution, 0)}."
        )
    return lines
