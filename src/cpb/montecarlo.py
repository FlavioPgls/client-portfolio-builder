"""Goal-based Monte Carlo simulation with periodic contributions.

Model
-----
Monthly portfolio returns ``r`` are simulated for ``n_paths`` paths; wealth evolves as::

    W_0 = initial capital
    W_t = W_{t-1} (1 + r_t) + C          (C = monthly contribution, paid at month end)

Two return generators are available:

* ``bootstrap`` — circular **block bootstrap** of the historical monthly returns of the
  portfolio (constant weights, monthly rebalancing). Blocks of ``block_months`` consecutive
  months keep part of the serial dependence and the fat tails of the data.
* ``normal`` — i.i.d. normal returns with the historical mean and covariance. For a
  constant-weight portfolio, drawing asset returns from ``N(μ, Σ)`` and taking ``w'X`` is
  exactly equivalent to drawing the portfolio return from ``N(w'μ, w'Σw)``, which is what
  the code does (and is much faster).

Two prudence adjustments are applied to the simulated returns:

* **haircut** ``h`` (annual): ``(1 + r) / (1 + h)^(1/12) - 1`` lowers the expected
  compound return by about ``h`` per year, because the recent past may overstate future
  returns;
* **volatility multiplier** ``k``: deviations from the mean are scaled,
  ``r' = mean + k (r - mean)``.

Terminal wealth is linear in the contribution: ``W_T = W_0 G_T + C A_T`` with
``G_T = Π (1 + r_t)`` and ``A_T = Σ_s Π_{t>s} (1 + r_t)``. This identity makes the
sensitivity grid and the bisection for the required contribution cheap.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from cpb import config

METHODS: dict[str, str] = {
    "bootstrap": "Bootstrap a blocchi (storico)",
    "normal": "Normale multivariata (media e covarianza storiche)",
}


@dataclass(frozen=True)
class MonteCarloConfig:
    """Simulation parameters (amounts in euro, rates as decimals)."""

    initial_capital: float
    monthly_contribution: float
    horizon_years: int
    goal: float
    inflation: float = config.MC_DEFAULT_INFLATION
    method: str = "bootstrap"
    n_paths: int = config.MC_DEFAULT_PATHS
    block_months: int = config.MC_DEFAULT_BLOCK_MONTHS
    haircut: float = config.MC_DEFAULT_HAIRCUT
    vol_multiplier: float = 1.0
    seed: int = config.MC_SEED

    def __post_init__(self) -> None:
        if self.method not in METHODS:
            raise ValueError(f"Metodo non valido: {self.method}")
        if self.horizon_years < 1:
            raise ValueError("L'orizzonte deve essere di almeno 1 anno")
        if self.initial_capital < 0 or self.monthly_contribution < 0:
            raise ValueError("Capitale e versamenti non possono essere negativi")
        if self.initial_capital == 0 and self.monthly_contribution == 0:
            raise ValueError("Serve un capitale iniziale o un versamento mensile")
        if self.goal <= 0:
            raise ValueError("L'obiettivo deve essere positivo")
        if self.n_paths < 100:
            raise ValueError("Servono almeno 100 percorsi")
        if self.block_months < 1:
            raise ValueError("La lunghezza dei blocchi deve essere almeno 1 mese")
        if self.vol_multiplier <= 0:
            raise ValueError("Il moltiplicatore di volatilità deve essere positivo")

    @property
    def months(self) -> int:
        """Horizon in months."""
        return int(self.horizon_years * config.MONTHS_PER_YEAR)

    @property
    def total_contributed(self) -> float:
        """Initial capital plus all contributions over the horizon."""
        return self.initial_capital + self.monthly_contribution * self.months


@dataclass
class MonteCarloResult:
    """Simulation output."""

    config: MonteCarloConfig
    percentiles_nominal: pd.DataFrame
    percentiles_real: pd.DataFrame
    final_nominal: np.ndarray
    final_real: np.ndarray
    prob_nominal: float
    prob_real: float
    expected_shortfall: float
    simulated_cagr_median: float
    returns: np.ndarray

    @property
    def median_final(self) -> float:
        """Median terminal wealth (nominal)."""
        return float(np.median(self.final_nominal))

    @property
    def p5_final(self) -> float:
        """5th percentile of terminal wealth (nominal)."""
        return float(np.percentile(self.final_nominal, 5))

    @property
    def p95_final(self) -> float:
        """95th percentile of terminal wealth (nominal)."""
        return float(np.percentile(self.final_nominal, 95))

    @property
    def goal_nominal_for_real(self) -> float:
        """Nominal amount at the horizon with the purchasing power of ``goal`` today."""
        cfg = self.config
        return cfg.goal * (1.0 + cfg.inflation) ** cfg.horizon_years


# ---------------------------------------------------------------------------
# Return generation
# ---------------------------------------------------------------------------
def portfolio_monthly_returns(asset_returns: pd.DataFrame, weights: pd.Series) -> pd.Series:
    """Historical monthly returns of a constant-weight (monthly rebalanced) portfolio."""
    w = weights.reindex(asset_returns.columns).fillna(0.0)
    return (asset_returns @ w).rename("portafoglio")


def adjust_returns(
    returns: np.ndarray, mean: float, haircut: float, vol_multiplier: float
) -> np.ndarray:
    """Apply the volatility multiplier and the annual haircut to monthly returns."""
    scaled = mean + vol_multiplier * (returns - mean) if vol_multiplier != 1.0 else returns
    monthly_haircut = (1.0 + haircut) ** (1.0 / config.MONTHS_PER_YEAR)
    return np.maximum((1.0 + scaled) / monthly_haircut - 1.0, -0.99)


def block_bootstrap_indices(
    n_hist: int, n_paths: int, n_months: int, block: int, rng: np.random.Generator
) -> np.ndarray:
    """Indices of a circular block bootstrap, shape ``(n_paths, n_months)``."""
    if n_hist < 2:
        raise ValueError("Storia troppo breve per il bootstrap")
    block = min(block, n_hist)
    n_blocks = -(-n_months // block)  # ceil division
    starts = rng.integers(0, n_hist, size=(n_paths, n_blocks))
    idx = (starts[:, :, None] + np.arange(block)[None, None, :]) % n_hist
    return idx.reshape(n_paths, n_blocks * block)[:, :n_months]


def simulate_returns(
    history: pd.Series | np.ndarray,
    n_paths: int,
    n_months: int,
    method: str = "bootstrap",
    block_months: int = config.MC_DEFAULT_BLOCK_MONTHS,
    haircut: float = config.MC_DEFAULT_HAIRCUT,
    vol_multiplier: float = 1.0,
    seed: int = config.MC_SEED,
) -> np.ndarray:
    """Simulate monthly portfolio returns, shape ``(n_paths, n_months)``."""
    hist = np.asarray(history, dtype=float)
    hist = hist[np.isfinite(hist)]
    if hist.size < 12:
        raise ValueError("Servono almeno 12 rendimenti mensili storici")
    rng = np.random.default_rng(seed)
    mean = float(hist.mean())
    if method == "bootstrap":
        raw = hist[block_bootstrap_indices(hist.size, n_paths, n_months, block_months, rng)]
    elif method == "normal":
        raw = rng.normal(mean, float(hist.std(ddof=1)), size=(n_paths, n_months))
    else:
        raise ValueError(f"Metodo non valido: {method}")
    return adjust_returns(raw, mean, haircut, vol_multiplier)


# ---------------------------------------------------------------------------
# Wealth
# ---------------------------------------------------------------------------
def wealth_paths(returns: np.ndarray, initial: float, contribution: float) -> np.ndarray:
    """Wealth paths including month 0, shape ``(n_paths, n_months + 1)``."""
    n_paths, n_months = returns.shape
    wealth = np.empty((n_paths, n_months + 1))
    wealth[:, 0] = initial
    for t in range(n_months):
        wealth[:, t + 1] = wealth[:, t] * (1.0 + returns[:, t]) + contribution
    return wealth


def growth_and_annuity(returns: np.ndarray, horizons: Sequence[int]) -> dict[int, tuple]:
    """``(G_T, A_T)`` arrays for each horizon T (months): ``W_T = W_0 G_T + C A_T``."""
    wanted = set(horizons)
    max_h = max(wanted)
    if max_h > returns.shape[1]:
        raise ValueError("Orizzonte superiore ai mesi simulati")
    growth = np.ones(returns.shape[0])
    annuity = np.zeros(returns.shape[0])
    out: dict[int, tuple] = {}
    for t in range(max_h):
        factor = 1.0 + returns[:, t]
        growth = growth * factor
        annuity = annuity * factor + 1.0
        if t + 1 in wanted:
            out[t + 1] = (growth.copy(), annuity.copy())
    return out


def success_probability(
    growth: np.ndarray, annuity: np.ndarray, initial: float, contribution: float, target: float
) -> float:
    """Share of paths whose terminal wealth reaches ``target``."""
    return float(np.mean(initial * growth + contribution * annuity >= target))


def required_contribution(
    returns: np.ndarray,
    initial: float,
    months: int,
    target: float,
    probability: float,
    max_contribution: float = 1_000_000.0,
    tolerance: float = 1.0,
) -> float | None:
    """Smallest monthly contribution reaching ``target`` with the given probability.

    Uses bisection on the contribution (success probability is non-decreasing in it).
    Returns 0 if the goal is already met without contributions, None if not reachable
    within ``max_contribution`` per month.
    """
    if not 0.0 < probability < 1.0:
        raise ValueError("La probabilità obiettivo deve essere tra 0 e 1 (esclusi)")
    growth, annuity = growth_and_annuity(returns, [months])[months]

    def prob(c: float) -> float:
        return success_probability(growth, annuity, initial, c, target)

    if prob(0.0) >= probability:
        return 0.0
    if prob(max_contribution) < probability:
        return None
    lo, hi = 0.0, max_contribution
    while hi - lo > tolerance:
        mid = 0.5 * (lo + hi)
        if prob(mid) >= probability:
            hi = mid
        else:
            lo = mid
    return hi


def sensitivity_grid(
    returns: np.ndarray,
    initial: float,
    contributions: Sequence[float],
    horizons_years: Sequence[int],
    goal: float,
    inflation: float | None = None,
) -> pd.DataFrame:
    """Success probability for each (monthly contribution, horizon) pair.

    If ``inflation`` is given the goal is expressed in today's euro (real terms).
    Rows: contributions; columns: horizons in years.
    """
    months = [int(y * config.MONTHS_PER_YEAR) for y in horizons_years]
    components = growth_and_annuity(returns, months)
    table = pd.DataFrame(index=list(contributions), columns=list(horizons_years), dtype=float)
    for years, m in zip(horizons_years, months, strict=True):
        growth, annuity = components[m]
        target = goal * (1.0 + inflation) ** years if inflation is not None else goal
        for c in contributions:
            table.loc[c, years] = success_probability(growth, annuity, initial, c, target)
    table.index.name = "Versamento mensile"
    table.columns.name = "Orizzonte (anni)"
    return table


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------
def run_simulation(
    history: pd.Series, cfg: MonteCarloConfig, extra_months: int = 0
) -> MonteCarloResult:
    """Run the Monte Carlo simulation.

    Args:
        history: Historical monthly portfolio returns.
        cfg: Simulation parameters.
        extra_months: Additional months to simulate beyond the horizon (used by the
            sensitivity grid so that longer horizons reuse the same random paths).
    """
    total_months = cfg.months + max(0, extra_months)
    returns = simulate_returns(
        history,
        cfg.n_paths,
        total_months,
        method=cfg.method,
        block_months=cfg.block_months,
        haircut=cfg.haircut,
        vol_multiplier=cfg.vol_multiplier,
        seed=cfg.seed,
    )
    horizon_returns = returns[:, : cfg.months]
    wealth = wealth_paths(horizon_returns, cfg.initial_capital, cfg.monthly_contribution)
    months_idx = np.arange(cfg.months + 1)
    deflator = (1.0 + cfg.inflation) ** (months_idx / config.MONTHS_PER_YEAR)
    real = wealth / deflator

    pct = list(config.MC_PERCENTILES)
    nominal_pct = pd.DataFrame(np.percentile(wealth, pct, axis=0).T, index=months_idx, columns=pct)
    real_pct = pd.DataFrame(np.percentile(real, pct, axis=0).T, index=months_idx, columns=pct)
    nominal_pct.index.name = real_pct.index.name = "mese"

    final_nominal = wealth[:, -1]
    final_real = real[:, -1]
    p5 = np.percentile(final_nominal, 5)
    shortfall = float(final_nominal[final_nominal <= p5].mean())
    path_growth = np.prod(1.0 + horizon_returns, axis=1)
    cagr_paths = path_growth ** (1.0 / cfg.horizon_years) - 1.0

    return MonteCarloResult(
        config=cfg,
        percentiles_nominal=nominal_pct,
        percentiles_real=real_pct,
        final_nominal=final_nominal,
        final_real=final_real,
        prob_nominal=float(np.mean(final_nominal >= cfg.goal)),
        prob_real=float(np.mean(final_real >= cfg.goal)),
        expected_shortfall=shortfall,
        simulated_cagr_median=float(np.median(cagr_paths)),
        returns=returns,
    )


def default_grid(cfg: MonteCarloConfig) -> tuple[list[float], list[int]]:
    """Sensible contribution and horizon values around the current inputs."""
    base = cfg.monthly_contribution
    if base > 0:
        step = max(50.0, round(base * 0.25 / 50.0) * 50.0)
        contributions = sorted({max(0.0, base + k * step) for k in range(-3, 4)})
    else:
        contributions = [0.0, 100.0, 250.0, 500.0, 750.0, 1000.0, 1500.0]
    h = cfg.horizon_years
    horizons = sorted({max(1, h + k) for k in (-10, -5, -2, 0, 2, 5, 10)})
    return contributions, horizons
