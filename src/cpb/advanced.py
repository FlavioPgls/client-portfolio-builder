"""Advanced analyses: parametric and historical stress tests, constrained efficient frontier.

Stress tests are *hypotheses*, not forecasts:

* parametric shocks apply an instantaneous move to each asset class; the bond impact of a
  rate shock is approximated with modified duration, ``ΔP/P ≈ -D × Δy`` (durations in
  ``config.STRESS_DURATION_YEARS`` are assumptions, convexity ignored);
* historical episodes replay the real return of each asset class over a past window, with
  weights fixed at the start of the window.

The efficient frontier is a classic mean-variance (Markowitz) optimisation on historical
monthly returns, long-only, with min/max bounds per class, solved with SLSQP.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from cpb import config


@dataclass(frozen=True)
class Shock:
    """A parametric scenario: instantaneous return per asset class."""

    name: str
    returns: dict[str, float]
    note: str = ""


def rate_shock_returns(delta_yield: float) -> dict[str, float]:
    """Approximate price impact of a parallel yield shift on bond classes (duration only)."""
    return {k: -d * delta_yield for k, d in config.STRESS_DURATION_YEARS.items()}


def default_shocks() -> list[Shock]:
    """The standard set of parametric scenarios shown in the app."""
    rates = rate_shock_returns(0.01)
    equity = {config.EQ_GLOBAL: -0.20, config.EQ_EM: -0.20}
    return [
        Shock("Azionario −20%", equity, "Calo istantaneo del 20% di tutte le azioni."),
        Shock(
            "Tassi +1%",
            rates,
            "Rialzo parallelo di 1 punto: governativi −7% (durata ipotetica 7 anni), "
            "corporate −4,5% (4,5 anni).",
        ),
        Shock("Oro −10%", {config.GOLD: -0.10}, "Calo del 10% del prezzo dell'oro in euro."),
        Shock(
            "Combinato: azioni −20% e tassi +1%",
            {**equity, **rates},
            "Scenario in stile 2022: azioni e obbligazioni scendono insieme.",
        ),
    ]


def stress_impact(weights: pd.Series, shocks: list[Shock]) -> pd.Series:
    """Portfolio return under each scenario: ``Σ w_i × shock_i``."""
    out = {}
    for shock in shocks:
        s = pd.Series(shock.returns, dtype=float).reindex(weights.index).fillna(0.0)
        out[shock.name] = float((weights * s).sum())
    return pd.Series(out, name="impatto")


HISTORICAL_EPISODES: dict[str, tuple[str, str]] = {
    "Crollo Covid (19/02/2020 – 23/03/2020)": ("2020-02-19", "2020-03-23"),
    "Rialzo dei tassi (31/12/2021 – 30/09/2022)": ("2021-12-31", "2022-09-30"),
    "Q4 2018 (28/09/2018 – 24/12/2018)": ("2018-09-28", "2018-12-24"),
}

# Month-end windows for the extended monthly history (from 2000).
MONTHLY_EPISODES: dict[str, tuple[str, str]] = {
    "Bolla dot-com (08/2000 – 09/2002)": ("2000-08-31", "2002-09-30"),
    "Crisi finanziaria (10/2007 – 02/2009)": ("2007-10-31", "2009-02-28"),
    "Crisi del debito sovrano (06/2011 – 09/2011)": ("2011-06-30", "2011-09-30"),
    "Covid (01/2020 – 03/2020)": ("2020-01-31", "2020-03-31"),
    "Rialzo dei tassi (12/2021 – 09/2022)": ("2021-12-31", "2022-09-30"),
}


def episodes_for(frequency: str) -> dict[str, tuple[str, str]]:
    """Historical episodes suited to the data frequency ("D" daily, "M" monthly)."""
    return MONTHLY_EPISODES if frequency == "M" else HISTORICAL_EPISODES


def historical_episodes(
    weights: pd.Series, prices: pd.DataFrame, episodes: Mapping[str, tuple[str, str]] | None = None
) -> pd.DataFrame:
    """Real return of the portfolio (buy & hold within the window) in past stress episodes."""
    rows = []
    for name, (start, end) in (episodes or HISTORICAL_EPISODES).items():
        window = prices.loc[start:end]
        if len(window) < 2 or window.index[0] > pd.Timestamp(start) + pd.Timedelta(days=7):
            continue
        asset_ret = window.iloc[-1] / window.iloc[0] - 1.0
        port = float((weights.reindex(asset_ret.index).fillna(0.0) * asset_ret).sum())
        rows.append(
            {
                "Episodio": name,
                "Portafoglio": port,
                **{config.ASSET_CLASS_SHORT[k]: float(asset_ret[k]) for k in asset_ret.index},
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Efficient frontier
# ---------------------------------------------------------------------------
def annual_moments(monthly_returns: pd.DataFrame) -> tuple[pd.Series, pd.DataFrame]:
    """Annualised arithmetic mean (×12) and covariance (×12) of monthly returns."""
    m = config.MONTHS_PER_YEAR
    return monthly_returns.mean() * m, monthly_returns.cov(ddof=1) * m


@dataclass
class FrontierResult:
    """Constrained efficient frontier and the optimised counterpart of a portfolio."""

    frontier: pd.DataFrame  # columns: return, volatility, + one column per asset class
    optimized_weights: pd.Series | None
    optimized_point: tuple[float, float] | None  # (volatility, return)
    model_point: tuple[float, float]


def _bounds(
    keys: list[str], min_weight: float, max_weight: float, fixed: Mapping[str, tuple] | None
) -> list[tuple[float, float]]:
    out = []
    for k in keys:
        lo, hi = (fixed or {}).get(k, (min_weight, max_weight))
        out.append((float(lo), float(hi)))
    return out


def _solve(
    objective, x0: np.ndarray, bounds: list[tuple[float, float]], constraints: list[dict]
) -> np.ndarray | None:
    res = minimize(
        objective,
        x0,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={"maxiter": 500, "ftol": 1e-12},
    )
    return res.x if res.success else None


def efficient_frontier(
    monthly_returns: pd.DataFrame,
    model_weights: pd.Series,
    min_weight: float = 0.0,
    max_weight: float = 0.6,
    n_points: int = 30,
    bounds_by_class: Mapping[str, tuple[float, float]] | None = None,
) -> FrontierResult:
    """Long-only mean-variance frontier with per-class bounds.

    Also returns the portfolio with the highest expected return for the same volatility as
    ``model_weights`` (the "optimised" counterpart), if feasible.
    """
    keys = list(monthly_returns.columns)
    mu, cov = annual_moments(monthly_returns)
    mu_v, cov_m = mu.to_numpy(), cov.to_numpy()
    bounds = _bounds(keys, min_weight, max_weight, bounds_by_class)
    lo_sum = sum(b[0] for b in bounds)
    hi_sum = sum(b[1] for b in bounds)
    if lo_sum > 1 + 1e-9 or hi_sum < 1 - 1e-9:
        raise ValueError("Vincoli incompatibili: i limiti non permettono pesi che sommano a 100%")
    x0 = np.clip(
        np.full(len(keys), 1.0 / len(keys)), [b[0] for b in bounds], [b[1] for b in bounds]
    )
    x0 = x0 / x0.sum()
    budget = {"type": "eq", "fun": lambda w: np.sum(w) - 1.0}

    def variance(w: np.ndarray) -> float:
        return float(w @ cov_m @ w)

    w_min = _solve(variance, x0, bounds, [budget])
    w_max_ret = _solve(lambda w: -float(w @ mu_v), x0, bounds, [budget])
    if w_min is None or w_max_ret is None:
        raise ValueError("Ottimizzazione non riuscita con i vincoli indicati")
    r_lo, r_hi = float(w_min @ mu_v), float(w_max_ret @ mu_v)

    rows = []
    for target in np.linspace(r_lo, r_hi, n_points):
        cons = [budget, {"type": "eq", "fun": lambda w, t=target: float(w @ mu_v) - t}]
        w = _solve(variance, w_min, bounds, cons)
        if w is None:
            continue
        rows.append(
            {
                "return": float(w @ mu_v),
                "volatility": float(np.sqrt(variance(w))),
                **dict(zip(keys, w, strict=True)),
            }
        )
    frontier = pd.DataFrame(rows).sort_values("volatility").reset_index(drop=True)

    mw = model_weights.reindex(keys).fillna(0.0).to_numpy()
    model_vol = float(np.sqrt(variance(mw)))
    model_point = (model_vol, float(mw @ mu_v))
    vol_cons = {"type": "ineq", "fun": lambda w: model_vol**2 - variance(w)}
    w_opt = _solve(lambda w: -float(w @ mu_v), w_min, bounds, [budget, vol_cons])
    if w_opt is None or np.sqrt(variance(w_min)) > model_vol + 1e-9:
        return FrontierResult(frontier, None, None, model_point)
    w_opt = np.clip(w_opt, 0.0, 1.0)
    w_opt = w_opt / w_opt.sum()
    optimized = pd.Series(w_opt, index=keys)
    return FrontierResult(
        frontier,
        optimized,
        (float(np.sqrt(variance(w_opt))), float(w_opt @ mu_v)),
        model_point,
    )
