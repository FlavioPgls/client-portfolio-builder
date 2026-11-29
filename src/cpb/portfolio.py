"""Model portfolios: weights, validation, allocation breakdown and profile limits.

Weights are ``pd.Series`` of decimals indexed by asset-class key, in the canonical order
``config.ASSET_CLASSES``.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd

from cpb import config
from cpb.formatting import fmt_pct

WEIGHT_TOLERANCE = 1e-6


def weights_series(weights: Mapping[str, float]) -> pd.Series:
    """Build a weights Series in canonical order, filling absent classes with zero."""
    unknown = set(weights) - set(config.ASSET_CLASSES)
    if unknown:
        raise ValueError(f"Classi di attivo sconosciute: {', '.join(sorted(unknown))}")
    return pd.Series(
        {k: float(weights.get(k, 0.0)) for k in config.ASSET_CLASSES}, dtype=float, name="peso"
    )


def model_weights(profile: str) -> pd.Series:
    """Model-portfolio weights (decimals) for a risk profile."""
    if profile not in config.MODEL_WEIGHTS_PCT:
        raise ValueError(f"Profilo sconosciuto: {profile}")
    pct = config.MODEL_WEIGHTS_PCT[profile]
    return weights_series({k: v / 100.0 for k, v in pct.items()})


def validate_weights(weights: pd.Series, tol: float = WEIGHT_TOLERANCE) -> list[str]:
    """Return a list of blocking errors (empty if the weights are valid).

    Rules: no negative weights (long-only), no weight above 100%, sum equal to 100%.
    """
    errors: list[str] = []
    if weights.isna().any():
        errors.append("Sono presenti pesi non numerici.")
        return errors
    if (weights < -tol).any():
        errors.append("I pesi non possono essere negativi (nessuna vendita allo scoperto).")
    if (weights > 1 + tol).any():
        errors.append("Nessun peso può superare il 100%.")
    total = float(weights.sum())
    if abs(total - 1.0) > tol:
        errors.append(f"La somma dei pesi deve essere 100% (attuale: {fmt_pct(total, 2)}).")
    return errors


def allocation_by_bucket(weights: pd.Series) -> pd.Series:
    """Aggregate weights into Azionario / Obbligazionario / Alternativi / Monetario."""
    buckets = weights.groupby(config.ASSET_CLASS_BUCKET).sum()
    return buckets.reindex(config.BUCKETS).fillna(0.0)


def equity_share(weights: pd.Series) -> float:
    """Total equity weight."""
    return float(allocation_by_bucket(weights)["Azionario"])


def weighted_ter(weights: pd.Series) -> float:
    """Weighted average TER of the portfolio (indicative TER assumptions)."""
    ters = pd.Series({k: config.INSTRUMENTS[k].ter for k in config.ASSET_CLASSES})
    return float((weights.reindex(ters.index).fillna(0.0) * ters).sum())


def annual_covariance(monthly_returns: pd.DataFrame) -> pd.DataFrame:
    """Annualised covariance matrix (monthly sample covariance x 12)."""
    return monthly_returns.cov(ddof=1) * config.MONTHS_PER_YEAR


def portfolio_volatility(weights: pd.Series, monthly_returns: pd.DataFrame) -> float:
    """Ex-post annualised volatility of a constant-mix portfolio: sqrt(w' Σ w)."""
    cov = annual_covariance(monthly_returns)
    w = weights.reindex(cov.index).fillna(0.0).to_numpy()
    return float(np.sqrt(w @ cov.to_numpy() @ w))


def risk_contributions(weights: pd.Series, monthly_returns: pd.DataFrame) -> pd.Series:
    """Percentage contribution of each asset class to portfolio variance (sums to 1)."""
    cov = annual_covariance(monthly_returns)
    w = weights.reindex(cov.index).fillna(0.0)
    marginal = cov.to_numpy() @ w.to_numpy()
    total = float(w.to_numpy() @ marginal)
    if total <= 0:
        return pd.Series(0.0, index=w.index)
    return pd.Series(w.to_numpy() * marginal / total, index=w.index)


def profile_limit_warnings(
    weights: pd.Series, profile: str, volatility: float | None = None
) -> list[str]:
    """Non-blocking warnings when a (custom) portfolio leaves its profile limits."""
    spec = config.PROFILE_SPECS[profile]
    warnings: list[str] = []
    eq = equity_share(weights)
    if eq > spec.max_equity + WEIGHT_TOLERANCE:
        warnings.append(
            f"La quota azionaria ({fmt_pct(eq)}) supera il massimo indicativo del profilo "
            f"{profile} ({fmt_pct(spec.max_equity, 0)})."
        )
    if volatility is not None and np.isfinite(volatility):
        if volatility > spec.vol_max:
            warnings.append(
                f"La volatilità storica stimata ({fmt_pct(volatility)}) è superiore "
                f"all'intervallo del profilo {profile} "
                f"({fmt_pct(spec.vol_min, 0)}-{fmt_pct(spec.vol_max, 0)})."
            )
        elif volatility < spec.vol_min:
            warnings.append(
                f"La volatilità storica stimata ({fmt_pct(volatility)}) è inferiore "
                f"all'intervallo del profilo {profile}: il portafoglio è più prudente del "
                "necessario."
            )
    if float(weights.max()) > 0.80 + WEIGHT_TOLERANCE:
        warnings.append("Oltre l'80% in una sola classe di attivo: diversificazione ridotta.")
    return warnings


def is_model_portfolio(weights: pd.Series, profile: str) -> bool:
    """True if ``weights`` equal the model portfolio of ``profile``."""
    return bool(np.allclose(weights.to_numpy(), model_weights(profile).to_numpy(), atol=1e-9))


def instruments_table(weights: pd.Series) -> pd.DataFrame:
    """Table of instruments with weight, ISIN and indicative TER (raw numbers)."""
    rows = []
    for key in config.ASSET_CLASSES:
        inst = config.INSTRUMENTS[key]
        rows.append(
            {
                "Classe di attivo": config.ASSET_CLASS_LABELS[key],
                "Strumento": inst.name,
                "Ticker": inst.ticker,
                "ISIN": inst.isin or "da verificare",
                "Proventi": inst.distribution,
                "TER indicativo": inst.ter,
                "Peso": float(weights.get(key, 0.0)),
            }
        )
    return pd.DataFrame(rows)
