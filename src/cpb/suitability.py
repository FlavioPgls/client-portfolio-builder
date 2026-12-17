"""Indicative suitability check of a custom portfolio against the client's risk profile.

Inspired by the MiFID II suitability logic, but deliberately simple and transparent: a
handful of rules, each with a status (``ok``, ``warning``, ``fail``) and a sentence that
explains it. It is **not** a regulatory suitability assessment.

Rules:

1. **Equity share** above the profile maximum -> fail.
2. **Historical volatility** above the profile range -> fail; below the range -> warning.
3. **Single-issuer concentration**: one stock or corporate bond above 10% -> warning,
   above 20% -> fail (government bonds excluded).
4. **Diversification**: more than 30% in single stocks spread over fewer than 10 names
   -> warning.
5. **Currency**: share of instruments traded in a currency other than the euro above an
   indicative limit for the profile -> warning. (A world-equity ETF quoted in euro still
   carries currency risk: this rule only sees the trading currency.)
6. **History length**: fewer than 5 years of common data -> warning.

Thresholds 3-6 are assumptions chosen for the demo and documented in the app.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd

from cpb import config
from cpb.formatting import fmt_num, fmt_pct
from cpb.universe import CustomInstrument

SINGLE_STOCK_WARN = 0.10
SINGLE_STOCK_FAIL = 0.20
MIN_STOCKS = 10
STOCK_SHARE_FOR_DIVERSIFICATION = 0.30
MIN_HISTORY_YEARS = 5.0
TOLERANCE = 1e-6

# Indicative maximum share of instruments traded in a currency other than the euro.
FX_LIMITS: dict[str, float] = {
    "Prudente": 0.10,
    "Moderato": 0.20,
    "Bilanciato": 0.35,
    "Dinamico": 0.50,
    "Aggressivo": 1.00,
}

STATUS_LABELS: dict[str, str] = {"ok": "In linea", "warning": "Attenzione", "fail": "Non in linea"}


@dataclass(frozen=True)
class Check:
    """Outcome of one rule."""

    title: str
    status: str  # "ok" | "warning" | "fail"
    detail: str

    @property
    def label(self) -> str:
        """Italian label of the status."""
        return STATUS_LABELS[self.status]


@dataclass(frozen=True)
class SuitabilityReport:
    """All checks of a portfolio for a profile."""

    profile: str
    checks: tuple[Check, ...]

    @property
    def status(self) -> str:
        """Worst status among the checks."""
        statuses = {c.status for c in self.checks}
        if "fail" in statuses:
            return "fail"
        return "warning" if "warning" in statuses else "ok"

    @property
    def verdict(self) -> str:
        """One-line verdict."""
        return {
            "ok": f"Coerente con il profilo {self.profile}",
            "warning": f"Coerente con il profilo {self.profile}, con alcune attenzioni",
            "fail": f"Non coerente con il profilo {self.profile}",
        }[self.status]

    def table(self) -> pd.DataFrame:
        """Display table: rule, status, explanation."""
        return pd.DataFrame(
            {
                "Controllo": [c.title for c in self.checks],
                "Esito": [c.label for c in self.checks],
                "Dettaglio": [c.detail for c in self.checks],
            }
        )


def category_shares(
    weights: Mapping[str, float], instruments: Mapping[str, CustomInstrument]
) -> pd.Series:
    """Weight of each asset category (all categories, zero if absent)."""
    shares = {c: 0.0 for c in config.BUCKETS}
    for ticker, w in weights.items():
        shares[instruments[ticker].category] += float(w)
    return pd.Series(shares, dtype=float)


def assess(
    weights: Mapping[str, float],
    instruments: Mapping[str, CustomInstrument],
    profile: str,
    volatility: float | None,
    history_years: float,
) -> SuitabilityReport:
    """Run every rule for ``profile``.

    Args:
        weights: Portfolio weights (decimals) keyed by ticker.
        instruments: Instrument definitions keyed by ticker.
        profile: Risk profile name (``config.PROFILES``).
        volatility: Annualised historical volatility of the portfolio (monthly returns).
        history_years: Length of the common price history used for the estimate.
    """
    if profile not in config.PROFILE_SPECS:
        raise ValueError(f"Profilo sconosciuto: {profile}")
    spec = config.PROFILE_SPECS[profile]
    w = {t: float(v) for t, v in weights.items() if float(v) > TOLERANCE}
    checks: list[Check] = []

    # 1. equity share
    equity = float(category_shares(w, instruments)["Azionario"])
    limit = spec.max_equity
    status = "fail" if equity > limit + TOLERANCE else "ok"
    detail = (
        f"Quota azionaria {fmt_pct(equity)} contro un massimo indicativo di "
        f"{fmt_pct(limit, 0)} per il profilo {profile}."
    )
    checks.append(Check("Quota azionaria", status, detail))

    # 2. volatility
    band = f"{fmt_pct(spec.vol_min, 0)}-{fmt_pct(spec.vol_max, 0)}"
    if volatility is None or not np.isfinite(volatility):
        checks.append(
            Check("Volatilità storica", "warning", "Volatilità non calcolabile con i dati.")
        )
    elif volatility > spec.vol_max:
        checks.append(
            Check(
                "Volatilità storica",
                "fail",
                f"{fmt_pct(volatility)} annua, sopra l'intervallo del profilo ({band}).",
            )
        )
    elif volatility < spec.vol_min:
        checks.append(
            Check(
                "Volatilità storica",
                "warning",
                f"{fmt_pct(volatility)} annua, sotto l'intervallo del profilo ({band}): il "
                "portafoglio è più prudente del necessario.",
            )
        )
    else:
        checks.append(
            Check(
                "Volatilità storica",
                "ok",
                f"{fmt_pct(volatility)} annua, dentro l'intervallo del profilo ({band}).",
            )
        )

    # 3. single-stock concentration
    stocks = {t: v for t, v in w.items() if instruments[t].kind == "stock"}
    issuers = {
        t: v
        for t, v in w.items()
        if instruments[t].kind == "stock"
        or (instruments[t].kind == "bond" and instruments[t].govt_bond_share < 1.0)
    }
    if issuers:
        top, top_w = max(issuers.items(), key=lambda kv: kv[1])
        if top_w > SINGLE_STOCK_FAIL + TOLERANCE:
            status = "fail"
        elif top_w > SINGLE_STOCK_WARN + TOLERANCE:
            status = "warning"
        else:
            status = "ok"
        detail = (
            f"Il titolo con il peso maggiore è {instruments[top].name} ({fmt_pct(top_w)}). "
            f"Soglie indicative: attenzione oltre {fmt_pct(SINGLE_STOCK_WARN, 0)}, "
            f"non in linea oltre {fmt_pct(SINGLE_STOCK_FAIL, 0)}."
        )
        checks.append(Check("Concentrazione su singoli titoli", status, detail))

    if stocks:
        # 4. diversification of the direct-stock component
        stock_share = sum(stocks.values())
        few = len(stocks) < MIN_STOCKS and stock_share > STOCK_SHARE_FOR_DIVERSIFICATION
        names = "1 azione singola" if len(stocks) == 1 else f"{len(stocks)} azioni singole"
        detail = f"{fmt_pct(stock_share)} del portafoglio in {names}" + (
            f": con meno di {MIN_STOCKS} titoli il rischio specifico delle singole "
            "società resta elevato."
            if few
            else "."
        )
        checks.append(Check("Diversificazione azionaria", "warning" if few else "ok", detail))

    # 5. currency
    fx_share = sum(v for t, v in w.items() if instruments[t].is_foreign_currency)
    fx_limit = FX_LIMITS[profile]
    status = "warning" if fx_share > fx_limit + TOLERANCE else "ok"
    detail = (
        f"{fmt_pct(fx_share)} in strumenti negoziati in valuta diversa dall'euro "
        f"(soglia indicativa {fmt_pct(fx_limit, 0)} per il profilo {profile})."
    )
    checks.append(Check("Rischio di cambio", status, detail))

    # 6. history length
    status = "warning" if history_years < MIN_HISTORY_YEARS else "ok"
    detail = f"{fmt_num(history_years, 1)} anni di storia comune a tutti gli strumenti" + (
        ": stime di rischio e rendimento poco affidabili." if status == "warning" else "."
    )
    checks.append(Check("Storia dei dati", status, detail))

    return SuitabilityReport(profile=profile, checks=tuple(checks))
