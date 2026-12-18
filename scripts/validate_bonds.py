"""Check the theoretical bond prices against ETFs on Italian government bonds.

No free daily prices exist for single BTPs, but some ETFs hold BTPs of a given maturity.
For each ETF this script values a BTP of similar maturity with the ECB curves and compares
the total-return index of the model with the ETF price (Yahoo Finance, distributions
reinvested):

* the current model (country spread by maturity, from the AAA curve);
* the earlier model (country 10-year spread equal at all maturities), for comparison.

The ETF return is shown gross of its TER, to compare like with like. The model bond and the
ETF are not the same portfolio: the check is about levels and co-movement, not identity.

Usage::

    python scripts/validate_bonds.py
"""

from __future__ import annotations

import dataclasses
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cpb import bonds
from cpb.bonds import BondSpec

# ETF ticker, description, TER, model bond of similar maturity
CASES: list[tuple[str, str, float, BondSpec]] = [
    (
        "28IY.MI",
        "iShares iBonds Dec 2028 Term € Italy Govt",
        0.0012,
        BondSpec("IT", 0.028, date(2028, 12, 1), date(2018, 6, 1), 2),
    ),
    (
        "BTP10.MI",
        "Amundi Italy BTP Government Bond 10Y",
        0.0015,
        BondSpec("IT", 0.0385, date(2034, 9, 1), date(2024, 1, 15), 2),
    ),
    (
        "BTP10.MI",
        "Amundi Italy BTP Government Bond 10Y",
        0.0015,
        BondSpec("IT", 0.04, date(2035, 4, 30), date(2024, 10, 1), 2),
    ),
]


def _etf_prices(ticker: str) -> pd.Series:
    import yfinance as yf

    close = yf.Ticker(ticker).history(period="max", auto_adjust=True)["Close"]
    close.index = pd.DatetimeIndex(close.index).tz_localize(None).normalize()
    return close.dropna()


def _stats(model: pd.Series, etf: pd.Series, ter: float) -> dict[str, float]:
    frame = pd.DataFrame({"model": model, "etf": etf}).dropna()
    # complete months only: around an ex-date the last ETF quote can be stale while the
    # adjusted history is already cut by the distribution (spurious one-day jump)
    last = frame.index[-1]
    if last < last + pd.offsets.BMonthEnd(0):
        frame = frame[frame.index < last.to_period("M").start_time]
    years = (frame.index[-1] - frame.index[0]).days / 365.25
    growth = frame.iloc[-1] / frame.iloc[0]
    monthly = frame.resample("ME").last().pct_change().dropna()
    weekly = frame.resample("W-FRI").last().pct_change().dropna()
    return {
        "from": frame.index[0],
        "to": frame.index[-1],
        "model_ann": float(growth["model"] ** (1 / years) - 1),
        "etf_gross_ann": float(growth["etf"] ** (1 / years) - 1 + ter),
        "corr_m": float(monthly["model"].corr(monthly["etf"])),
        "corr_w": float(weekly["model"].corr(weekly["etf"])),
        "te_m": float((monthly["model"] - monthly["etf"]).std() * np.sqrt(12)),
    }


def main() -> int:
    curve = bonds.load_curve()
    if curve is None or not curve.has_aaa:
        print("Curve BCE (media e AAA) non disponibili: eseguire scripts/refresh_data.py")
        return 1
    flat = dataclasses.replace(curve, aaa_params=None)
    print(f"Curve BCE fino al {curve.end:%d/%m/%Y}\n")
    print(
        "| ETF | Titolo del modello | Periodo | Modello | Rend. annuo modello | "
        "Rend. annuo ETF lordo TER | Correl. mensile | Correl. settimanale | TE mensile |"
    )
    print("|---|---|---|---|---|---|---|---|---|")
    for ticker, _label, ter, spec in CASES:
        etf = _etf_prices(ticker)
        for name, c in (("per scadenza", curve), ("piatto (precedente)", flat)):
            s = _stats(bonds.value_bond(spec, c).total_return, etf, ter)
            print(
                f"| {ticker} | {spec.display_name} | {s['from']:%m/%Y}–{s['to']:%m/%Y} | "
                f"{name} | {100 * s['model_ann']:.2f}% | {100 * s['etf_gross_ann']:.2f}% | "
                f"{s['corr_m']:.3f} | {s['corr_w']:.3f} | {100 * s['te_m']:.2f}% |"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
