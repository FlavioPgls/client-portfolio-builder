"""Generate the sample PDF report of a custom portfolio in docs/.

Usage::

    python scripts/make_custom_sample_report.py [--output docs/sample_custom_report.pdf]

Prices of stocks, ETFs and ETCs are downloaded from Yahoo Finance at run time; the two
single bonds are *theoretical* (priced on the ECB yield curve) and carry no ISIN, because
they are illustrative securities, not real issues. The script needs a network connection.
"""

from __future__ import annotations

import argparse
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cpb import analysis, bonds, builder, custom_report, universe
from cpb.builder import BUILDER_DEFAULTS

PROFILE = "Bilanciato"
CLIENT = "Mario Rossi (cliente fittizio)"

# (ticker, weight): listed instruments, names and types as proposed by the app.
LISTED = (("VWCE.DE", 0.35), ("ENI.MI", 0.10), ("SGLD.MI", 0.10))

# Illustrative bonds (no ISIN: they are not real issues).
BONDS = (
    (
        bonds.BondSpec(
            issuer="IT",
            coupon=0.03,
            maturity=date(2034, 3, 1),
            issue_date=date(2019, 3, 1),
            frequency=2,
        ),
        0.30,
    ),
    (
        bonds.BondSpec(
            issuer="CORP",
            coupon=0.025,
            maturity=date(2031, 6, 1),
            issue_date=date(2019, 6, 1),
            frequency=1,
            extra_spread_bps=120,
            name="Societaria investment grade 2,50% 06/2031 (stima)",
        ),
        0.15,
    ),
)

PARAMS = {**BUILDER_DEFAULTS, "initial_capital": 100_000.0, "apply_taxes": True}
GOAL = {
    **analysis.GOAL_DEFAULTS,
    "initial_capital": 50_000.0,
    "monthly_contribution": 300.0,
    "horizon_years": 15,
    "goal": 150_000.0,
}


def main() -> int:
    """Build the sample custom report; return a process exit code."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default=str(ROOT / "docs" / "sample_custom_report.pdf"))
    args = parser.parse_args()

    rows = []
    for ticker, weight in LISTED:
        h = universe.download_history(ticker)
        inst = universe.suggest_instrument(ticker, h.name, h.quote_type, h.currency, h.exchange)
        rows.append(builder.instrument_to_row(inst, weight))
    for spec, weight in BONDS:
        rows.append(builder.bond_to_row(spec, weight))

    instruments, weights = builder.rows_to_portfolio(rows)
    specs = builder.rows_to_bonds(rows)
    curve = bonds.load_curve()
    tickers = list(weights) + list(universe.model_weights_by_ticker(PROFILE))
    fetched = builder.fetch_euro_prices(
        tickers, universe.download_history, universe.download_fx, specs, curve
    )
    if fetched.euro is None:
        print(f"Download non riuscito: {fetched.errors}")
        return 1
    result = builder.analyse(instruments, weights, fetched.euro, PROFILE, PARAMS, specs, curve)
    goal = None
    if result.can_simulate_goals:
        goal = analysis.run_goal_analysis(
            result.md, result.weights, GOAL, tax_rate=result.gain_tax_rate
        )
    pdf = custom_report.build_custom_report(
        custom_report.default_inputs(result, PROFILE, PARAMS, goal, CLIENT)
    )
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(pdf)
    md = result.md
    print(
        f"Report di esempio salvato in {out} ({len(pdf) / 1024:.0f} kB) · periodo "
        f"{md.start:%d/%m/%Y} – {md.end:%d/%m/%Y} · verifica: {result.suitability.verdict}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
