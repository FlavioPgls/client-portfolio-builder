"""Generate the sample PDF report in docs/.

Usage::

    python scripts/make_sample_report.py [--profile Bilanciato] [--output docs/sample_report.pdf]

The script refuses to write the sample when the dataset is synthetic, so the published
example is always based on real market data.
"""

from __future__ import annotations

import argparse
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cpb import analysis, config, profiling
from cpb.data import load_market_data
from cpb.report import ReportInputs, build_report

# Answers of the fictitious client used in the sample (a 30-45 year old saver).
SAMPLE_ANSWERS = {
    "age": 3,  # 30-45
    "horizon": 2,  # 5-10 years
    "objective": 2,  # moderate growth
    "loss_reaction": 2,  # hold
    "experience": 2,  # good
    "wealth_share": 2,  # 25-50%
    "income": 2,  # stable
    "liquidity": 2,  # unlikely
}


def main() -> int:
    """Build the sample report; return a process exit code."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default=str(ROOT / "docs" / "sample_report.pdf"))
    parser.add_argument("--allow-synthetic", action="store_true")
    args = parser.parse_args()

    md = load_market_data(allow_download=False, allow_synthetic=args.allow_synthetic)
    if md.is_synthetic and not args.allow_synthetic:
        print("Dati sintetici: report di esempio NON generato. Esegui refresh_data.py.")
        return 1

    result = profiling.evaluate(SAMPLE_ANSWERS)
    profile = result.final_profile
    from cpb import portfolio as pf

    weights = pf.model_weights(profile)
    backtest = analysis.run_backtests(
        md, weights, {"initial_capital": 100_000.0, "apply_taxes": True}
    )
    goal = analysis.run_goal_analysis(
        md,
        weights,
        {
            "initial_capital": 50_000.0,
            "monthly_contribution": 300.0,
            "horizon_years": 15,
            "goal": 150_000.0,
            "apply_taxes": True,
            "withdrawal_years": 20,
            "monthly_withdrawal": 600.0,
        },
    )
    pdf = build_report(
        ReportInputs(
            client_name="Mario Rossi (cliente fittizio)",
            profile=profile,
            profile_result=result,
            weights=weights,
            weights_custom=False,
            market=md,
            backtest=backtest,
            goal=goal,
            generated_on=date.today(),
        )
    )
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(pdf)
    print(f"Report di esempio ({profile}) salvato in {out} ({len(pdf) / 1024:.0f} kB)")
    print(f"Dati: {'SINTETICI' if md.is_synthetic else 'reali'} · {config.DATA_SOURCE_NOTE}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
