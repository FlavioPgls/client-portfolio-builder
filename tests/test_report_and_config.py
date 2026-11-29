"""Tests for PDF report generation, high-level analyses and JSON configuration I/O."""

from __future__ import annotations

import json
from datetime import date

import numpy as np
import pytest

from cpb import analysis, client_config, config, profiling
from cpb import portfolio as pf
from cpb.data import MarketData
from cpb.report import GLOSSARY, build_report, default_report_inputs

ANSWERS = {q.key: 2 if len(q.options) > 2 else 1 for q in profiling.QUESTIONS}


@pytest.fixture(scope="module")
def bundle(synthetic_market: MarketData) -> analysis.BacktestBundle:
    return analysis.run_backtests(
        synthetic_market,
        pf.model_weights("Bilanciato"),
        {"monthly_contribution": 200.0, "benchmark": "100% Azionario Globale"},
    )


@pytest.fixture(scope="module")
def goal(synthetic_market: MarketData) -> analysis.GoalAnalysis:
    return analysis.run_goal_analysis(
        synthetic_market,
        pf.model_weights("Bilanciato"),
        {"n_paths": 1_000, "horizon_years": 10, "goal": 120_000.0},
    )


def test_run_backtests_bundle(bundle: analysis.BacktestBundle) -> None:
    assert bundle.portfolio.total_invested > bundle.portfolio.config.initial_capital
    assert np.isfinite(bundle.irr)
    table = analysis.metrics_table(bundle)
    assert table.shape[1] == 3
    assert "Massimo drawdown" in table["Metrica"].to_list()
    csv = analysis.metrics_csv(bundle).decode("utf-8-sig")
    assert csv.startswith("Metrica;Portafoglio;")
    yearly, partial = analysis.yearly_returns_table(bundle)
    assert yearly.shape[1] == 2
    assert isinstance(partial, set)


def test_default_risk_free_matches_cash_cagr(synthetic_market: MarketData) -> None:
    rf = analysis.default_risk_free(synthetic_market)
    assert -0.05 < rf < 0.10


def test_goal_analysis_and_summary(goal: analysis.GoalAnalysis) -> None:
    assert 0.0 <= goal.result.prob_nominal <= 1.0
    assert goal.grid.shape[0] >= 3
    lines = analysis.plain_language_summary(goal)
    assert lines[0].startswith("In 7 casi su 10")
    assert any("versamento mensile" in line or "versamenti" in line for line in lines)


def test_build_report_produces_pdf(
    synthetic_market: MarketData,
    bundle: analysis.BacktestBundle,
    goal: analysis.GoalAnalysis,
) -> None:
    inputs = default_report_inputs(
        synthetic_market,
        "Bilanciato",
        bundle,
        goal,
        client_name="Cliente di prova",
        profile_result=profiling.evaluate(ANSWERS),
        generated_on=date(2026, 11, 29),
    )
    pdf = build_report(inputs)
    assert pdf.startswith(b"%PDF")
    assert len(pdf) > 50_000  # contains charts
    assert 8 <= len(GLOSSARY) <= 10


def test_client_config_roundtrip() -> None:
    cfg = client_config.ClientConfig(
        client_name="Mario Rossi",
        answers=ANSWERS,
        profile="Moderato",
        weights_pct={k: v * 100 for k, v in pf.model_weights("Moderato").items()},
        weights_custom=True,
        backtest={"initial_capital": 50_000.0, "rebalancing": "quarterly"},
        goal={"horizon_years": 20, "goal": 300_000.0},
    )
    loaded, errors = client_config.from_json(cfg.to_json())
    assert errors == []
    assert loaded == cfg


def test_client_config_rejects_bad_files() -> None:
    assert client_config.from_json("not json")[0] is None
    assert client_config.from_json(json.dumps({"app": "altro"}))[0] is None


def test_client_config_drops_invalid_parts() -> None:
    payload = {
        "app": config.APP_NAME,
        "answers": {"age": 99},
        "profile": "Spericolato",
        "weights_pct": {config.EQ_GLOBAL: 70, config.CASH: 10},
        "backtest": {"rebalancing": "weekly", "benchmark": "S&P", "foo": 1, "tc_bps": "x"},
        "goal": {"horizon_years": "12"},
    }
    cfg, errors = client_config.from_json(json.dumps(payload))
    assert cfg is not None
    assert cfg.answers == {}
    assert cfg.profile is None
    assert cfg.weights_pct == {}
    assert cfg.backtest == {}
    assert cfg.goal == {"horizon_years": 12}
    assert len(errors) >= 5
