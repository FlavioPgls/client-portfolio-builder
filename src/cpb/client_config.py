"""Save and load a client configuration as JSON (questionnaire, profile, weights, parameters)."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Any

from cpb import config, profiling
from cpb import portfolio as pf
from cpb.analysis import BACKTEST_DEFAULTS, GOAL_DEFAULTS

FORMAT_VERSION = 1


@dataclass
class ClientConfig:
    """Everything needed to restore a client session."""

    client_name: str = ""
    answers: dict[str, int] = field(default_factory=dict)
    profile: str | None = None
    weights_pct: dict[str, float] = field(default_factory=dict)
    weights_custom: bool = False
    backtest: dict[str, Any] = field(default_factory=dict)
    goal: dict[str, Any] = field(default_factory=dict)

    def to_json(self) -> str:
        """Serialise to pretty-printed JSON."""
        payload = {"app": config.APP_NAME, "format_version": FORMAT_VERSION, **asdict(self)}
        return json.dumps(payload, indent=2, ensure_ascii=False)


def from_json(text: str) -> tuple[ClientConfig | None, list[str]]:
    """Parse and validate a JSON configuration.

    Returns:
        ``(config, errors)``: config is None when the file is unusable; non-blocking
        problems (e.g. an unknown parameter) are dropped and reported in ``errors``.
    """
    errors: list[str] = []
    try:
        payload = json.loads(text)
    except (json.JSONDecodeError, UnicodeDecodeError):
        return None, ["Il file non è un JSON valido."]
    if not isinstance(payload, dict) or payload.get("app") != config.APP_NAME:
        return None, ["Il file non è una configurazione di Client Portfolio Builder."]

    cfg = ClientConfig(client_name=str(payload.get("client_name", ""))[:80])

    answers = payload.get("answers") or {}
    if answers:
        try:
            clean = {k: int(v) for k, v in answers.items() if k in profiling.QUESTIONS_BY_KEY}
            profiling.evaluate(clean)
            cfg.answers = clean
        except (ValueError, TypeError, AttributeError):
            errors.append("Risposte al questionario non valide: ignorate.")

    profile = payload.get("profile")
    if profile is not None:
        if profile in config.PROFILES:
            cfg.profile = profile
        else:
            errors.append(f"Profilo sconosciuto '{profile}': ignorato.")

    weights = payload.get("weights_pct") or {}
    if weights:
        try:
            series = pf.weights_series({k: float(v) / 100.0 for k, v in weights.items()})
            problems = pf.validate_weights(series, tol=1e-4)
        except (ValueError, TypeError, AttributeError):
            problems = ["pesi non numerici o classi sconosciute"]
        if problems:
            errors.append("Pesi non validi (" + "; ".join(problems) + "): ignorati.")
        else:
            cfg.weights_pct = {k: float(v) for k, v in weights.items()}
            cfg.weights_custom = bool(payload.get("weights_custom", False))

    cfg.backtest = _known(payload.get("backtest"), BACKTEST_DEFAULTS, "backtest", errors)
    cfg.goal = _known(payload.get("goal"), GOAL_DEFAULTS, "obiettivi", errors)
    if cfg.backtest.get("rebalancing", "annual") not in config.REBALANCING_OPTIONS:
        errors.append("Frequenza di ribilanciamento non valida: ignorata.")
        cfg.backtest.pop("rebalancing")
    if cfg.backtest.get("benchmark", next(iter(config.BENCHMARKS))) not in config.BENCHMARKS:
        errors.append("Benchmark sconosciuto: ignorato.")
        cfg.backtest.pop("benchmark")
    return cfg, errors


def _known(section: Any, defaults: dict[str, Any], name: str, errors: list[str]) -> dict[str, Any]:
    """Keep only known keys, coercing each value to the type of its default."""
    if not isinstance(section, dict):
        return {}
    unknown = sorted(set(section) - set(defaults))
    if unknown:
        errors.append(f"Parametri {name} sconosciuti ignorati: {', '.join(unknown)}.")
    out: dict[str, Any] = {}
    for key, default in defaults.items():
        if key not in section:
            continue
        value = section[key]
        if default is None:
            out[key] = None if value is None else _to_float(value, key, name, errors)
            if key in out and out[key] is None and value is not None:
                out.pop(key)
        elif isinstance(default, str):
            out[key] = str(value)
        elif isinstance(default, bool):
            out[key] = bool(value)
        else:
            converted = _to_float(value, key, name, errors)
            if converted is not None:
                out[key] = type(default)(converted)
    return out


def _to_float(value: Any, key: str, name: str, errors: list[str]) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        errors.append(f"Parametro {name} '{key}' non valido: ignorato.")
        return None
