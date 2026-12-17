"""Thin helpers around ``st.session_state`` to share data between pages.

Only plain Python objects are stored (dicts, strings, the ``ProfileResult``), so that
pages never depend on widget state, which Streamlit discards when a page is left.
"""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

from cpb import portfolio as pf
from cpb import profiling
from cpb.analysis import BACKTEST_DEFAULTS, GOAL_DEFAULTS
from cpb.builder import BUILDER_DEFAULTS
from cpb.client_config import ClientConfig

ANSWERS = "cpb_answers"
PROFILE_RESULT = "cpb_profile_result"
PROFILE = "cpb_profile"
WEIGHTS = "cpb_weights"
WEIGHTS_PROFILE = "cpb_weights_profile"
WEIGHTS_CUSTOM = "cpb_weights_custom"
BT_PARAMS = "cpb_bt_params"
GOAL_PARAMS = "cpb_goal_params"
CLIENT_NAME = "cpb_client_name"
HISTORY_MODE = "cpb_history_mode"
FREE_ROWS = "cpb_free_rows"
FREE_PARAMS = "cpb_free_params"
FREE_VERSION = "cpb_free_version"


def history_mode() -> str:
    """Selected data history: "etf" (daily, from 2014) or "extended" (monthly, from 2000)."""
    return str(st.session_state.get(HISTORY_MODE, "etf"))


def set_history_mode(mode: str) -> None:
    """Select the data history."""
    st.session_state[HISTORY_MODE] = mode if mode in ("etf", "extended") else "etf"


def answers() -> dict[str, int]:
    """Stored questionnaire answers (question key -> option index)."""
    return dict(st.session_state.get(ANSWERS, {}))


def profile_result() -> profiling.ProfileResult | None:
    """Result of the last completed questionnaire."""
    return st.session_state.get(PROFILE_RESULT)


def profile() -> str | None:
    """Profile currently in use (computed or manually overridden)."""
    return st.session_state.get(PROFILE)


def set_questionnaire(ans: dict[str, int], result: profiling.ProfileResult) -> None:
    """Store answers and result; the computed profile becomes the active one."""
    st.session_state[ANSWERS] = dict(ans)
    st.session_state[PROFILE_RESULT] = result
    set_profile(result.final_profile)


def set_profile(name: str) -> None:
    """Activate a profile; model weights are reloaded when the profile changes."""
    if name != st.session_state.get(PROFILE):
        st.session_state[PROFILE] = name
        reset_weights(name)


def reset_weights(name: str) -> None:
    """Restore the model portfolio of ``name``."""
    st.session_state[WEIGHTS] = pf.model_weights(name).to_dict()
    st.session_state[WEIGHTS_PROFILE] = name
    st.session_state[WEIGHTS_CUSTOM] = False


def weights() -> pd.Series | None:
    """Weights in use (custom or model) for the active profile; None without a profile."""
    name = profile()
    if name is None:
        return None
    if st.session_state.get(WEIGHTS_PROFILE) != name or WEIGHTS not in st.session_state:
        reset_weights(name)
    return pf.weights_series(st.session_state[WEIGHTS])


def set_custom_weights(w: pd.Series) -> None:
    """Store user-edited weights for the active profile."""
    st.session_state[WEIGHTS] = w.to_dict()
    st.session_state[WEIGHTS_PROFILE] = profile()
    st.session_state[WEIGHTS_CUSTOM] = True


def weights_are_custom() -> bool:
    """True if the active weights were edited by the user."""
    return bool(st.session_state.get(WEIGHTS_CUSTOM, False))


def bt_params() -> dict[str, Any]:
    """Backtest parameters (defaults filled in)."""
    return {**BACKTEST_DEFAULTS, **st.session_state.get(BT_PARAMS, {})}


def set_bt_params(params: dict[str, Any]) -> None:
    """Store backtest parameters."""
    st.session_state[BT_PARAMS] = dict(params)


def goal_params() -> dict[str, Any]:
    """Goal / Monte Carlo parameters (defaults filled in)."""
    return {**GOAL_DEFAULTS, **st.session_state.get(GOAL_PARAMS, {})}


def set_goal_params(params: dict[str, Any]) -> None:
    """Store goal / Monte Carlo parameters."""
    st.session_state[GOAL_PARAMS] = dict(params)


def client_name() -> str:
    """Fictitious client name used in the report."""
    return str(st.session_state.get(CLIENT_NAME, ""))


def set_client_name(name: str) -> None:
    """Store the client name."""
    st.session_state[CLIENT_NAME] = name


def export_config() -> ClientConfig:
    """Snapshot of the session as a ``ClientConfig``."""
    w = weights()
    return ClientConfig(
        client_name=client_name(),
        answers=answers(),
        profile=profile(),
        weights_pct={k: round(v * 100, 4) for k, v in w.items()} if w is not None else {},
        weights_custom=weights_are_custom(),
        backtest=dict(st.session_state.get(BT_PARAMS, {})),
        goal=dict(st.session_state.get(GOAL_PARAMS, {})),
    )


def import_config(cfg: ClientConfig) -> None:
    """Restore a session from a validated ``ClientConfig``."""
    for key in (ANSWERS, PROFILE_RESULT, PROFILE, WEIGHTS, WEIGHTS_PROFILE, WEIGHTS_CUSTOM):
        st.session_state.pop(key, None)
    if cfg.answers:
        result = profiling.evaluate(cfg.answers)
        st.session_state[ANSWERS] = dict(cfg.answers)
        st.session_state[PROFILE_RESULT] = result
    if cfg.profile:
        set_profile(cfg.profile)
    elif profile_result() is not None:
        set_profile(profile_result().final_profile)  # type: ignore[union-attr]
    if cfg.weights_pct and profile() is not None:
        w = pf.weights_series({k: v / 100.0 for k, v in cfg.weights_pct.items()})
        if cfg.weights_custom:
            set_custom_weights(w)
    st.session_state[BT_PARAMS] = dict(cfg.backtest)
    st.session_state[GOAL_PARAMS] = dict(cfg.goal)
    st.session_state[CLIENT_NAME] = cfg.client_name


# ---------------------------------------------------------------------------
# Custom-portfolio builder
# ---------------------------------------------------------------------------
def free_rows() -> list[dict[str, Any]]:
    """Rows of the custom-portfolio table (plain dicts, one per instrument)."""
    return [dict(r) for r in st.session_state.get(FREE_ROWS, [])]


def set_free_rows(rows: list[dict[str, Any]], structural: bool = True) -> None:
    """Store the custom-portfolio rows; ``structural`` resets the table widget."""
    st.session_state[FREE_ROWS] = [dict(r) for r in rows]
    if structural:
        st.session_state[FREE_VERSION] = free_version() + 1


def free_version() -> int:
    """Version of the table widget (bumped when rows are added, removed or rescaled)."""
    return int(st.session_state.get(FREE_VERSION, 0))


def free_params() -> dict[str, Any]:
    """Parameters of the custom-portfolio analysis."""
    return {**BUILDER_DEFAULTS, **st.session_state.get(FREE_PARAMS, {})}


def set_free_params(params: dict[str, Any]) -> None:
    """Store the parameters of the custom-portfolio analysis."""
    st.session_state[FREE_PARAMS] = dict(params)
