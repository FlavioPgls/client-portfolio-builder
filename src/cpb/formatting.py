"""Italian-style formatting of numbers, currencies, percentages and dates.

Implemented without ``locale`` so that output is identical on every machine
(Streamlit Community Cloud containers do not ship the ``it_IT`` locale).

Examples:
    >>> fmt_eur(1234.56)
    '1.234,56 €'
    >>> fmt_pct(0.123)
    '12,3%'
"""

from __future__ import annotations

import math
from datetime import date, datetime

import pandas as pd

DASH = "—"


def _swap_separators(text: str) -> str:
    """Turn '1,234.56' (en) into '1.234,56' (it)."""
    return text.replace(",", "\x00").replace(".", ",").replace("\x00", ".")


def _is_missing(value: float | None) -> bool:
    return value is None or (isinstance(value, float) and not math.isfinite(value))


def fmt_num(value: float | None, decimals: int = 2, sign: bool = False) -> str:
    """Format a number with '.' as thousands separator and ',' as decimal separator."""
    if _is_missing(value):
        return DASH
    assert value is not None
    rounded = round(float(value), decimals)
    if rounded == 0:
        rounded = 0.0  # avoid "-0,00"
    spec = f"{'+' if sign else ''},.{decimals}f"
    return _swap_separators(format(rounded, spec))


def fmt_eur(value: float | None, decimals: int = 2, sign: bool = False) -> str:
    """Format an amount in euro, e.g. ``1.234,56 €``."""
    if _is_missing(value):
        return DASH
    return f"{fmt_num(value, decimals, sign)} €"


def fmt_eur_compact(value: float | None) -> str:
    """Compact euro amount for axis labels and KPIs, e.g. ``1,2 mln €`` or ``850 mila €``."""
    if _is_missing(value):
        return DASH
    assert value is not None
    magnitude = abs(value)
    if magnitude >= 1_000_000:
        return f"{fmt_num(value / 1_000_000, 1)} mln €"
    if magnitude >= 10_000:
        return f"{fmt_num(value / 1_000, 0)} mila €"
    return fmt_eur(value, 0)


def fmt_pct(value: float | None, decimals: int = 1, sign: bool = False) -> str:
    """Format a decimal fraction as a percentage, e.g. ``0.123 -> 12,3%``."""
    if _is_missing(value):
        return DASH
    assert value is not None
    return f"{fmt_num(value * 100, decimals, sign)}%"


def fmt_pp(value: float | None, decimals: int = 1) -> str:
    """Format a difference of percentages in percentage points, e.g. ``-1,5 pp``."""
    if _is_missing(value):
        return DASH
    assert value is not None
    return f"{fmt_num(value * 100, decimals, sign=True)} pp"


def fmt_date(value: date | datetime | pd.Timestamp | str | None) -> str:
    """Format a date as ``gg/mm/aaaa``."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return DASH
    ts = pd.Timestamp(value)
    if pd.isna(ts):
        return DASH
    return ts.strftime("%d/%m/%Y")


def fmt_years(value: float | None, decimals: int = 1) -> str:
    """Format a duration in years, e.g. ``11,9 anni``."""
    if _is_missing(value):
        return DASH
    assert value is not None
    unit = "anno" if round(value, decimals) == 1 else "anni"
    return f"{fmt_num(value, decimals)} {unit}"


# Plotly layout separators: decimal ',' and thousands '.'
PLOTLY_SEPARATORS = ",."
