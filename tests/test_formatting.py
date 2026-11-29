"""Tests for Italian formatting helpers."""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import pytest

from cpb import formatting as f


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (1234.56, "1.234,56 €"),
        (0, "0,00 €"),
        (-1234.5, "-1.234,50 €"),
        (1_000_000, "1.000.000,00 €"),
        (0.004, "0,00 €"),
        (-0.004, "0,00 €"),  # no negative zero
    ],
)
def test_fmt_eur(value: float, expected: str) -> None:
    assert f.fmt_eur(value) == expected


def test_fmt_eur_decimals_and_sign() -> None:
    assert f.fmt_eur(1234.56, decimals=0) == "1.235 €"
    assert f.fmt_eur(250, decimals=0, sign=True) == "+250 €"


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (0.123, "12,3%"),
        (0.0, "0,0%"),
        (-0.0567, "-5,7%"),
        (1.5, "150,0%"),
        (12.345, "1.234,5%"),
    ],
)
def test_fmt_pct(value: float, expected: str) -> None:
    assert f.fmt_pct(value) == expected


def test_fmt_pct_sign_and_decimals() -> None:
    assert f.fmt_pct(0.05, sign=True) == "+5,0%"
    assert f.fmt_pct(0.12345, decimals=2) == "12,35%"


def test_fmt_pp() -> None:
    assert f.fmt_pp(-0.015) == "-1,5 pp"
    assert f.fmt_pp(0.02) == "+2,0 pp"


def test_fmt_num() -> None:
    assert f.fmt_num(1234567.891, 1) == "1.234.567,9"
    assert f.fmt_num(-3.14159, 3) == "-3,142"


def test_fmt_eur_compact() -> None:
    assert f.fmt_eur_compact(1_234_567) == "1,2 mln €"
    assert f.fmt_eur_compact(85_000) == "85 mila €"
    assert f.fmt_eur_compact(950) == "950 €"


@pytest.mark.parametrize("missing", [None, float("nan"), float("inf"), np.nan])
def test_missing_values(missing: float | None) -> None:
    assert f.fmt_eur(missing) == f.DASH
    assert f.fmt_pct(missing) == f.DASH
    assert f.fmt_num(missing) == f.DASH
    assert f.fmt_eur_compact(missing) == f.DASH
    assert f.fmt_pp(missing) == f.DASH
    assert f.fmt_years(missing) == f.DASH


def test_fmt_date() -> None:
    assert f.fmt_date(date(2024, 3, 5)) == "05/03/2024"
    assert f.fmt_date(pd.Timestamp("2014-11-28")) == "28/11/2014"
    assert f.fmt_date("2020-12-31") == "31/12/2020"
    assert f.fmt_date(None) == f.DASH
    assert f.fmt_date(pd.NaT) == f.DASH


def test_fmt_years() -> None:
    assert f.fmt_years(11.92) == "11,9 anni"
    assert f.fmt_years(1.0) == "1,0 anno"
