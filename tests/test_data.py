"""Tests for data cleaning, validation, alignment and caching."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cpb import config, data


def _panel() -> pd.DataFrame:
    dates = pd.bdate_range("2021-01-01", "2021-06-30")
    rng = np.random.default_rng(0)
    frame = pd.DataFrame(
        100 * np.cumprod(1 + rng.normal(0, 0.005, size=(len(dates), 2)), axis=0),
        index=dates,
        columns=["a", "b"],
    )
    return frame


def test_clean_prices_sorts_and_removes_duplicates() -> None:
    raw = _panel()
    shuffled = pd.concat([raw.iloc[::-1], raw.iloc[[3]]])
    cleaned, report = data.clean_prices(shuffled)
    assert cleaned.index.is_monotonic_increasing
    assert not cleaned.index.duplicated().any()
    assert report.duplicates_removed == 1


def test_clean_prices_drops_non_positive_and_fills_short_gaps() -> None:
    raw = _panel()
    raw.iloc[10, 0] = 0.0
    raw.iloc[11, 0] = -5.0
    cleaned, report = data.clean_prices(raw, max_ffill=5)
    assert report.non_positive_removed == 2
    assert (cleaned["a"] > 0).all()
    assert cleaned["a"].iloc[11] == pytest.approx(raw["a"].iloc[9])
    assert report.values_forward_filled["a"] == 2


def test_clean_prices_does_not_fill_long_gaps() -> None:
    raw = _panel()
    raw.iloc[20:30, 1] = np.nan  # 10 missing days > limit
    cleaned, _ = data.clean_prices(raw, max_ffill=5)
    assert cleaned["b"].iloc[20:30].isna().sum() == 5


def test_clean_prices_keeps_leading_nans() -> None:
    raw = _panel()
    raw.iloc[:15, 1] = np.nan  # instrument launched later
    cleaned, report = data.clean_prices(raw)
    assert cleaned["b"].iloc[:15].isna().all()
    assert report.values_forward_filled["b"] == 0


def test_clean_prices_flags_jumps() -> None:
    raw = _panel()
    raw.iloc[40:, 0] *= 1.4  # +40% in one day
    _, report = data.clean_prices(raw, jump_threshold=0.25)
    assert len(report.jumps) == 1
    jump = report.jumps[0]
    assert jump.asset_class == "a"
    assert jump.daily_return == pytest.approx(0.4, abs=0.02)
    assert report.has_warnings


def test_align_common_period_uses_latest_start() -> None:
    raw = _panel()
    raw.iloc[:15, 1] = np.nan
    report = data.ValidationReport()
    aligned = data.align_common_period(raw, report)
    assert aligned.index[0] == raw.index[15]
    assert not aligned.isna().any().any()


def test_align_common_period_rejects_empty_columns() -> None:
    raw = _panel()
    raw["c"] = np.nan
    with pytest.raises(ValueError):
        data.align_common_period(raw)


def test_full_month_window_trims_partial_months() -> None:
    dates = pd.bdate_range("2021-01-15", "2021-06-15")
    prices = pd.DataFrame({"a": np.linspace(100, 110, len(dates))}, index=dates)
    window = data.full_month_window(prices)
    assert window.index[0] == pd.Timestamp("2021-01-29")  # last business day of January
    assert window.index[-1] == pd.Timestamp("2021-05-31")  # June is incomplete


def test_full_month_window_keeps_complete_last_month() -> None:
    dates = pd.bdate_range("2021-01-29", "2021-06-30")
    prices = pd.DataFrame({"a": np.linspace(100, 110, len(dates))}, index=dates)
    window = data.full_month_window(prices)
    assert window.index[-1] == pd.Timestamp("2021-06-30")


def test_build_market_data_shapes(synthetic_market: data.MarketData) -> None:
    md = synthetic_market
    assert list(md.prices.columns) == list(config.ASSET_CLASSES)
    assert len(md.daily_returns) == len(md.prices) - 1
    assert len(md.monthly_returns) == len(md.monthly_prices) - 1
    assert not md.monthly_returns.isna().any().any()
    assert md.is_synthetic
    assert md.n_years > 10
    # monthly returns are consistent with compounded daily returns
    first_month = md.monthly_returns.index[0]
    daily = md.daily_returns.loc[:first_month]
    assert (1 + daily).prod().to_numpy() - 1 == pytest.approx(
        md.monthly_returns.iloc[0].to_numpy(), rel=1e-9
    )


def test_build_market_data_requires_all_classes() -> None:
    raw = data.generate_synthetic_prices().drop(columns=[config.GOLD])
    with pytest.raises(ValueError, match="mancanti"):
        data.build_market_data(raw, data.synthetic_metadata())


def test_save_and_load_roundtrip(tmp_path: Path) -> None:
    prices = data.generate_synthetic_prices(start="2020-01-01", end="2020-03-31")
    meta = data.synthetic_metadata()
    data.save_prices(prices, meta, tmp_path)
    loaded = data.load_prices(tmp_path)
    assert loaded is not None
    loaded_prices, loaded_meta = loaded
    pd.testing.assert_frame_equal(loaded_prices, prices, check_freq=False)
    assert loaded_meta.synthetic is True


def test_load_prices_missing_dir(tmp_path: Path) -> None:
    assert data.load_prices(tmp_path / "missing") is None


def test_load_raw_prices_falls_back_to_synthetic(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(config, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(config, "SAMPLE_DIR", tmp_path / "sample")
    prices, meta = data.load_raw_prices(allow_download=False, allow_synthetic=True)
    assert meta.synthetic
    assert not prices.empty
    with pytest.raises(RuntimeError):
        data.load_raw_prices(allow_download=False, allow_synthetic=False)


def test_committed_sample_is_real_and_valid() -> None:
    loaded = data.load_prices(config.SAMPLE_DIR)
    if loaded is None:
        pytest.skip("no committed sample")
    prices, meta = loaded
    assert meta.synthetic is False
    md = data.build_market_data(prices, meta)
    assert len(md.monthly_returns) >= 60
    assert (md.prices > 0).all().all()


def test_snapshot_signature_changes_when_files_change(tmp_path: Path) -> None:
    sample = tmp_path / "sample"
    sample.mkdir()
    assert data.snapshot_signature([sample, tmp_path / "missing"]) == ""
    (sample / "prices.parquet").write_bytes(b"v1")
    (sample / "notes.txt").write_text("ignored")
    first = data.snapshot_signature([sample])
    assert "prices.parquet" in first and "notes.txt" not in first
    (sample / "prices.parquet").write_bytes(b"version 2")
    assert data.snapshot_signature([sample]) != first
