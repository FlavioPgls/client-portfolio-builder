"""Tests for the extended monthly history (proxies spliced with the ETFs)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cpb import config, history
from cpb import portfolio as pf
from cpb.backtest import BacktestConfig, run_backtest
from cpb.data import generate_synthetic_prices, load_prices, synthetic_metadata


def _sources(start: str = "2000-01-31", end: str = "2024-12-31") -> pd.DataFrame:
    idx = pd.date_range(start, end, freq="ME")
    n = len(idx)
    rng = np.random.default_rng(3)
    grow = lambda mu, sd: 100 * np.cumprod(1 + rng.normal(mu, sd, n))  # noqa: E731
    frame = pd.DataFrame(
        {
            "VFINX": grow(0.006, 0.04),
            "VTMGX": grow(0.005, 0.045),
            "VEIEX": grow(0.007, 0.06),
            "GC=F": grow(0.006, 0.05),
            "IBCX.DE": grow(0.002, 0.01),
            "govt_curve_10y": 3 + np.cumsum(rng.normal(0, 0.1, n)),
            "govt_10y": 3.2 + np.cumsum(rng.normal(0, 0.1, n)),
            "usd_per_eur": 1.1 + np.cumsum(rng.normal(0, 0.01, n)),
            "rate_3m": np.full(n, 2.4),
        },
        index=idx,
    )
    frame.loc[:"2007-12-31", "IBCX.DE"] = np.nan  # available from 2008 only
    frame.loc[:"2004-08-31", "govt_curve_10y"] = np.nan  # curve from 2004
    return frame


def test_usd_to_eur_conversion() -> None:
    idx = pd.date_range("2020-01-31", periods=3, freq="ME")
    r_usd = pd.Series([np.nan, 0.10, 0.0], index=idx)
    fx = pd.Series([1.0, 1.1, 1.1], index=idx)  # euro strengthens 10% in February
    r_eur = history._usd_to_eur(r_usd, fx)
    assert r_eur.iloc[1] == pytest.approx(1.10 / 1.1 - 1.0)  # +10% in USD, 0% in EUR
    assert r_eur.iloc[2] == pytest.approx(0.0)


def test_yield_based_returns_hand_computed() -> None:
    idx = pd.date_range("2020-01-31", periods=3, freq="ME")
    y = pd.Series([2.0, 2.5, 2.5], index=idx)  # percent
    r = history.yield_based_returns(y, duration=7.0, spread=0.01)
    assert r.iloc[1] == pytest.approx((0.02 + 0.01) / 12 - 7 * 0.005)
    assert r.iloc[2] == pytest.approx((0.025 + 0.01) / 12)


def test_proxy_returns_columns_and_cash() -> None:
    r = history.proxy_returns(_sources())
    assert list(r.columns) == list(config.ASSET_CLASSES)
    assert r[config.CASH].dropna().iloc[-1] == pytest.approx(0.024 / 12)
    # corporate bonds use the real ETF from 2008, the yield model before
    src = _sources()
    ibcx = src["IBCX.DE"].pct_change(fill_method=None)
    assert r.loc["2010-05-31", config.BOND_CORP] == pytest.approx(ibcx.loc["2010-05-31"])
    assert not np.isnan(r.loc["2003-05-31", config.BOND_CORP])


def test_splice_uses_etf_from_first_full_month() -> None:
    idx = pd.date_range("2005-01-31", "2012-12-31", freq="ME")
    proxies = pd.DataFrame({c: 0.01 for c in config.ASSET_CLASSES}, index=idx)
    etf = pd.Series(0.02, index=idx[idx >= "2009-10-31"])
    etfs = pd.DataFrame({config.EQ_GLOBAL: etf})
    combined, infos = history.splice_returns(proxies, etfs)
    assert combined.loc["2009-09-30", config.EQ_GLOBAL] == 0.01
    assert combined.loc["2009-10-31", config.EQ_GLOBAL] == 0.02
    info = {i.asset_class: i for i in infos}
    assert info[config.EQ_GLOBAL].etf_from == "10/2009"
    assert info[config.EQ_GLOBAL].overlap_months == len(etf)
    assert info[config.EQ_EM].etf_from == "—"


def test_build_extended_market_data() -> None:
    raw = generate_synthetic_prices(start="2009-01-02", end="2024-12-31")
    md = history.build_extended_market_data(raw, synthetic_metadata(), _sources(), {})
    assert md.frequency == "M"
    assert md.is_extended
    assert md.prices.index[0] == pd.Timestamp("2000-01-31")  # base month
    assert len(md.monthly_returns) == len(md.prices) - 1
    assert (md.prices.iloc[0] == 100.0).all()
    np.testing.assert_allclose(
        (1 + md.monthly_returns).prod().to_numpy(), (md.prices.iloc[-1] / 100).to_numpy()
    )
    info = history.extended_info(md)
    assert info is not None and len(info.splices) == 6
    assert set(info.table().columns) >= {"Classe di attivo", "Correlazione mensile"}
    # the backtest engine runs on monthly prices (every row is a month end)
    res = run_backtest(md.prices, BacktestConfig(weights=pf.model_weights("Bilanciato")))
    assert len(res.monthly_returns) == len(md.monthly_returns)


def test_save_and_load_proxies(tmp_path: Path) -> None:
    frame = _sources()
    history.save_proxies(frame, tmp_path)
    loaded = history.load_proxies(tmp_path)
    assert loaded is not None
    pd.testing.assert_frame_equal(loaded[0], frame, check_freq=False)
    assert history.load_proxies(tmp_path / "missing") is None


def test_committed_proxies_build_extended_history() -> None:
    loaded = history.load_proxies(config.SAMPLE_DIR)
    prices = load_prices(config.SAMPLE_DIR)
    if loaded is None or prices is None:
        pytest.skip("no committed proxies")
    md = history.build_extended_market_data(prices[0], prices[1], *loaded)
    assert md.start <= pd.Timestamp("2000-12-31")
    assert len(md.monthly_returns) >= 290
    info = history.extended_info(md)
    assert info is not None
    for splice in info.splices:
        assert splice.correlation > 0.85, splice.asset_class


def test_fetch_ecb_takes_last_observation_of_each_month(monkeypatch: pytest.MonkeyPatch) -> None:
    daily = pd.DataFrame(
        {
            "TIME_PERIOD": ["2020-01-30", "2020-01-31", "2020-02-27", "2020-02-28"],
            "OBS_VALUE": [1.0, 1.1, 2.0, 2.2],
        }
    )
    monkeypatch.setattr(history, "_read_csv_url", lambda url, timeout: daily)
    s = history.fetch_ecb("YC/whatever")
    assert list(s.index) == [pd.Timestamp("2020-01-31"), pd.Timestamp("2020-02-29")]
    assert s.tolist() == [1.1, 2.2]
    monthly = pd.DataFrame({"TIME_PERIOD": ["2020-01", "2020-02"], "OBS_VALUE": [3.0, "NaN"]})
    monkeypatch.setattr(history, "_read_csv_url", lambda url, timeout: monthly)
    assert history.fetch_ecb("FM/whatever").tolist() == [3.0]


def test_fetch_fred_parses_month_end(monkeypatch: pytest.MonkeyPatch) -> None:
    frame = pd.DataFrame({"observation_date": ["2020-01-01", "2020-02-01"], "X": [2.5, "."]})
    monkeypatch.setattr(history, "_read_csv_url", lambda url, timeout: frame)
    s = history.fetch_fred("X")
    assert list(s.index) == [pd.Timestamp("2020-01-31")]
    assert s.iloc[0] == 2.5


def test_load_extended_market_data_sources(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from cpb import data

    monkeypatch.setattr(config, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(config, "SAMPLE_DIR", tmp_path / "sample")
    # no ETF data at all: the extended history is not offered
    assert history.load_extended_market_data() is None
    data.save_prices(
        generate_synthetic_prices(start="2009-01-02", end="2024-12-31"),
        synthetic_metadata(),
        tmp_path / "sample",
    )
    monkeypatch.setattr(data, "load_raw_prices", _real_like_loader(tmp_path / "sample"))
    assert history.load_extended_market_data(allow_download=False) is None  # no proxies
    history.save_proxies(_sources(), tmp_path / "sample")
    md = history.load_extended_market_data()
    assert md is not None and md.is_extended


def _real_like_loader(directory: Path):  # type: ignore[no-untyped-def]
    def loader(allow_download: bool = False, allow_synthetic: bool = True):  # type: ignore[no-untyped-def]
        loaded = load_prices(directory)
        assert loaded is not None
        return loaded

    return loader
