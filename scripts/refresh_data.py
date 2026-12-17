"""Download real market data and refresh the local cache.

Usage::

    python scripts/refresh_data.py            # update data/cache and data/sample
    python scripts/refresh_data.py --no-sample  # update only data/cache (git-ignored)

``data/sample`` is the committed snapshot used by the deployed app (Streamlit Community
Cloud has no persistent cache), so refresh it before publishing and commit the result.
The GitHub Actions workflow ``.github/workflows/refresh-data.yml`` does this every month.

Exit codes: 0 when the ETF prices were refreshed (the ECB curve and the extended-history
sources may still have failed: the previous snapshot is kept and a warning is printed),
1 when the ETF prices could not be downloaded (nothing is saved).
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from datetime import UTC, datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd

from cpb import bonds, config, history
from cpb.data import (
    DataMetadata,
    MarketData,
    build_market_data,
    download_dividends,
    download_prices,
    save_prices,
)

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logging.getLogger("yfinance").setLevel(logging.ERROR)
log = logging.getLogger("refresh_data")


def _dividend_notes(prices: pd.DataFrame, tickers: dict[str, str]) -> list[str]:
    """Document how far back the distribution history of distributing ETFs goes."""
    distributing = {
        k: t for k, t in tickers.items() if config.INSTRUMENTS[k].distribution == "Distribuzione"
    }
    notes: list[str] = []
    dividends = download_dividends(distributing)
    common_start = max(prices[c].first_valid_index() for c in prices.columns)
    for key, ticker in distributing.items():
        div = dividends.get(key)
        if div is None or div.empty:
            notes.append(
                f"{ticker}: nessuna distribuzione registrata da Yahoo; il prezzo rettificato "
                "potrebbe sottostimare il rendimento totale."
            )
            continue
        first_div = div.index.min()
        msg = (
            f"{ticker}: {len(div)} distribuzioni registrate dal "
            f"{first_div:%d/%m/%Y} al {div.index.max():%d/%m/%Y}"
        )
        if first_div > common_start + pd.Timedelta(days=400):
            msg += (
                " — ATTENZIONE: lo storico delle distribuzioni inizia dopo il periodo comune, "
                "il rendimento totale dei primi anni potrebbe essere sottostimato."
            )
        notes.append(msg)
    return notes


def main() -> int:
    """Download, validate and persist the dataset; return a process exit code."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-sample", action="store_true", help="non aggiornare data/sample")
    args = parser.parse_args()

    tickers = {k: i.ticker for k, i in config.INSTRUMENTS.items()}
    log.info("Download di %d strumenti da Yahoo Finance...", len(tickers))
    prices, errors = download_prices(tickers)
    if errors:
        for key, err in errors.items():
            log.error("%s (%s): %s", config.ASSET_CLASS_LABELS[key], tickers[key], err)
        log.error(
            "Download incompleto: cache NON aggiornata. Verifica la connessione o sostituisci "
            "il ticker in src/cpb/config.py (e registra la scelta in DECISIONS.md)."
        )
        return 1

    meta = DataMetadata(
        source="Yahoo Finance (yfinance)",
        synthetic=False,
        updated_at=datetime.now(UTC).isoformat(timespec="seconds"),
        tickers=tickers,
    )
    meta.notes = _dividend_notes(prices, tickers)

    market = build_market_data(prices, meta)  # raises if data are unusable
    report = market.validation
    meta.notes += report.messages
    for jump in report.jumps:
        meta.notes.append(
            f"Salto anomalo: {config.ASSET_CLASS_SHORT[jump.asset_class]} il "
            f"{jump.date:%d/%m/%Y} ({jump.daily_return:+.1%})"
        )

    save_prices(prices, meta, config.CACHE_DIR)
    if not args.no_sample:
        save_prices(prices, meta, config.SAMPLE_DIR)

    print("\nRiepilogo dati")
    print("-" * 72)
    for key in config.ASSET_CLASSES:
        series = prices[key].dropna()
        print(
            f"{tickers[key]:<9} {config.ASSET_CLASS_LABELS[key]:<34} "
            f"{series.index[0]:%d/%m/%Y} → {series.index[-1]:%d/%m/%Y} ({len(series)} gg)"
        )
    print("-" * 72)
    print(f"Periodo comune dal {market.common_start:%d/%m/%Y}")
    print(
        f"Finestra di analisi (mesi completi): {market.start:%d/%m/%Y} → {market.end:%d/%m/%Y} "
        f"({market.n_years:.1f} anni, {len(market.monthly_returns)} mesi)"
    )
    print(f"Valori riempiti in avanti: {report.values_forward_filled}")
    print(f"Righe scartate nell'allineamento: {report.rows_dropped_in_alignment}")
    print(f"Salti > {config.JUMP_THRESHOLD:.0%}: {len(report.jumps)}")
    for note in meta.notes:
        print(f"  • {note}")

    stale = []
    if not _refresh_extended_history(prices, meta, sample=not args.no_sample):
        stale.append("storia estesa dal 2000 (fonti proxy)")
    if not _refresh_yield_curve(sample=not args.no_sample):
        stale.append("curva dei rendimenti BCE")
    _github_report(market, stale)
    return 0


def _github_report(market: MarketData, stale: list[str]) -> None:
    """When running in GitHub Actions, add warnings and a short job summary."""
    if not os.environ.get("GITHUB_ACTIONS"):
        return
    for item in stale:
        print(f"::warning title=Dati non aggiornati::{item}: resta in uso l'istantanea precedente")
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if not summary:
        return
    lines = [
        "### Aggiornamento dei dati di mercato",
        "",
        f"- Prezzi dei 6 ETF: finestra di analisi {market.start:%d/%m/%Y} – "
        f"{market.end:%d/%m/%Y} ({len(market.monthly_returns)} mesi)",
    ]
    lines += [f"- **Non aggiornato:** {item} (resta l'istantanea precedente)" for item in stale]
    with open(summary, "a", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


def _refresh_yield_curve(sample: bool) -> bool:
    """Download the ECB yield curve and country yields used to value single bonds."""
    log.info("Download della curva dei rendimenti BCE (parametri di Svensson)...")
    try:
        curve = bonds.download_curve()
    except bonds.DownloadError as exc:
        log.error("Curva BCE NON aggiornata (%s): resta in uso l'istantanea salvata.", exc)
        return False
    bonds.save_curve(curve, config.CACHE_DIR)
    if sample:
        bonds.save_curve(curve, config.SAMPLE_DIR)
    print(
        f"\nCurva BCE: {len(curve.params)} giorni dal {curve.start:%d/%m/%Y} al "
        f"{curve.end:%d/%m/%Y}; rendimenti a 10 anni di "
        f"{', '.join(curve.country_10y.columns)} fino a {curve.country_10y.index[-1]:%m/%Y}"
    )
    return True


def _refresh_extended_history(prices: pd.DataFrame, meta: DataMetadata, sample: bool) -> bool:
    """Download index proxies (Yahoo, ECB, OECD/FRED) for the history from 2000."""
    log.info("Download delle fonti per la storia estesa (indici e proxy)...")
    sources, errors = history.download_proxy_sources()
    if errors:
        for key, err in errors.items():
            log.error("Proxy %s: %s", key, err)
        log.error("Storia estesa NON aggiornata: restano in uso le fonti salvate in precedenza.")
        return False
    extended = history.build_extended_market_data(prices, meta, sources)
    history.save_proxies(sources, config.CACHE_DIR)
    if sample:
        history.save_proxies(sources, config.SAMPLE_DIR)
    info = history.extended_info(extended)
    assert info is not None
    print("\nStoria estesa (mensile)")
    print("-" * 72)
    print(
        f"Dal {extended.start:%d/%m/%Y} al {extended.end:%d/%m/%Y} "
        f"({len(extended.monthly_returns)} mesi)"
    )
    for s in info.splices:
        print(
            f"{config.ASSET_CLASS_SHORT[s.asset_class]:<14} ETF dal {s.etf_from:<8} "
            f"correlazione {s.correlation:.2f}  tracking error {s.tracking_error:.1%}  "
            f"differenza annua {s.return_gap:+.1%}"
        )
    return True


if __name__ == "__main__":
    raise SystemExit(main())
