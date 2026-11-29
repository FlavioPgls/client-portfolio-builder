"""Capture app screenshots for the README with Playwright (optional dev tool).

Usage (with the app running on http://localhost:8501)::

    pip install playwright
    python -m playwright install chromium      # or use an installed Chrome: --channel chrome
    python scripts/take_screenshots.py [--base-url http://localhost:8501] [--channel chrome]

Screenshots are written to docs/screenshots/.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from playwright.sync_api import Page, sync_playwright

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "screenshots"

# Answers of the fictitious sample client (one label per question, in order).
ANSWERS = (
    "30-45 anni",
    "5-10 anni",
    "Crescita moderata del capitale",
    "Mantengo l'investimento",
    "Buona (fondi, ETF, obbligazioni)",
    "25-50%",
    "Stabile",
    "Poco probabile (meno del 20%)",
)


def _wait(page: Page, ms: int = 2500) -> None:
    page.wait_for_load_state("networkidle")
    page.wait_for_selector("[data-testid='stMain']", timeout=30_000)
    page.wait_for_timeout(ms)


def _shot(page: Page, name: str, full_page: bool = False) -> None:
    path = OUT / f"{name}.png"
    page.screenshot(path=str(path), full_page=full_page)
    print(f"salvato {path.relative_to(ROOT)}")


def _scroll_to_text(page: Page, text: str) -> None:
    page.get_by_text(text, exact=False).first.scroll_into_view_if_needed()
    page.wait_for_timeout(800)


def main() -> int:
    """Open the app, walk through the main pages and save PNG screenshots."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://localhost:8501")
    parser.add_argument("--channel", default=None, help="es. 'chrome' per usare Chrome installato")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    base = args.base_url.rstrip("/")

    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel=args.channel, headless=True)
        page = browser.new_page(viewport={"width": 1440, "height": 900}, device_scale_factor=2)

        page.goto(base)
        _wait(page)
        _shot(page, "01_home")

        page.goto(f"{base}/Profilazione")
        _wait(page)
        for label in ANSWERS:
            page.get_by_text(label, exact=True).first.click()
            page.wait_for_timeout(150)
        page.get_by_role("button", name="Calcola il profilo").click()
        _wait(page, 2000)
        _scroll_to_text(page, "Risultato")
        _shot(page, "02_profilazione")

        page.get_by_text("Vai al portafoglio proposto").click()
        _wait(page)
        _shot(page, "03_portafoglio")

        page.get_by_role("link", name="Backtest").first.click()
        _wait(page, 3500)
        _scroll_to_text(page, "Peggior fase del portafoglio")
        _shot(page, "04_backtest")

        page.get_by_role("link", name="Obiettivi e Monte Carlo").first.click()
        _wait(page, 4000)
        _scroll_to_text(page, "In parole semplici")
        _shot(page, "05_obiettivi_montecarlo")
        _scroll_to_text(page, "Evoluzione del patrimonio")
        page.mouse.wheel(0, 250)
        page.wait_for_timeout(800)
        _shot(page, "06_fan_chart")

        page.get_by_role("link", name="Analisi avanzate").first.click()
        _wait(page, 3000)
        page.get_by_role("tab", name="Frontiera efficiente").click()
        page.wait_for_timeout(2500)
        _scroll_to_text(page, "Frontiera efficiente su dati storici")
        _shot(page, "07_frontiera_efficiente")

        page.set_viewport_size({"width": 390, "height": 844})
        page.goto(f"{base}/Backtest?profilo=Bilanciato")
        _wait(page, 3500)
        _shot(page, "08_mobile_backtest")

        browser.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
