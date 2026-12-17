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


def _scroll_to_top(page: Page, text: str, margin: int = 90) -> None:
    """Scroll so that the first element with ``text`` sits near the top of the viewport."""
    page.get_by_text(text, exact=True).first.evaluate("e => e.scrollIntoView({block: 'start'})")
    page.mouse.wheel(0, -margin)
    page.wait_for_timeout(800)


def _builder_shots(page: Page, base: str) -> None:
    """Free portfolio: model ETFs plus a stock and a BTP, analysed with taxes."""
    page.goto(f"{base}/Costruisci_Portafoglio?profilo=Bilanciato")
    _wait(page)
    page.get_by_role("tab", name="Parti dal portafoglio modello").click()
    page.get_by_role("button", name="Carica il portafoglio modello").click()
    _wait(page, 2000)
    page.get_by_role("tab", name="Inserisci il ticker").click()
    page.get_by_label("Ticker Yahoo Finance").fill("ENI.MI")
    page.get_by_role("button", name="Aggiungi", exact=True).first.click()
    _wait(page, 4000)
    page.get_by_role("tab", name="Obbligazione singola").click()
    page.get_by_role("button", name="Aggiungi l'obbligazione").click()
    _wait(page, 3000)
    page.get_by_role("button", name="Pesi uguali").click()
    _wait(page, 2000)
    _scroll_to_text(page, "1. Scegli gli strumenti")
    _shot(page, "11_costruisci_portafoglio")

    page.get_by_text("Imposte italiane semplificate").first.click()
    page.get_by_role("button", name="Analizza il portafoglio").click()
    _wait(page, 3000)
    page.get_by_text("Risultati", exact=True).first.wait_for(timeout=180_000)
    page.wait_for_timeout(3000)
    _scroll_to_top(page, "Risultati")
    _shot(page, "12_costruisci_risultati")

    _scroll_to_top(page, "Strumenti e trattamento fiscale")
    _shot(page, "13_costruisci_obbligazioni")


def main() -> int:
    """Open the app, walk through the main pages and save PNG screenshots."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://localhost:8501")
    parser.add_argument("--channel", default=None, help="es. 'chrome' per usare Chrome installato")
    parser.add_argument(
        "--only-builder", action="store_true", help="solo la pagina 'Costruisci il portafoglio'"
    )
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    base = args.base_url.rstrip("/")

    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel=args.channel, headless=True)
        page = browser.new_page(viewport={"width": 1440, "height": 900}, device_scale_factor=2)
        if args.only_builder:
            _builder_shots(page, base)
            browser.close()
            return 0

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

        # extended history (from 2000) and comparison of rebalancing rules
        page.set_viewport_size({"width": 1440, "height": 900})
        page.goto(f"{base}/Backtest?profilo=Bilanciato")
        _wait(page, 3000)
        page.get_by_text("Storia estesa (dal 2000, mensile)").click()
        _wait(page, 4000)
        page.get_by_role("tab", name="Regole di ribilanciamento").click()
        page.wait_for_timeout(5000)
        _scroll_to_text(page, "Peggior fase del portafoglio")
        _shot(page, "09_storia_estesa_ribilanciamento")

        # decumulation phase with taxes
        page.get_by_role("link", name="Obiettivi e Monte Carlo").first.click()
        _wait(page, 3000)
        sliders = page.get_by_role("slider")
        for i in range(sliders.count()):
            if "prelievo" in (sliders.nth(i).get_attribute("aria-label") or "").lower():
                sliders.nth(i).focus()
                for _ in range(20):
                    page.keyboard.press("ArrowRight")
        page.get_by_label("Prelievo mensile (€ di oggi, netto)").fill("700")
        page.get_by_text("Imposte e bollo (stima)").click()
        page.get_by_role("button", name="Esegui la simulazione").click()
        _wait(page, 5000)
        page.get_by_text("Fase di prelievo", exact=True).first.scroll_into_view_if_needed()
        page.wait_for_timeout(800)
        page.mouse.wheel(0, -120)
        page.wait_for_timeout(600)
        _shot(page, "10_decumulo")

        _builder_shots(page, base)
        browser.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
