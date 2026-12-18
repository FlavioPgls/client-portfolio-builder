# PLAN — Client Portfolio Builder

Piano di lavoro. Ogni fase si chiude con test verdi e un commit (Conventional Commits).

## Fase 0 — Verifica ambiente e piano
- [x] Verifica Python (3.12.14 via uv), pip/uv, git, connettività (PyPI e Yahoo Finance raggiungibili)
- [x] Verifica a runtime dei 6 ticker candidati su Yahoo Finance (tutti restituiscono dati)
- [x] `PLAN.md`, `DECISIONS.md`, ambiente virtuale `.venv`, repository git

## Fase 1 — Scaffold
- [x] Struttura cartelle (`src/cpb`, `pages`, `scripts`, `tests`, `data`, `docs`)
- [x] `requirements.txt`, `requirements-dev.txt`, `runtime.txt`, `pyproject.toml` (config ruff/pytest)
- [x] `.gitignore`, `.streamlit/config.toml`, CI GitHub Actions, LICENSE (MIT)
- [x] Moduli con docstring

## Fase 2 — Dati
- [x] `config.py`: universo ETF, pesi modello, profili, parametri
- [x] `data.py`: download, cache parquet + metadati, validazione, allineamento, rendimenti
- [x] `scripts/refresh_data.py`, campione reale in `data/sample/`
- [x] Verifica qualità dei dati (salti anomali, NaN, dividendi degli ETF a distribuzione)

## Fase 3 — Moduli di calcolo con test
- [x] `formatting.py` + test
- [x] `metrics.py` + test (valori calcolati a mano)
- [x] `profiling.py` + test (mappatura e vincoli prudenziali)
- [x] `portfolio.py` + test (somma pesi, limiti profilo, TER medio)
- [x] `backtest.py` + test (ribilanciamento, costi, PAC)
- [x] `montecarlo.py` + test (riproducibilità, probabilità, bisezione)
- [x] Copertura moduli di calcolo >= 80%

## Fase 4 — UI
- [x] Tema, componenti comuni (banner, disclaimer, gestione stato)
- [x] `charts.py` (Plotly, stile coerente, formattazione italiana)
- [x] Home + 6 pagine

## Fase 5 — Report PDF
- [x] `report.py` (fpdf2 + grafici matplotlib)
- [x] Pagina di download, `scripts/make_sample_report.py`, `docs/sample_report.pdf`

## Fase 6 — QA end-to-end
- [x] Test AppTest del flusso completo
- [x] Avvio headless, controllo log
- [x] Casi limite: pesi non validi, orizzonte brevissimo, obiettivo irraggiungibile, dati mancanti, PAC zero
- [x] Screenshot in `docs/screenshots/` (Playwright con Chrome installato, `scripts/take_screenshots.py`)

## Fase 7 — STRETCH
- [x] Stress test parametrici (+ episodi storici reali)
- [x] Frontiera efficiente (long-only, min/max per classe)
- [x] Confronto tra due profili
- [x] Scenari di mercato nel Monte Carlo
- [x] Salvataggio/caricamento configurazione JSON

## Fase 8 — Documentazione finale
- [x] README, DEPLOY, `docs/linkedin_post.md`
- [x] Pulizia (file inutili, segreti, percorsi assoluti)
- [x] Installazione in ambiente pulito (`pip install -r requirements-dev.txt`), ultimo `ruff` e `pytest`
- [x] Verifica dei link diretti alle pagine su server appena avviato (Playwright)

## Fase 9 — Estensioni (idee per il futuro)
- [x] Fonti per la storia lunga verificate (Yahoo, BCE, OCSE/FRED); start effettivo agosto 2000
- [x] Ribilanciamento a bande di tolleranza + confronto tra regole
- [x] Imposte italiane semplificate (26% / 12,5%, costo medio, zainetto, bollo) nel backtest e nel Monte Carlo
- [x] Fase di decumulo con prelievo sostenibile esatto
- [x] Storia estesa mensile con proxy e misure di qualità della ricostruzione
- [x] Pagine, report PDF, metodologia, README, LinkedIn aggiornati; nuovi test e screenshot

## Fase 10 — Costruttore di portafogli liberi (fase 1: azioni, ETF, ETC)
- [x] Motore generico: TER e regole fiscali per strumento, imposte su dividendi e cedole all'incasso
- [x] Ricerca Yahoo, download con conversione in euro, rendimenti da dividendo
- [x] Verifica di coerenza con il profilo e confronto con il portafoglio modello sullo stesso periodo
- [x] Pagina "Costruisci il portafoglio" (ricerca, ticker, partenza dal modello, tabella modificabile)
- [x] Test unitari e AppTest con download simulati; verifica nel browser con dati reali
- [x] Fase 2: singole obbligazioni valutate dalla curva BCE (Svensson + spread paese), verificate contro un ETF sui BTP
- [x] Portafoglio libero nel Monte Carlo (minimo 5 anni di storia) e nel report PDF dedicato
- [x] Scheda "Portafoglio libero" nella pagina Metodologia; curva BCE nello script di aggiornamento
- [x] Screenshot della pagina nel README; report di esempio del portafoglio libero in `docs/`
- [x] ISIN e TER dei 6 ETF verificati sulle pagine degli emittenti (17/12/2026)
- [x] Aggiornamento mensile automatico dei dati (GitHub Actions) e ricarica dei dati nell'app senza riavvio
- [x] Obbligazioni più realistiche: spread del paese per scadenza e giornaliero (curva AAA BCE), prezzo secco e rateo ACT/ACT, prima cedola ridotta, cedole trimestrali, rendimento netto; verifica con due ETF sui BTP (`scripts/validate_bonds.py`)
