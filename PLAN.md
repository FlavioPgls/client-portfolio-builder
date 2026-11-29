# PLAN — Client Portfolio Builder

Piano di lavoro. Ogni fase si chiude con test verdi e un commit (Conventional Commits).

## Fase 0 — Verifica ambiente e piano
- [x] Verifica Python (3.12.14 via uv), pip/uv, git, connettività (PyPI e Yahoo Finance raggiungibili)
- [x] Verifica a runtime dei 6 ticker candidati su Yahoo Finance (tutti restituiscono dati)
- [x] `PLAN.md`, `DECISIONS.md`, ambiente virtuale `.venv`, repository git

## Fase 1 — Scaffold
- [ ] Struttura cartelle (`src/cpb`, `pages`, `scripts`, `tests`, `data`, `docs`)
- [ ] `requirements.txt`, `requirements-dev.txt`, `runtime.txt`, `pyproject.toml` (config ruff/pytest)
- [ ] `.gitignore`, `.streamlit/config.toml`, CI GitHub Actions, LICENSE (MIT)
- [ ] Moduli con docstring

## Fase 2 — Dati
- [ ] `config.py`: universo ETF, pesi modello, profili, parametri
- [ ] `data.py`: download, cache parquet + metadati, validazione, allineamento, rendimenti
- [ ] `scripts/refresh_data.py`, campione reale in `data/sample/`
- [ ] Verifica qualità dei dati (salti anomali, NaN, dividendi degli ETF a distribuzione)

## Fase 3 — Moduli di calcolo con test
- [ ] `formatting.py` + test
- [ ] `metrics.py` + test (valori calcolati a mano)
- [ ] `profiling.py` + test (mappatura e vincoli prudenziali)
- [ ] `portfolio.py` + test (somma pesi, limiti profilo, TER medio)
- [ ] `backtest.py` + test (ribilanciamento, costi, PAC)
- [ ] `montecarlo.py` + test (riproducibilità, probabilità, bisezione)
- [ ] Copertura moduli di calcolo >= 80%

## Fase 4 — UI
- [ ] Tema, componenti comuni (banner, disclaimer, gestione stato)
- [ ] `charts.py` (Plotly, stile coerente, formattazione italiana)
- [ ] Home + 6 pagine

## Fase 5 — Report PDF
- [ ] `report.py` (fpdf2 + grafici matplotlib)
- [ ] Pagina di download, `scripts/make_sample_report.py`, `docs/sample_report.pdf`

## Fase 6 — QA end-to-end
- [ ] Test AppTest del flusso completo
- [ ] Avvio headless, controllo log
- [ ] Casi limite: pesi non validi, orizzonte brevissimo, obiettivo irraggiungibile, dati mancanti, PAC zero
- [ ] Screenshot in `docs/screenshots/`

## Fase 7 — STRETCH
- [ ] Stress test parametrici
- [ ] Frontiera efficiente (long-only, min/max per classe)
- [ ] Confronto tra due profili
- [ ] Scenari di mercato nel Monte Carlo
- [ ] Salvataggio/caricamento configurazione JSON

## Fase 8 — Documentazione finale
- [ ] README, DEPLOY, `docs/linkedin_post.md`
- [ ] Pulizia (file inutili, segreti, percorsi assoluti)
- [ ] Installazione in ambiente pulito, ultimo `ruff` e `pytest`
