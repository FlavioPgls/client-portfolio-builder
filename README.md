# Client Portfolio Builder

Applicazione web dimostrativa che riproduce, in forma semplificata e trasparente, il percorso di un consulente: **profilazione del cliente → portafoglio modello di ETF → backtest con costi → pianificazione per obiettivi con simulazione Monte Carlo → report PDF**.
Usa prezzi reali di ETF UCITS quotati in euro su Borsa Italiana e dichiara in modo esplicito ipotesi e limiti di ogni calcolo.
È un progetto di portfolio a scopo didattico: **non costituisce consulenza finanziaria**.

**Prova l'app online: [client-portfolio-builder.streamlit.app](https://client-portfolio-builder.streamlit.app)**

![Home dell'app](docs/screenshots/01_home.png)

| Profilazione | Backtest | Obiettivi e Monte Carlo |
|---|---|---|
| ![Profilazione](docs/screenshots/02_profilazione.png) | ![Backtest](docs/screenshots/04_backtest.png) | ![Monte Carlo](docs/screenshots/05_obiettivi_montecarlo.png) |

| Storia dal 2000 e regole di ribilanciamento | Fase di prelievo | Frontiera efficiente |
|---|---|---|
| ![Storia estesa](docs/screenshots/09_storia_estesa_ribilanciamento.png) | ![Decumulo](docs/screenshots/10_decumulo.png) | ![Frontiera](docs/screenshots/07_frontiera_efficiente.png) |

| Costruisci il portafoglio (ETF, azioni, obbligazioni) | Verifica di coerenza con il profilo | Obbligazioni singole: prezzo stimato dalla curva BCE |
|---|---|---|
| ![Costruisci il portafoglio](docs/screenshots/11_costruisci_portafoglio.png) | ![Coerenza con il profilo](docs/screenshots/12_costruisci_risultati.png) | ![Obbligazioni singole](docs/screenshots/13_costruisci_obbligazioni.png) |

Due report di esempio generati con dati reali: [`docs/sample_report.pdf`](docs/sample_report.pdf) (portafoglio modello) e [`docs/sample_custom_report.pdf`](docs/sample_custom_report.pdf) (portafoglio libero con ETF, un'azione, oro e due obbligazioni a prezzo stimato).

---

## Funzionalità

- **Profilazione del cliente**: 8 domande ispirate alla logica di adeguatezza MiFID (non regolamentari) con punteggi documentati. Due componenti, *tolleranza al rischio* e *capacità di sostenere perdite*: vale la più prudente. Vincoli prudenziali su orizzonte, liquidità, concentrazione del patrimonio, reddito ed esperienza. Il risultato è spiegato risposta per risposta e il profilo si può sovrascrivere con un avviso.
- **Cinque portafogli modello** (Prudente → Aggressivo) su sei classi di attivo, con composizione, quota azionaria/obbligazionaria, TER medio ponderato, volatilità storica e contributo di ogni classe al rischio. I pesi si possono modificare, con controllo della somma al 100% e avvisi se si escono dai limiti del profilo.
- **Backtest** con ribilanciamento (nessuno, annuale, semestrale, trimestrale o **a bande di tolleranza**), costi di transazione in punti base, piano di accumulo (PAC) opzionale, commissione annua aggiuntiva, **imposte italiane semplificate** (26% / 12,5% sui titoli di Stato, costo medio, "zainetto" delle minusvalenze, bollo 0,20%) e confronto con tre benchmark e tra le regole di ribilanciamento. Metriche: CAGR, volatilità, Sharpe, Sortino, massimo drawdown con date di picco, minimo e recupero, Calmar, VaR e CVaR storici al 95%, migliori e peggiori mesi e anni, rendimenti mobili, correlazioni, contributo in euro per classe e IRR. Tabella scaricabile in CSV.
- **Obiettivi e Monte Carlo**: 10.000 percorsi mensili (bootstrap a blocchi oppure normale multivariata) con seme fisso, prudenza sui rendimenti attesi, inflazione, fan chart nominale e reale, probabilità di successo, shortfall atteso, analisi di sensibilità per versamento e orizzonte, **versamento mensile necessario** calcolato per bisezione, **fase di prelievo (decumulo)** con probabilità che il patrimonio duri e prelievo sostenibile calcolato in modo esatto, imposte stimate, sintesi in linguaggio semplice.
- **Storia estesa dal 2000** (mensile): prima dell'arrivo di ciascun ETF si usano fondi indice e proxy convertiti in euro (Yahoo Finance, Banca centrale europea, OCSE), con la qualità della ricostruzione misurata e mostrata. Include bolla dot-com, crisi del 2008 e del 2011.
- **Costruisci il tuo portafoglio**: si parte da zero o dal portafoglio modello e si aggiungono **azioni, ETF ed ETC** cercandoli per nome, ticker o ISIN (Yahoo Finance) e **singole obbligazioni** (BTP, Bund, OAT, Bonos, societarie in euro) con prezzo **stimato** dalle curve dei rendimenti BCE: spread del paese diverso per scadenza e aggiornato ogni giorno, oppure uno spread di credito scelto; prezzo secco, rateo, rendimento lordo e netto, duration e spread sulla curva AAA. Tipo e categoria vengono proposti in automatico e sono modificabili; i prezzi in valuta estera sono convertiti in euro. Il backtest usa lo stesso motore dei portafogli modello, con imposte per tipo di strumento (le plusvalenze di azioni ed ETC compensano le minusvalenze, quelle degli ETF no; dividendi e cedole tassati all'incasso, con la ritenuta estera sulle azioni straniere), confronto con il portafoglio modello del profilo sullo stesso periodo e una **verifica di coerenza con il profilo** (quota azionaria, volatilità, concentrazione, cambio, lunghezza della storia). Per lo stesso portafoglio: simulazione Monte Carlo degli obiettivi (con almeno 5 anni di storia comune) e **report PDF** dedicato.
- **Report PDF** di 6 pagine in italiano, con intestazione neutra, grafici, rischi, metodologia e glossario.
- **Analisi avanzate**: stress test parametrici (azioni −20%, tassi +1%, oro −10%) ed episodi storici reali (Covid 2020, tassi 2022 e, con la storia estesa, 2000-2002, 2008, 2011), frontiera efficiente vincolata con i suoi limiti spiegati, confronto affiancato tra due profili, scenari di mercato nel Monte Carlo, salvataggio e caricamento della configurazione in JSON.
- **Onestà sui dati**: se mancano i dati reali l'app usa un dataset sintetico solo con un banner rosso ben visibile; ISIN e TER degli ETF sono verificati sulle pagine degli emittenti, con la data della verifica.

## Come funziona

```mermaid
flowchart LR
    Y[Yahoo Finance<br/>prezzi rettificati .MI] --> D[data.py<br/>cache, validazione,<br/>allineamento, mesi completi]
    D --> R[rendimenti giornalieri<br/>e mensili, calcolati una volta]
    Q[Questionario] --> P[profiling.py<br/>tolleranza vs capacità,<br/>vincoli prudenziali]
    P --> W[portfolio.py<br/>pesi modello / personalizzati]
    R --> B[backtest.py<br/>ribilanciamento, costi, PAC]
    W --> B
    B --> M[metrics.py<br/>CAGR, Sharpe, drawdown, VaR…]
    R --> MC[montecarlo.py<br/>bootstrap / normale,<br/>haircut, bisezione]
    W --> MC
    M --> UI[Streamlit<br/>pagine e grafici Plotly]
    MC --> UI
    M --> PDF[report.py<br/>fpdf2 + matplotlib]
    MC --> PDF
```

## Risultati in sintesi

Backtest dei portafogli modello con ribilanciamento annuale, costi di 10 punti base, senza imposte. **I rendimenti passati non sono indicativi di quelli futuri.**

**Solo ETF reali (28/11/2014 – 30/10/2026, dati giornalieri)** — tasso privo di rischio 0,63%

| Profilo | Azionario | CAGR | Volatilità | Max drawdown | Peggior anno | Sharpe |
|---|---|---|---|---|---|---|
| Prudente | 10% | 2,1% | 4,1% | -13,3% | -12,0% (2022) | 0,39 |
| Moderato | 25% | 4,3% | 5,4% | -13,3% | -12,2% (2022) | 0,69 |
| Bilanciato | 45% | 6,5% | 7,1% | -18,4% | -12,5% (2022) | 0,84 |
| Dinamico | 65% | 8,7% | 9,1% | -23,5% | -12,7% (2022) | 0,89 |
| Aggressivo | 85% | 10,8% | 11,1% | -28,8% | -12,4% (2022) | 0,92 |

**Storia estesa con indici e proxy (31/08/2000 – 31/10/2026, dati mensili)** — tasso privo di rischio 1,39%

| Profilo | CAGR | Volatilità | Max drawdown (fine mese) | Peggior anno | Sharpe |
|---|---|---|---|---|---|
| Prudente | 3,3% | 3,5% | -12,1% | -12,0% (2022) | 0,55 |
| Moderato | 4,4% | 4,8% | -12,1% | -12,1% (2022) | 0,63 |
| Bilanciato | 5,1% | 6,9% | -19,2% | -14,2% (2008) | 0,56 |
| Dinamico | 5,8% | 9,4% | -32,3% | -22,9% (2008) | 0,51 |
| Aggressivo | 6,3% | 11,9% | -44,8% | -31,2% (2008) | 0,46 |

Tre letture prudenti:
- nel 2022 **tutti** i profili hanno perso circa il 12%, perché azioni e obbligazioni sono scese insieme;
- gli ultimi 12 anni sono stati eccezionali per le azioni: allungando la storia al 2000 il rendimento dell'Aggressivo scende dal 10,8% al 6,3% annuo e il suo massimo drawdown passa dal -29% al **-45%**;
- su 26 anni il premio per il rischio azionario c'è, ma più piccolo e più irregolare di quanto suggerisca il periodo recente.

## Eseguire l'app in locale

Requisiti: Python 3.11 o superiore (sviluppato e testato con 3.12).

```bash
python -m venv .venv
source .venv/bin/activate          # su Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

L'app si apre su `http://localhost:8501`. Per provare subito una pagina senza compilare il questionario si può usare un link dimostrativo, ad esempio `http://localhost:8501/Backtest?profilo=Bilanciato` (profili: Prudente, Moderato, Bilanciato, Dinamico, Aggressivo).

Per sviluppo e test:

```bash
pip install -r requirements-dev.txt
ruff check . && ruff format --check .
pytest --cov
```

## Aggiornare i dati di mercato

**Ogni mese in automatico.** Il workflow GitHub Actions [`refresh-data.yml`](.github/workflows/refresh-data.yml) parte il 2 di ogni mese (quando il mese precedente è completo): scarica i dati, esegue lint e tutti i test sui dati nuovi, rigenera i due report di esempio e salva la nuova istantanea in `data/sample/` con un commit di `github-actions[bot]`. Se il download dei prezzi degli ETF non riesce (dopo un secondo tentativo) o un test fallisce, non salva nulla e il workflow risulta fallito; se non risponde solo la curva BCE o una fonte della storia estesa, aggiorna il resto e lo segnala con un avviso. Si può avviare anche a mano: *Actions → Aggiornamento dati → Run workflow*. L'app pubblicata ricarica i dati appena cambiano i file, senza bisogno di riavviarla.

**A mano**, in locale:

```bash
python scripts/refresh_data.py
```

Lo script scarica lo storico completo dei 6 ETF, verifica la presenza delle distribuzioni per gli ETF a distribuzione, valida le serie, scarica le fonti della storia estesa (fondi indice e oro da Yahoo Finance, rendimenti e cambi dalla BCE, tassi OCSE da FRED) e aggiorna sia la cache locale (`data/cache/`, esclusa da git) sia l'istantanea versionata (`data/sample/`) usata dall'app pubblicata. Se una fonte non risponde, i dati salvati in precedenza restano in uso. Dopo l'aggiornamento:

```bash
python scripts/make_sample_report.py          # rigenera docs/sample_report.pdf
python scripts/make_custom_sample_report.py   # rigenera docs/sample_custom_report.pdf (scarica i prezzi)
python scripts/validate_bonds.py              # confronta i prezzi stimati dei BTP con ETF reali
```

Per rigenerare gli screenshot (strumento facoltativo, non incluso nelle dipendenze):

```bash
pip install playwright && python -m playwright install chromium
python scripts/take_screenshots.py                  # tutte le pagine
python scripts/take_screenshots.py --only-builder   # solo "Costruisci il portafoglio"
```

## Struttura del repository

```
├── app.py                      # entry point: home (menu laterale in ui.setup_page)
├── pages/                      # 1 Profilazione · 2 Portafoglio · 3 Backtest · 4 Obiettivi
│                               # 5 Report PDF · 6 Metodologia e limiti · 7 Analisi avanzate
│                               # 8 Costruisci il portafoglio
├── src/cpb/
│   ├── config.py               # universo ETF, pesi modello, profili, parametri
│   ├── data.py                 # download, cache, validazione, allineamento, rendimenti
│   ├── profiling.py            # questionario, punteggi, vincoli prudenziali
│   ├── portfolio.py            # pesi, caratteristiche, limiti del profilo, rischio
│   ├── backtest.py             # motore di backtest vettorializzato
│   ├── metrics.py              # metriche di rendimento e rischio
│   ├── montecarlo.py           # simulazione per obiettivi
│   ├── advanced.py             # stress test e frontiera efficiente
│   ├── taxes.py                # imposte italiane semplificate e bollo
│   ├── history.py              # storia estesa dal 2000 (indici e proxy)
│   ├── universe.py             # strumenti liberi: ricerca, download, cambio, dividendi
│   ├── bonds.py                # obbligazioni singole: curva BCE (Svensson) e prezzi teorici
│   ├── builder.py              # analisi del portafoglio costruito dall'utente
│   ├── suitability.py          # verifica di coerenza con il profilo
│   ├── analysis.py             # analisi condivise tra pagine e report
│   ├── report.py               # report PDF
│   ├── custom_report.py        # report PDF del portafoglio libero
│   ├── charts.py               # grafici Plotly
│   ├── formatting.py           # formattazione italiana (1.234,56 €, 12,3%, gg/mm/aaaa)
│   ├── client_config.py        # salvataggio/caricamento JSON
│   ├── state.py · ui.py        # stato di sessione e componenti Streamlit
├── scripts/                    # refresh_data.py · make_sample_report.py · make_custom_sample_report.py · validate_bonds.py · take_screenshots.py
├── tests/                      # 280+ test unitari e di integrazione (AppTest)
├── data/sample/                # istantanea reale dei prezzi (parquet) + metadati
├── docs/                       # sample_report.pdf · screenshots/ · linkedin_post.md
├── .streamlit/config.toml      # tema
├── .github/workflows/          # ci.yml: lint + test · refresh-data.yml: aggiornamento mensile dei dati
└── PLAN.md · DECISIONS.md · DEPLOY.md · LICENSE
```

## Universo di investimento

| Classe di attivo | ETF (Borsa Italiana, EUR) | Ticker | ISIN | Proventi | TER |
|---|---|---|---|---|---|
| Azionario Globale Sviluppati | iShares Core MSCI World | SWDA.MI | IE00B4L5Y983 | Accumulazione | 0,20% |
| Azionario Mercati Emergenti | iShares Core MSCI EM IMI | EIMI.MI | IE00BKM4GZ66 | Accumulazione | 0,18% |
| Obbligazionario Governativo Euro | iShares Core € Govt Bond | SEGA.MI | IE00B4WXJJ64 | Distribuzione | 0,07% |
| Obbligazionario Corporate Euro | iShares Core € Corp Bond | IEAC.MI | IE00B3F81R35 | Distribuzione | 0,09% |
| Oro fisico | Invesco Physical Gold ETC | SGLD.MI | IE00B579F325 | — (ETC) | 0,12% |
| Monetario Euro | Xtrackers II EUR Overnight Rate Swap 1C | XEON.MI | LU0290358497 | Accumulazione | 0,10% |

ISIN e TER verificati il 17/12/2026 sulle pagine prodotto degli emittenti (iShares/BlackRock, Invesco, DWS Xtrackers) e su fonti pubbliche concordanti. I costi possono cambiare: fa fede il KID più recente dell'emittente. Gli strumenti sono citati solo a scopo illustrativo.

## Metodologia in sintesi

- **Dati**: chiusure giornaliere *rettificate* da Yahoo Finance. Per gli ETF a distribuzione la rettifica reinveste le cedole, così il rendimento approssima il rendimento totale. Le serie sono allineate sul periodo comune a tutti gli strumenti e tagliate a mesi completi; la validazione segnala prezzi non positivi, duplicati, buchi e salti giornalieri oltre il 25%.
- **Profilo**: punteggio da 0 a 100 = minimo tra tolleranza e capacità, più vincoli prudenziali. Soglie: 20 / 40 / 60 / 80.
- **Metriche**: rendimenti mensili *time-weighted* per volatilità, Sharpe, Sortino, VaR e CVaR (le quotazioni milanesi di ETF esteri hanno rumore giornaliero da sfasamento orario); drawdown sui valori giornalieri; CAGR su giorni di calendario.
- **Backtest**: pesi costanti, ribilanciamento ad anniversario o a bande di tolleranza (controllo mensile), costi sul controvalore negoziato (acquisto iniziale, versamenti, ribilanciamenti). Il **TER non viene sottratto di nuovo**, perché è già incluso nei prezzi degli ETF; lo si può sottrarre come stress prudenziale.
- **Imposte (facoltative)**: regime amministrato semplificato. Plusvalenze tassate alla vendita al 26% (12,5% per i titoli di Stato) con costo medio; minusvalenze nello "zainetto" per 4 anni, compensabili solo con le plusvalenze dell'ETC sull'oro; bollo 0,20% annuo; valore netto se si liquidasse tutto alla fine.
- **Storia estesa**: rendimenti mensili dal 2000; prima di ogni ETF, fondi indice Vanguard (azioni) e future sull'oro convertiti in euro con il cambio BCE, rendimenti dei titoli di Stato dell'area euro (BCE) trasformati in rendimenti con la durata, iShares € Corp Bond Large Cap dal 2008 e tasso interbancario OCSE. Nel periodo comune i proxy hanno correlazione mensile tra 0,93 e 0,96 con gli ETF.
- **Obbligazioni singole**: prezzo teorico tel quel = flussi (cedole e rimborso) scontati sulle curve dei titoli di Stato dell'area euro pubblicate ogni giorno dalla BCE dal 2004 (modello di Svensson): quella di tutti i titoli e quella dei soli AAA. Lo spread del paese sulla curva AAA parte dal rendimento a 10 anni del paese (statistica mensile BCE) e cambia con la scadenza e giorno per giorno seguendo la distanza tra le due curve, cioè il premio per il rischio sovrano dell'area euro; le societarie usano la curva AAA più uno spread di credito costante. Prezzo secco e rateo ACT/ACT, prima cedola ridotta in proporzione, cedole annuali, semestrali o trimestrali, rendimento a scadenza lordo e netto delle imposte. Verifica (`scripts/validate_bonds.py`, maggio 2024 – novembre 2026): un BTP teorico 2028 rende il 3,28% l'anno contro il 3,30% dell'ETF iShares sui BTP 2028 al lordo dei costi (3,46% con lo spread uguale su tutte le scadenze), correlazione mensile 0,98; sui 10 anni resta uno scarto di circa 0,3 punti l'anno.
- **Monte Carlo**: bootstrap circolare a blocchi di 12 mesi o normale multivariata, 10.000 percorsi con seme fisso, riduzione prudenziale del rendimento medio (default 1 punto percentuale annuo), valori reali deflazionati, versamento necessario per bisezione sfruttando la linearità del patrimonio finale rispetto al versamento; nel decumulo il prelievo sostenibile è il quantile esatto dei prelievi massimi di ciascun percorso (min_t A_t / D_t).

Tutte le formule sono nella pagina **Metodologia e limiti** dell'app; le scelte di progetto, con alternative scartate, sono in [`DECISIONS.md`](DECISIONS.md).

## Limiti

- Storia breve con i soli ETF (circa 12 anni). La storia estesa arriva al 2000 (non al 1999: per l'oro mancano prezzi gratuiti affidabili prima di agosto 2000) ma usa proxy, è mensile e prima del 2008 non modella il rischio di spread delle obbligazioni societarie.
- Periodo eccezionale per azioni globali e oro e molto negativo per le obbligazioni euro nel 2022: le medie storiche non sono stime affidabili dei rendimenti futuri.
- Correlazioni instabili nelle crisi; rischio di cambio presente nei sottostanti anche se gli ETF sono quotati in euro.
- Prezzi delle obbligazioni singole stimati da modello (lo spread di ogni paese segue la forma media del rischio sovrano dell'area euro, non la curva propria dell'emittente; niente liquidità; spread delle societarie costante; solo cedole fisse): non sono quotazioni di mercato.
- Imposte solo in forma semplificata (cedole tassate alla vendita invece che all'incasso, aliquota media nel Monte Carlo); non modellati spread denaro-lettera, rischio di liquidità, controparte ed emittente.
- Il questionario non è un test di adeguatezza MiFID; il Monte Carlo produce scenari, non previsioni.

## Disclaimer

> Client Portfolio Builder è uno strumento dimostrativo a scopo didattico. Non costituisce consulenza in materia di investimenti, né raccomandazione personalizzata, né offerta di strumenti finanziari. Il questionario non è un test di adeguatezza MiFID. I rendimenti passati non sono indicativi di quelli futuri; le simulazioni sono basate su ipotesi e possono differire significativamente dai risultati reali. I dati provengono da fonti pubbliche e possono contenere errori.

## Stack

Python 3.12 · Streamlit · pandas · NumPy · SciPy · Plotly · yfinance · requests · fpdf2 · matplotlib · pytest · ruff · GitHub Actions. Dati: Yahoo Finance, Banca centrale europea (Data Portal), OCSE tramite FRED.

## Roadmap

Realizzati: imposte italiane semplificate e bollo, storia estesa dal 2000 con indici e proxy, ribilanciamento a bande di tolleranza, fase di decumulo nel Monte Carlo, costruttore di portafogli liberi con azioni, ETF, ETC e obbligazioni singole a prezzo stimato (dividendi e cedole tassati all'incasso), con Monte Carlo e report PDF dedicati; spread dei titoli di Stato per scadenza e giornaliero, prezzo secco, rateo e rendimento netto; aggiornamento mensile automatico dei dati con GitHub Actions.

Possibili sviluppi:
- analisi del portafoglio attuale del cliente da file CSV e confronto con il modello;
- titoli indicizzati all'inflazione (BTP Italia, BTP€i) e a cedole crescenti (BTP Valore);
- spread creditizi storici per le obbligazioni societarie prima del 2008;
- export del report anche in inglese;
- strategie di prelievo dinamiche (es. regole a "guardrail") nel decumulo.

## Licenza

[MIT](LICENSE).

## Autore

**Flavio Francesco Pugliese** — laureato in Economia e Organizzazione Aziendale (110 e lode), interessato ad asset management e wealth management.
[linkedin.com/in/flaviopugliese](https://www.linkedin.com/in/flaviopugliese)
