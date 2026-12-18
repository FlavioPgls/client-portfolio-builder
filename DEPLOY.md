# DEPLOY — Pubblicazione su Streamlit Community Cloud

Guida passo per passo per pubblicare l'app gratuitamente su [Streamlit Community Cloud](https://streamlit.io/cloud).

## 1. Prima di pubblicare (sul tuo computer)

1. Aggiorna i dati reali e il report di esempio:
   ```bash
   python scripts/refresh_data.py
   python scripts/make_sample_report.py
   ```
2. Verifica che tutto funzioni:
   ```bash
   pip install -r requirements-dev.txt
   ruff check . && pytest
   streamlit run app.py
   ```
3. Controlla che la cartella `data/sample/` contenga `prices.parquet`, `metadata.json`, `proxies.parquet` e `proxies_metadata.json` (fonti della storia estesa dal 2000) e che in `metadata.json` ci sia `"synthetic": false`. **È l'istantanea usata dall'app pubblicata**: Streamlit Cloud non conserva file tra un riavvio e l'altro, quindi `data/cache/` (esclusa da git) non viene usata online.

## 2. Repository GitHub pubblico

1. Crea su GitHub un repository **pubblico** vuoto, ad esempio `client-portfolio-builder` (senza README né licenza: sono già nel progetto).
2. Collega il repository locale e invia il codice:
   ```bash
   git remote add origin https://github.com/<tuo-utente>/client-portfolio-builder.git
   git push -u origin main
   ```
3. Su GitHub, nella scheda **Actions**, controlla che il workflow **CI** (lint e test) termini in verde.

## 3. Pubblicazione dell'app

1. Accedi a [share.streamlit.io](https://share.streamlit.io) con l'account GitHub.
2. **Create app → Deploy a public app from GitHub**.
3. Compila:
   - **Repository**: `<tuo-utente>/client-portfolio-builder`
   - **Branch**: `main`
   - **Main file path**: `app.py`
   - **App URL**: scegli un indirizzo leggibile, ad esempio `client-portfolio-builder`
4. **Advanced settings → Python version: 3.12** (Streamlit Cloud sceglie la versione da questo menu; `runtime.txt` è incluso come riferimento per altri servizi).
5. **Deploy**. Il primo avvio richiede alcuni minuti (installazione di `requirements.txt`).

Non servono segreti né chiavi API.

## 4. Gestione dei dati online

- L'app legge, in ordine: `data/cache/` → `data/sample/` → download da Yahoo Finance → dataset sintetico etichettato.
- Online viene usata `data/sample/`, quindi i dati sono quelli dell'ultimo `refresh_data.py` che hai committato. Per aggiornarli: esegui lo script in locale, fai commit e push di `data/sample/` (e del nuovo `docs/sample_report.pdf`). L'app si aggiorna da sola dopo il push.
- La data dell'ultimo aggiornamento compare in ogni pagina sotto il titolo.

## 5. Dopo la pubblicazione

- Apri ogni pagina e completa il flusso Profilazione → Portafoglio → Backtest → Obiettivi → Report PDF.
- Prova un link dimostrativo: `https://<tuo-indirizzo>.streamlit.app/Backtest?profilo=Bilanciato`.
- Aggiungi l'indirizzo dell'app nel README (sezione iniziale) e nella descrizione del repository GitHub.

## Problemi comuni

| Sintomo | Causa probabile | Soluzione |
|---|---|---|
| Banner rosso "DATI SINTETICI" online | `data/sample/` mancante o non committata | Esegui `python scripts/refresh_data.py`, poi `git add data/sample && git commit && git push` |
| Nella barra laterale manca la scelta «Storia estesa» | Mancano `data/sample/proxies.parquet` o i dati reali degli ETF | Esegui `python scripts/refresh_data.py` (scarica anche le fonti BCE, OCSE e Yahoo), poi committa `data/sample/` |
| `refresh_data.py` segnala errori sulle fonti BCE o FRED | Servizio momentaneamente non raggiungibile | Riprova più tardi: i dati ETF vengono aggiornati comunque e restano in uso le fonti della storia estesa salvate in precedenza |
| `ModuleNotFoundError: cpb` | App avviata da una cartella diversa | Il *Main file path* deve essere `app.py` nella radice del repository |
| Errore durante l'installazione delle dipendenze | Versione di Python non compatibile | In *Advanced settings* seleziona Python 3.12 e riavvia l'app (*Reboot*) |
| `refresh_data.py` fallisce con errori 429 o timeout | Limiti temporanei di Yahoo Finance | Riprova dopo qualche minuto; la cache esistente non viene sovrascritta in caso di errore |
| Un ticker non restituisce più dati | Strumento delistato o cambiato su Yahoo | Sostituiscilo in `src/cpb/config.py` con un ETF equivalente in EUR su Borsa Italiana e registra la scelta in `DECISIONS.md` |
| Subito dopo un push una pagina dà `KeyError` o `AttributeError` | Streamlit ha preso i file nuovi ma il server teneva in memoria i moduli vecchi di `src/cpb` | Dal 18/12/2026 l'app ricarica da sola il pacchetto `cpb` quando cambiano i suoi file (`ui.reload_if_code_changed`); se l'errore resta, *Manage app → Reboot app* |
| L'app è lenta al primo accesso | Avvio "a freddo" dopo inattività | Normale su Community Cloud: le app inattive vengono sospese e riavviate al primo accesso |
| Il report PDF non si genera | Memoria insufficiente o errore nei parametri | Controlla i log (*Manage app → Logs*); riduci l'orizzonte della simulazione e riprova |
