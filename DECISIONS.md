# DECISIONS — registro delle decisioni

Formato: data · scelta · motivo · alternative scartate.

---

### 2026-11-29 · Versione di Python: 3.12
- **Scelta:** Python 3.12.14 (ambiente virtuale `.venv` creato con `uv`).
- **Motivo:** è la versione 3.11+ già presente sul computer; è supportata da Streamlit Community Cloud e da tutte le dipendenze.
- **Alternative scartate:** 3.13 (disponibile, ma alcune librerie scientifiche la supportano da meno tempo); 3.9 di sistema (inferiore al minimo richiesto).

### 2026-11-29 · Radice del repository
- **Scelta:** il repository coincide con la cartella di lavoro aperta in Claude Code; la struttura `client-portfolio-builder/` del prompt è riprodotta al suo interno.
- **Motivo:** evitare una cartella annidata inutile. Il nome consigliato per il repository GitHub resta `client-portfolio-builder`.

### 2026-11-29 · Dati di mercato reali disponibili
- **Scelta:** dati reali da Yahoo Finance tramite `yfinance`; tutti e 6 i ticker candidati (`SWDA.MI`, `EIMI.MI`, `SEGA.MI`, `IEAC.MI`, `SGLD.MI`, `XEON.MI`) restituiscono serie storiche. Nessuna sostituzione necessaria.
- **Motivo:** verifica eseguita a runtime il 29/11/2026. Il dataset sintetico resta solo come ripiego etichettato (e per i test automatici).

### 2026-11-29 · ISIN e TER
- **Scelta:** ISIN inseriti dopo verifica incrociata su fonti pubbliche (justETF, pagine prodotto BlackRock/iShares, Invesco, DWS/Xtrackers e aggregatori) il 29/11/2026; i nomi dei fondi coincidono con quelli restituiti da Yahoo Finance. I TER sono riportati come **assunzioni indicative** con il commento "indicativo, da verificare sul KID dell'emittente".
- **Motivo:** onestà sui dati. Per EIMI il TER (0,18%) non è stato confermato da una fonte nella ricerca: è segnalato esplicitamente come non confermato.
- **Alternative scartate:** lasciare gli ISIN vuoti (sarebbe stato meno utile, dato che la verifica è stata possibile).

### 2026-11-29 · Prezzi rettificati (rendimento totale)
- **Scelta:** si usa il prezzo di chiusura rettificato (`auto_adjust=True` di yfinance). Per gli ETF a distribuzione (SEGA, IEAC) la rettifica reinveste le cedole nel prezzo, approssimando il rendimento totale; per quelli ad accumulazione (SWDA, EIMI, XEON) e per l'ETC sull'oro il prezzo rettificato coincide con quello di mercato.
- **Verifica:** Yahoo registra 25 distribuzioni per SEGA e IEAC dal 25/06/2014, quindi lo storico delle cedole copre tutto il periodo comune (dal 28/11/2014). Il controllo è automatico in `scripts/refresh_data.py`.
- **Alternative scartate:** prezzo non rettificato (sottostimerebbe di 1-2 punti l'anno il rendimento delle obbligazioni a distribuzione).

### 2026-11-29 · Finestra di analisi a mesi completi
- **Scelta:** la finestra parte dall'ultimo giorno di borsa del primo mese del periodo comune e termina con l'ultimo mese completo (oggi: 28/11/2014 → 30/10/2026, 143 mesi). Le lacune interne fino a 5 giorni sono riempite con l'ultimo prezzo disponibile (convenzione del prezzo "stantio"); le date ancora incomplete vengono scartate nell'allineamento.
- **Motivo:** rendimenti mensili tutti riferiti a mesi interi e coerenti tra backtest, metriche e Monte Carlo.

### 2026-11-29 · Volatilità e metriche su rendimenti mensili
- **Scelta:** volatilità, Sharpe, Sortino, VaR/CVaR sono calcolati su rendimenti mensili; il drawdown sui valori giornalieri.
- **Motivo:** sulle quotazioni di Borsa Italiana i rendimenti giornalieri degli ETF azionari esteri mostrano rumore da sfasamento orario (volatilità giornaliera annualizzata 15,8% contro 13,4% mensile per SWDA, 19,3% contro 14,9% per EIMI). Il dato mensile è più rappresentativo del rischio economico.
- **Alternative scartate:** volatilità giornaliera × √252 (sovrastima il rischio per effetto del rumore di microstruttura).

### 2026-11-29 · Intervalli di volatilità dei profili
- **Scelta:** intervalli indicativi Prudente 2-5%, Moderato 4-7%, Bilanciato 6-10%, Dinamico 8-13%, Aggressivo 10-16%.
- **Motivo:** la volatilità storica (mensile, 2014-2026) dei portafogli modello è 4,1% / 5,4% / 7,1% / 9,2% / 11,2%: con gli intervalli iniziali (Dinamico 9-14%, Aggressivo 12-18%) l'Aggressivo sarebbe risultato fuori dal proprio intervallo. Il limite superiore resta più ampio della storia recente per tener conto di regimi di mercato più volatili.
