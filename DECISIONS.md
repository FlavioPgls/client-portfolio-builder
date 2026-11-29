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
