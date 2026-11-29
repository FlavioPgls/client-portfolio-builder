# Testi per LinkedIn e CV

Sostituisci `[link all'app]` e `[link GitHub]` con gli indirizzi reali dopo la pubblicazione.

## (a) Sezione "In evidenza" — descrizione (3-4 righe)

Client Portfolio Builder: applicazione web dimostrativa (Python, Streamlit) che va dalla profilazione del cliente al portafoglio modello di ETF UCITS in euro, al backtest con costi su dati reali e alla pianificazione per obiettivi con simulazione Monte Carlo. Genera un report PDF per il cliente e documenta in modo esplicito ipotesi e limiti. Progetto didattico, non consulenza finanziaria.

## (b) Bozza di post (meno di 1.200 caratteri)

Ho realizzato Client Portfolio Builder, un'applicazione web dimostrativa che segue il percorso di un consulente: profilazione del cliente, portafoglio modello, backtest e pianificazione per obiettivi.

Cosa fa:
• un questionario ispirato alla logica MiFID stima tolleranza al rischio e capacità di sostenere perdite, con vincoli prudenziali;
• cinque portafogli modello di ETF UCITS quotati in euro, testati su dati reali 2014-2026 con ribilanciamento e costi;
• una simulazione Monte Carlo su 10.000 scenari stima la probabilità di raggiungere un obiettivo e il versamento mensile necessario;
• un report PDF per il cliente.

Dati: prezzi rettificati di sei ETF di Borsa Italiana (fonte Yahoo Finance).

Limiti, dichiarati nell'app: circa 12 anni di storia, nessuna imposta, il questionario non è un test di adeguatezza e le simulazioni non sono previsioni. Un dato che mi ha colpito: nel 2022 anche il portafoglio più prudente ha perso circa il 12%, perché azioni e obbligazioni sono scese insieme.

Codice e metodologia sono pubblici. Ogni commento da chi lavora nel wealth management è benvenuto.

[link all'app] · [link GitHub]

## (c) Due righe per il CV (sezione Progetti)

**Client Portfolio Builder** (Python, Streamlit, pandas) — app dimostrativa di consulenza: profilazione del cliente, 5 portafogli modello di ETF, backtest con costi su dati reali 2014-2026 e simulazione Monte Carlo per obiettivi.
Calcoli verificati con test automatici e integrazione continua, report PDF per il cliente, metodologia e limiti documentati — [link GitHub]
