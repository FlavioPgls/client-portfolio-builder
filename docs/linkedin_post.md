# Testi per LinkedIn e CV

App: https://client-portfolio-builder.streamlit.app · Codice: https://github.com/FlavioPgls/client-portfolio-builder

## (a) Sezione "In evidenza" — descrizione (3-4 righe)

Client Portfolio Builder: applicazione web dimostrativa (Python, Streamlit) che va dalla profilazione del cliente al portafoglio modello di ETF UCITS in euro, al backtest con costi e imposte su dati reali dal 2000 e alla pianificazione per obiettivi (accumulo e prelievo) con simulazione Monte Carlo. Genera un report PDF per il cliente e documenta in modo esplicito ipotesi e limiti. Progetto didattico, non consulenza finanziaria.

## (b) Bozza di post (meno di 1.200 caratteri)

Ho realizzato Client Portfolio Builder, un'applicazione web dimostrativa che segue il percorso di un consulente: profilazione del cliente, portafoglio modello, backtest e pianificazione per obiettivi.

Cosa fa:
• un questionario ispirato alla logica MiFID stima tolleranza al rischio e capacità di sostenere perdite, con vincoli prudenziali;
• cinque portafogli modello di ETF UCITS quotati in euro, testati dal 2000 con ribilanciamento, costi e imposte italiane semplificate;
• una simulazione Monte Carlo su 10.000 scenari stima la probabilità di raggiungere un obiettivo e quanto si può prelevare dopo;
• un report PDF per il cliente.

Dati: sei ETF di Borsa Italiana (Yahoo Finance) e, per gli anni precedenti, indici e serie BCE e OCSE.

Limiti, dichiarati nell'app: prima degli ETF la storia usa indici e proxy, le imposte sono semplificate, il questionario non è un test di adeguatezza e le simulazioni non sono previsioni. Un dato che mi ha colpito: estendendo la storia al 2000, il massimo drawdown del portafoglio più aggressivo passa dal -29% al -45%.

Codice e metodologia sono pubblici. Ogni commento da chi lavora nel wealth management è benvenuto.

https://client-portfolio-builder.streamlit.app · https://github.com/FlavioPgls/client-portfolio-builder

## (c) Due righe per il CV (sezione Progetti)

**Client Portfolio Builder** (Python, Streamlit, pandas) — app dimostrativa di consulenza: profilazione del cliente, 5 portafogli modello di ETF, backtest dal 2000 con costi e imposte italiane, simulazione Monte Carlo per obiettivi e fase di prelievo.
Calcoli verificati con test automatici e integrazione continua, report PDF per il cliente, metodologia e limiti documentati — https://github.com/FlavioPgls/client-portfolio-builder
