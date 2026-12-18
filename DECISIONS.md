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
- **Aggiornamento:** superata dalla verifica del 17/12/2026 (voce «Verifica di ISIN e TER» più sotto): tutti i TER, compreso quello di EIMI, sono confermati.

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

### 2026-11-29 · TER non sottratto di default (niente doppio conteggio)
- **Scelta:** il motore di backtest supporta il TER pro-rata giornaliero, ma l'opzione è **disattivata di default**; è disponibile in più una "commissione annua aggiuntiva" (es. consulenza) applicata pro-rata sull'intero portafoglio.
- **Motivo:** i prezzi di mercato degli ETF sono già al netto del TER, che matura ogni giorno nel NAV. Sottrarlo di nuovo sottostimerebbe il rendimento di circa lo 0,1-0,2% annuo. Attivandolo si ottiene una stima volutamente prudenziale.
- **Alternative scartate:** sottrarre sempre il TER (errore di doppio conteggio).

### 2026-11-29 · Costi di transazione, versamenti e ribilanciamento
- **Scelta:** i costi (in punti base sul controvalore negoziato) si applicano all'acquisto iniziale, a ogni versamento del PAC (investito ai pesi obiettivo) e alle operazioni di ribilanciamento. Gli eventi avvengono a fine mese; il ribilanciamento è "ad anniversario" (ogni 12/6/3 mesi dalla data di partenza). Le performance usano rendimenti *time-weighted*, quindi i versamenti non le distorcono; il rendimento *money-weighted* (IRR) è mostrato a parte.
- **Alternative scartate:** ribilanciamento a date di calendario fisse (equivalente, ma meno naturale per un cliente che parte in un mese qualsiasi); costi solo sul ribilanciamento (meno realistico).

### 2026-11-29 · Tasso privo di rischio
- **Scelta:** default = rendimento annuo composto del monetario euro (XEON) nella stessa finestra di analisi; modificabile dall'utente.
- **Motivo:** coerenza con l'universo investibile e con il periodo osservato.

### 2026-11-29 · Regole del questionario
- **Scelta:** due sottopunteggi 0-100 (tolleranza e capacità); il punteggio finale è il minimo dei due, quindi il profilo è il più prudente tra i due. Vincoli prudenziali: orizzonte < 3 anni o liquidità > 50% → max Moderato; orizzonte 3-5 anni o liquidità 20-50% → max Bilanciato; patrimonio concentrato (> 75%) o reddito incerto → max Bilanciato, entrambi → max Moderato; nessuna esperienza → max Bilanciato.
- **Motivo:** applicare il principio "il profilo finale è il più prudente tra tolleranza e capacità" in modo verificabile e testato. I vincoli aggiuntivi su orizzonte 3-5 anni ed esperienza nulla sono scelte prudenziali documentate.

### 2026-11-29 · Monte Carlo: haircut di default 1 punto e scenari
- **Scelta:** haircut di default 1,0 punto percentuale annuo sul rendimento medio storico (regolabile 0-4 punti); gli scenari "Prudente / Base / Favorevole" impostano haircut 2,5 / 1,0 / 0 punti e moltiplicatore di volatilità 1,2 / 1,0 / 1,0. La versione "normale multivariata" estrae direttamente il rendimento del portafoglio da N(w'μ, w'Σw), matematicamente equivalente a estrarre i singoli asset con pesi costanti.
- **Motivo:** il periodo 2014-2026 è stato molto favorevole per azioni globali (CAGR 11,9%) e oro (11,3%) e sfavorevole per i governativi euro (circa 0%): un unico haircut è una correzione semplice e trasparente, ma imperfetta. Per i portafogli molto obbligazionari può risultare persino conservativo, perché i rendimenti obbligazionari attuali sono più alti della media del periodo. Il limite è dichiarato nella pagina Metodologia.

### 2026-11-29 · Navigazione: multipagina nativa con menu personalizzato
- **Scelta:** le pagine restano file in `pages/` (struttura richiesta) ed è usata la multipagina nativa di Streamlit; il menu automatico è nascosto (`client.showSidebarNavigation = false`) e ogni pagina chiama `ui.setup_page()`, che disegna un menu con etichette e icone in italiano (`st.page_link`), applica tema e stato in barra laterale e legge il link dimostrativo `?profilo=`.
- **Motivo:** una prima versione usava `st.navigation` in `app.py`. Verificando nel sorgente di Streamlit 1.67 (`PagesManager.uses_pages_directory`) è emerso che, se esiste la cartella `pages/`, il primo accesso diretto a una sottopagina dopo un avvio del server esegue il file della pagina senza passare da `app.py`: menu, stile e stato sparivano. È lo scenario tipico su Streamlit Community Cloud dopo un periodo di inattività, quando un visitatore apre un link diretto. Verificato con Playwright su un server appena avviato: con la soluzione attuale i link diretti funzionano.
- **Alternative scartate:** rinominare `pages/` (avrebbe risolto, ma violando la struttura richiesta); intervenire su API interne di Streamlit (fragile).

### 2026-11-29 · Report PDF con fpdf2 e grafici matplotlib
- **Scelta:** `fpdf2` per l'impaginazione e `matplotlib` per i grafici statici; font DejaVu Sans (già incluso in matplotlib) per gestire "€" e lettere accentate senza file aggiuntivi.
- **Motivo:** `kaleido` (export Plotly → PNG) nelle versioni recenti richiede un Chrome installato, assente su Streamlit Community Cloud. matplotlib è affidabile ovunque.
- **Alternative scartate:** reportlab (più verboso per lo stesso risultato), kaleido.

### 2026-11-29 · Palette dei grafici
- **Scelta:** colori fissi per classe di attivo e per strategia (portafoglio blu, benchmark arancio), validati con un controllo di distinguibilità anche per daltonismo; verde/rosso desaturato solo per guadagni/perdite e sempre accompagnati da segno o direzione della barra.
- **Motivo:** accessibilità di base: nessuna informazione affidata solo al colore.

### 2026-11-29 · Link dimostrativi e screenshot
- **Scelta:** il parametro `?profilo=Bilanciato` (o altro profilo) nell'URL attiva subito un profilo modello, così un recruiter può aprire direttamente backtest o simulazione senza compilare il questionario. Gli screenshot sono generati con Playwright usando il Chrome installato (`scripts/take_screenshots.py`); Playwright non è tra le dipendenze del progetto.
- **Alternative scartate:** obbligare sempre al questionario (più attrito per chi visita il portfolio); scaricare Chromium per Playwright (non necessario con Chrome presente).

### 2026-11-29 · Funzioni stretch in una pagina dedicata
- **Scelta:** stress test (parametrici e storici), frontiera efficiente e confronto tra profili sono nella pagina "Analisi avanzate" (`pages/7_Analisi_Avanzate.py`); scenari di mercato del Monte Carlo e salvataggio/caricamento JSON sono integrati nelle pagine Obiettivi, Report e Home.
- **Motivo:** mantenere lineare il flusso principale (profilo → portafoglio → backtest → obiettivi → report) e separare gli strumenti di approfondimento.
- **Nota sulla frontiera:** su dati 2014-2026 l'ottimizzazione in-sample porta il portafoglio "Bilanciato" a circa 40% azioni globali, 35% oro e 25% monetario, senza obbligazioni. Il risultato è mostrato volutamente come esempio dei limiti dell'ottimizzazione su dati storici, non come raccomandazione.

---

## Estensioni (29/11/2026, seconda iterazione)

### 2026-11-29 · Storia estesa dal 2000 (non dal 1999)
- **Scelta:** serie mensile da fine agosto 2000 ottenuta collegando a ciascun ETF, dal suo primo mese completo, un proxy convertito in euro: azionario globale 55% Vanguard 500 Index + 45% Vanguard Developed Markets; emergenti Vanguard Emerging Markets Stock Index; oro future COMEX (Yahoo Finance); governativi euro stimati dai rendimenti a 10 anni dei titoli di Stato dell'area euro (curva BCE dal 2004, benchmark BCE prima) con durata 7; corporate euro iShares € Corp Bond Large Cap dal 2008 e prima stima da rendimenti governativi con durata 4,5 e spread fisso 0,75 punti; monetario tasso interbancario OCSE a 3 mesi (FRED). Cambio EUR/USD di riferimento BCE di fine mese.
- **Motivo:** includere le crisi 2000-2002, 2008 e 2011, assenti dalla storia degli ETF. Il 1999 non è raggiungibile: l'unica serie gratuita e affidabile dell'oro (future su Yahoo) parte da agosto 2000.
- **Verifica:** nel periodo comune, correlazione mensile proxy/ETF tra 0,93 e 0,96 e tracking error annuo tra 0,2% e 4,5% (tabella nella pagina Metodologia). Una prima versione dei governativi basata solo sul benchmark mensile BCE aveva correlazione 0,59 con SEGA: per questo dal 2004 si usa la curva dei rendimenti BCE (correlazione 0,96).
- **Licenze:** Euribor sul portale BCE è di fonte Refinitiv: per il monetario si usa invece il tasso OCSE (CC BY 4.0). Dati BCE riutilizzabili con citazione della fonte.
- **Alternative scartate:** indici MSCI scaricati dal sito MSCI (redistribuzione non consentita); indice MSCI World di prezzo su Yahoo (senza dividendi, sottostima il rendimento di circa 2 punti l'anno); file mensile della Banca Mondiale per l'oro pre-2000 (medie mensili, URL instabile, dipendenza aggiuntiva).
- **Download:** `requests` (già presente come dipendenza di yfinance e Streamlit, ora esplicita) invece di `urllib`, che falliva la verifica TLS con il Python di uv.

### 2026-11-29 · Imposte italiane semplificate
- **Scelta:** regime amministrato con plusvalenze tassate alla vendita (26%, 12,5% per l'ETF sui titoli di Stato), costo medio ponderato, minusvalenze in uno "zainetto" valido 4 anni oltre l'anno di realizzo e compensabili solo con plusvalenze dell'ETC sull'oro (redditi diversi), bollo 0,20% annuo pagato dal portafoglio. Nel backtest l'imposta si paga a ogni ribilanciamento (calcolo a punto fisso: l'imposta dipende dalle vendite, che dipendono dall'imposta) e si mostra il valore netto in caso di liquidazione finale; nel Monte Carlo si usa l'aliquota media ponderata del portafoglio.
- **Semplificazioni dichiarate:** cedole degli ETF a distribuzione tassate alla vendita (prezzi rettificati) invece che all'incasso; i costi di transazione non entrano nella base imponibile. Interruttore disattivato di default, così i risultati restano confrontabili con l'avvertenza "senza imposte".

### 2026-11-29 · Ribilanciamento a bande di tolleranza
- **Scelta:** controllo a ogni fine mese; si ribilancia tutto il portafoglio ai pesi obiettivo solo se almeno una classe si discosta di più della banda (default ±5 punti percentuali, assoluti). Nuova scheda di confronto tra tutte le regole (operazioni, CAGR, volatilità, drawdown, costi e imposte, valore netto).
- **Alternative scartate:** bande relative (es. ±20% del peso) meno intuitive per pesi piccoli; ribilanciamento parziale fino al bordo della banda (più complesso da spiegare).

### 2026-11-29 · Fase di decumulo nel Monte Carlo
- **Scelta:** dopo l'accumulo, prelievo mensile netto in euro di oggi (rivalutato con l'inflazione per default) per N anni; il patrimonio che si azzera resta a zero. Il prelievo sostenibile con probabilità q è calcolato in modo esatto come quantile (1 − q) delle soglie min_t A_t / D_t di ciascun percorso, sfruttando la linearità del patrimonio rispetto al prelievo finché resta positivo. Con le imposte ogni prelievo è maggiorato di 1 / (1 − τ g), con g quota di plusvalenza all'inizio della fase (costante: con il costo medio un prelievo non la modifica).
- **Alternative scartate:** ricerca numerica del prelievo sostenibile (più lenta e approssimata).

### 2026-11-29 · Report di esempio con imposte e prelievi
- **Scelta:** `docs/sample_report.pdf` mostra il cliente fittizio con imposte attive e una fase di prelievo di 20 anni; la sezione "Rischi e avvertenze" non forza più un salto pagina se c'è spazio, così il report resta di 6 pagine.

### 2026-12-17 · Costruttore di portafogli liberi (azioni, ETF, ETC)
- **Scelta:** nuova pagina "Costruisci il portafoglio" con moduli dedicati (`universe.py`, `builder.py`, `suitability.py`). Il motore di backtest esistente è reso generico (TER, regole fiscali e imposte sui proventi per singolo strumento) invece di essere riscritto; i portafogli modello restano identici (tutti i test precedenti passano senza modifiche).
- **Motivo:** il motore lavorava già su colonne qualsiasi; erano legati alle 6 classi fisse solo TER, fisco, etichette e caricamento dati.
- **Alternative scartate:** generalizzare subito tutte le pagine (Monte Carlo, report) al portafoglio libero: rinviato, per non toccare il flusso principale già verificato.

### 2026-12-17 · Dati degli strumenti liberi
- **Scelta:** prezzi rettificati Yahoo Finance scaricati al momento (cache di 6 ore), convertiti in euro con il cambio Yahoo `EUR<valuta>=X` dello stesso giorno (riportato per al massimo 5 giorni festivi); valute in centesimi (GBp) gestite. Il periodo è quello comune a tutti gli strumenti, a mesi interi, e l'app dice quale strumento lo limita.
- **Verifica:** il 17/12/2026 ricerca e download funzionano per azioni italiane (ENI.MI, ISP.MI dal 1995), azioni USA (AAPL, in USD), ETF esteri (VWCE.DE) ed ETC (SGLD.MI). Le singole obbligazioni del MOT **non** sono su Yahoo (es. IT0005398406): escluse da questa fase.
- **Controllo di coerenza:** caricando nel costruttore i pesi del portafoglio modello si ottengono esattamente le stesse metriche del modello (scarto 0,0 punti).

### 2026-12-17 · Fisco degli strumenti liberi
- **Scelta:** aliquota 12,5% sulla quota di titoli di Stato indicata dall'utente, 26% sul resto; plusvalenze di azioni ed ETC = redditi diversi (compensano lo zainetto), plusvalenze di ETF = redditi di capitale (non compensano). Con le imposte attive dividendi e distribuzioni sono tassati all'incasso: rendimento da dividendo sul prezzo non rettificato del giorno prima × aliquota; per le azioni estere prima la ritenuta del paese d'origine (proposta 15% per le quotazioni USA, modificabile), poi il 26% sul netto.
- **Limiti dichiarati:** niente crediti d'imposta, rimborsi di ritenute eccedenti né trattamento dei proventi reinvestiti negli ETF ad accumulazione oltre alla tassazione alla vendita.

### 2026-12-17 · Verifica di coerenza con il profilo
- **Scelta:** sei regole trasparenti con esito "in linea / attenzione / non in linea": quota azionaria oltre il massimo del profilo (non in linea), volatilità storica fuori dall'intervallo (sopra: non in linea; sotto: attenzione), singola azione oltre 10% (attenzione) o 20% (non in linea), oltre 30% in meno di 10 azioni (attenzione), quota in valuta diversa dall'euro oltre una soglia per profilo (10% / 20% / 35% / 50% / 100%), meno di 5 anni di storia (attenzione).
- **Motivo:** le soglie su concentrazione, cambio e storia sono **ipotesi della demo**, dichiarate nell'app; la verifica non è una valutazione di adeguatezza MiFID.

### 2026-12-17 · Obbligazioni singole a prezzo teorico
- **Scelta:** prezzi delle singole obbligazioni stimati ogni giorno scontando cedole e rimborso sulla curva BCE dei titoli di Stato dell'area euro (parametri di Svensson giornalieri dal 06/09/2004, serie `YC/B.U2.EUR.4F.G_N_C.SV_C_YM.*`), più lo spread del paese emittente (rendimento a 10 anni mensile BCE, serie `IRS/M.<paese>.L.L40.CI.0000.EUR.N.Z`, meno il tasso a 10 anni della curva, interpolato) o uno spread di credito costante scelto dall'utente per le societarie. Istantanea in `data/sample/ecb_curve*.parquet`, aggiornata da `scripts/refresh_data.py`.
- **Motivo:** i prezzi giornalieri dei titoli del MOT non sono disponibili gratis (non su Yahoo). Una stima dichiarata è più utile di nessuna obbligazione e resta onesta se etichettata come tale ovunque (tabella, nome "(stima)", grafici, PDF).
- **Verifiche:** il tasso a 10 anni ricalcolato dai parametri coincide con quello pubblicato dalla BCE (scarto medio 0,0002 punti); un BTP teorico 2,8% 12/2028 confrontato con l'ETF iShares iBonds Dec 2028 Italy (28IY.MI), maggio 2024 – dicembre 2026: correlazione mensile 0,98, tracking error 0,5%, rendimento annuo 3,6% contro 3,2%.
- **Alternative scartate:** scraping dei prezzi da siti di borsa (fragile e di dubbia liceità); proxy con un ETF a scadenza (non esiste per ogni titolo); spread per scadenza (dati non disponibili gratis in modo affidabile).
- **Fisco:** cedole tassate all'incasso (12,5% Stato, 26% societarie), plusvalenze redditi diversi (compensano lo zainetto); disaggio di emissione non modellato.
- **Aggiornamento (2026-12-18):** spread uguale su tutte le scadenze e base delle societarie superati dalla voce «Obbligazioni più realistiche».

### 2026-12-17 · Monte Carlo e report del portafoglio libero
- **Scelta:** la simulazione degli obiettivi sul portafoglio libero ricampiona i suoi rendimenti mensili ed è disponibile solo con almeno 60 mesi di storia comune; sotto i 120 mesi l'app avvisa che il risultato è ottimistico. Imposte alla liquidazione con l'aliquota media ponderata degli strumenti.
- **Motivo:** in una prova con 38 mesi favorevoli la simulazione dava il 100% di probabilità di raggiungere l'obiettivo: un numero fuorviante per un cliente.
- **Report:** modulo `custom_report.py` con lo stesso stile del report dei modelli: composizione, verifica di coerenza, backtest (metriche principali) con confronto, obiettivi se simulati, rischi e metodologia, glossario esteso a prezzo teorico, duration e spread.

### 2026-12-17 · Verifica di ISIN e TER
- **Scelta:** ISIN e TER dei 6 ETF ricontrollati il 17/12/2026 sulle pagine prodotto degli emittenti (iShares/BlackRock, Invesco, DWS Xtrackers) e su fonti indipendenti (justETF, etfstream, test.de, ABN AMRO). Tutti i valori coincidono con quelli già in uso: SWDA 0,20%, EIMI 0,18%, SEGA 0,07%, IEAC 0,09%, SGLD 0,12%, XEON 0,10%. Il TER di EIMI, prima segnalato come non confermato, è letto direttamente sulla pagina iShares della classe USD ad accumulazione; l'ISIN IE00BKM4GZ66 compare nel nome del KID ufficiale.
- **Conseguenza:** le diciture "indicativo, da verificare" sono sostituite da una nota unica (`config.INSTRUMENT_DATA_NOTE`) con la data della verifica, usata da app e report. Resta l'avvertenza che i costi possono cambiare e che fa fede il KID più recente.

### 2026-12-17 · Report di esempio del portafoglio libero
- **Scelta:** `docs/sample_custom_report.pdf`, generato da `scripts/make_custom_sample_report.py` con dati reali: VWCE 35%, ENI 10%, oro fisico 10%, un BTP 3% 03/2034 teorico 30% e una societaria 2,5% 06/2031 teorica (+120 pb) 15%, profilo Bilanciato, imposte attive. Periodo 31/07/2019 – 30/11/2026.
- **Onestà sui dati:** le due obbligazioni sono titoli **illustrativi** senza ISIN, non emissioni reali, e sono etichettate "(stima)" ovunque.

### 2026-12-17 · Aggiornamento mensile automatico dei dati
- **Scelta:** workflow GitHub Actions `refresh-data.yml` il 2 di ogni mese (e a mano con *Run workflow*): esegue `scripts/refresh_data.py` (un nuovo tentativo dopo 5 minuti se fallisce), poi lint e l'intera suite di test **sui dati nuovi**, rigenera i report di esempio e fa commit di `data/sample/` e dei PDF come `github-actions[bot]`. Parte anche quando cambiano il workflow o lo script, per verificarli subito.
- **Motivo:** l'app pubblicata legge l'istantanea versionata (Streamlit Community Cloud non ha una cache persistente): senza aggiornamento i dati invecchiano di un mese ogni mese. I push fatti con il `GITHUB_TOKEN` non avviano la CI, quindi i controlli girano nello stesso workflow prima del commit.
- **Regole sui guasti:** se mancano i prezzi degli ETF non si salva nulla e il workflow fallisce (GitHub avvisa il proprietario); se manca solo la curva BCE o una fonte della storia estesa si tiene l'istantanea precedente di quella parte, con un avviso e un riepilogo nel job.
- **Ricarica nell'app:** i dati caricati restano in memoria per tutto il processo; la chiave della cache ora include una firma dei file (`data.snapshot_signature`: nome, dimensione, data di modifica), così l'app pubblicata usa i dati nuovi appena il servizio scarica il commit, senza riavvio. Verificato in locale: spostando la cache con il server acceso l'app passa da sola all'istantanea versionata.
- **Alternative scartate:** scaricare i dati a ogni avvio dell'app (lento, fragile se Yahoo limita le richieste dal cloud, e i numeri cambierebbero da un giorno all'altro senza traccia); un servizio esterno di pianificazione (un'altra dipendenza da gestire).

### 2026-12-18 · Obbligazioni più realistiche
- **Scelta:** lo spread di un paese sulla curva AAA della BCE (`YC/B.U2.EUR.4F.G_N_A.SV_C_YM.*`, giornaliera dal 2004, nuovo file `ecb_curve_aaa.parquet`) segue la distanza tra la curva di tutti i titoli di Stato e quella AAA: `s(t, m) = s10(t) · gap(t, m) / gap10_medio_mensile(t)`. `s10` è il rendimento a 10 anni del paese (BCE, mensile) meno il tasso AAA a 10 anni. Lo spread cambia così con la scadenza (un BTP a 2 anni paga meno di uno a 30) e giorno per giorno, mentre la media mensile a 10 anni resta uguale al dato BCE. Salvaguardie: con distanza tra le curve sotto 0,15 punti (2004-2008) il fattore di forma sfuma verso 1; i paesi sotto la curva AAA (Germania) hanno spread costante; fattore di forma limitato a 3. Le societarie passano dalla curva media alla curva AAA più lo spread scelto, come si fa di solito con lo spread sul Bund.
- **Convenzioni di mercato:** prezzo secco = tel quel meno rateo (ACT/ACT ICMA, convenzione dei BTP); prima cedola ridotta in proporzione se il titolo nasce tra due date di stacco; cedole anche trimestrali; rendimento netto a scadenza con 12,5% o 26% su cedole (la prossima solo per la parte maturata dopo l'acquisto) e sul guadagno tra prezzo secco e 100; spread in punti base sulla curva AAA alla scadenza del titolo, mostrato in app e PDF.
- **Motivo:** con lo spread a 10 anni applicato a tutte le scadenze i BTP brevi avevano un rendimento troppo alto e quelli lunghi troppo basso; inoltre lo spread interpolato da dati mensili non reagiva alle tensioni giornaliere. Controlli sul BTP a 2 anni (tasso del modello in capitalizzazione annua): il 25/11/2011 il mercato chiuse intorno al 7,8% (Bloomberg, ripreso dalla stampa), il modello nuovo dà 7,73% contro 6,27% del precedente; tra il 28 e il 29/05/2018 il rendimento passò dallo 0,87% a circa 2,7% in giornata, il modello nuovo va da 1,32% a 2,39%, il precedente da 1,21% a 1,55% (il salto è colto meglio, ma non per intero, e il livello prima della crisi resta un po' alto perché lo spread a 10 anni è mensile).
- **Verifica** (`scripts/validate_bonds.py`, ETF al lordo del TER, mesi interi maggio 2024 – novembre 2026): BTP teorico 2,8% 12/2028 contro 28IY.MI: rendimento annuo 3,28% contro 3,30% dell'ETF (3,46% con il modello precedente), correlazione settimanale da 0,82 a 0,84, mensile 0,98 (tracking error mensile da 0,5% a 0,6%). Due BTP teorici a circa 10 anni contro BTP10.MI: scarto annuo da −0,33 e −0,47 a −0,27 e −0,30 punti, correlazione settimanale da 0,94-0,95 a 0,95-0,96, mensile 0,98. Lo scarto residuo sui 10 anni dipende anche dal fatto che l'ETF ha durata costante mentre il titolo del modello si accorcia.
- **Alternative scartate:** curve dei singoli paesi (non pubblicate gratis dalla BCE né da Eurostat; fonti nazionali diverse e fragili); rendimenti giornalieri per paese di Eurostat (non più diffusi); spread creditizi storici per le societarie (serie gratuite troppo corte o non disponibili): resta uno spread costante, dichiarato come ipotesi. Il modello precedente resta come ripiego se un'istantanea non contiene la curva AAA.
- **Da fare in futuro:** BTP indicizzati all'inflazione (servono rendimenti reali, non gratuiti) e a cedole crescenti con premio fedeltà (BTP Valore).

### 2026-12-18 · Codice nuovo senza riavviare l'app
- **Problema:** dopo il collegamento di GitHub, Streamlit Community Cloud scarica da solo i commit, ma il server resta acceso: le pagine vengono rilette dal disco a ogni esecuzione, i moduli di `src/cpb` no. Subito dopo il push delle obbligazioni per scadenza, la pagina nuova chiamava il vecchio `bonds.describe` e l'aggiunta di un BTP dava `KeyError: 'clean'`.
- **Scelta:** `cpb/__init__.py` salva all'importazione una firma dei file del pacchetto (nome, dimensione, data di modifica); `ui.setup_page`, chiamata per prima da ogni pagina, la confronta con quella attuale. Se è cambiata toglie i moduli `cpb` da `sys.modules`, svuota le cache di Streamlit (possono contenere oggetti delle classi vecchie) e riesegue la pagina, che importa il codice nuovo. Le obbligazioni già nella tabella di una sessione aperta, create con la classe `BondSpec` precedente, vengono ricostruite con quella nuova (`builder.bond_spec`).
- **Verifica:** test automatici (firma, ricarica, ricostruzione) e prova sul server locale acceso: modificata un'etichetta in `bonds.py`, alla successiva interazione la pagina l'ha mostrata senza riavvio e il BTP già inserito è stato analizzato senza errori.
- **Limite:** la prima volta serve comunque un riavvio, perché il server in esecuzione non contiene ancora questo meccanismo. Gli altri oggetti in sessione (risultato del questionario) sono letti per attributo e non hanno bisogno di conversioni.
