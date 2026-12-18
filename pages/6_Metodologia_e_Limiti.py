"""Streamlit page: data sources, formulas, assumptions, limits and legal disclaimer."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd
import streamlit as st

from cpb import config, history, profiling, ui
from cpb.formatting import fmt_date, fmt_num, fmt_pct, fmt_years

ui.setup_page("Metodologia e limiti")
ui.page_header(
    "Metodologia e limiti",
    "Fonti, formule e ipotesi: che cosa calcola l'app e che cosa non può dire.",
)
md = ui.market_data()
ui.data_notice(md)

tabs = st.tabs(
    [
        "Dati",
        "Storia estesa",
        "Profilazione",
        "Metriche",
        "Backtest",
        "Imposte",
        "Monte Carlo",
        "Portafoglio libero",
        "Limiti",
        "Disclaimer",
    ]
)
(
    TAB_DATA,
    TAB_EXT,
    TAB_PROF,
    TAB_METRICS,
    TAB_BT,
    TAB_TAX,
    TAB_MC,
    TAB_FREE,
    TAB_LIMITS,
    TAB_LEGAL,
) = tabs

with TAB_DATA:
    st.markdown(
        f"""
**Fonte.** Prezzi giornalieri di chiusura da Yahoo Finance (libreria `yfinance`), listino
Borsa Italiana (suffisso `.MI`), valuta EUR. Il dataset in uso è
{"**SINTETICO** (solo per test)" if md.is_synthetic else "reale"} ed è stato aggiornato il
{fmt_date(md.metadata.updated_at[:10])}. Per aggiornarlo: `python scripts/refresh_data.py`.

**Prezzi rettificati.** Si usa la chiusura *rettificata* per dividendi e frazionamenti. Per gli
ETF **ad accumulazione** (SWDA, EIMI, XEON) i proventi sono reinvestiti dal fondo e il prezzo
rettificato coincide con quello di mercato. Per gli ETF **a distribuzione** (SEGA, IEAC) le
cedole vengono pagate agli investitori: la rettifica le "reinveste" nella serie storica, così il
rendimento calcolato approssima il **rendimento totale**. Senza rettifica il rendimento delle
obbligazioni sarebbe sottostimato di 1-2 punti l'anno. L'ETC sull'oro (SGLD) non distribuisce
proventi.

**Validazione.** Date ordinate e senza duplicati; prezzi ≤ 0 scartati; buchi fino a
{config.MAX_FFILL_DAYS} giorni riempiti con l'ultimo prezzo disponibile; segnalazione delle
variazioni giornaliere superiori al {fmt_pct(config.JUMP_THRESHOLD, 0)}
(trovate: {len(md.validation.jumps)}).

**Periodo comune.** Le serie sono allineate sul periodo in cui tutti gli strumenti hanno un
prezzo (dal {fmt_date(md.common_start)}) e tagliate a mesi completi:
{fmt_date(md.start)} – {fmt_date(md.end)}, {fmt_years(md.n_years)}. La storia è breve
rispetto ai cicli di mercato e non include, ad esempio, la crisi del 2008 o quella del debito
sovrano del 2011.
"""
    )
    rows = [
        {
            "Classe di attivo": config.ASSET_CLASS_LABELS[k],
            "Strumento": i.name,
            "Ticker": i.ticker,
            "ISIN": i.isin,
            "Proventi": i.distribution,
            "TER": fmt_pct(i.ter, 2),
            "Primo prezzo": fmt_date(md.metadata.first_dates.get(k)),
        }
        for k, i in config.INSTRUMENTS.items()
    ]
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.caption(config.INSTRUMENT_DATA_NOTE)
    if md.metadata.notes:
        with st.expander("Note dell'ultimo aggiornamento dati"):
            for note in md.metadata.notes:
                st.markdown(f"- {note}")

with TAB_EXT:
    st.markdown(
        """
La storia degli ETF comincia tra il 2008 e il 2014. Per includere la **bolla dot-com
(2000-2002)**, la **crisi finanziaria del 2008** e la **crisi del debito sovrano del 2011**,
ogni classe di attivo è estesa all'indietro con un *proxy* e collegata all'ETF reale dal suo
primo mese completo. La serie estesa è **mensile** e parte da **fine agosto 2000**: per l'oro
non sono disponibili prezzi gratuiti e affidabili prima di quella data (per questo non si
parte dal 1999).

- **Azionario globale**: 55% Vanguard 500 Index + 45% Vanguard Developed Markets Index
  (rendimento totale in dollari), convertiti in euro con il cambio di riferimento BCE.
- **Azionario emergenti**: Vanguard Emerging Markets Stock Index (USD → EUR).
- **Governativi euro**: rendimento stimato dai tassi a 10 anni dei titoli di Stato dell'area
  euro (curva BCE dal 2004, benchmark BCE prima): r = y₋₁/12 − 7 · Δy (durata 7 anni).
- **Corporate euro**: iShares € Corp Bond Large Cap dal 2008; prima la stessa stima dei
  governativi con durata 4,5 e uno spread fisso di 0,75 punti (nessun rischio di spread
  modellato prima del 2008).
- **Oro**: future COMEX in dollari convertiti in euro.
- **Monetario**: tasso interbancario a 3 mesi dell'area euro (OCSE, tramite FRED).

La tabella misura quanto ogni proxy segue il suo ETF nel periodo in cui esistono entrambi.
"""
    )
    ext_md = ui._load_market_data("extended")
    info = history.extended_info(ext_md) if ext_md is not None else None
    if info is None:
        st.info(
            "Le fonti della storia estesa non sono disponibili: esegui "
            "`python scripts/refresh_data.py`."
        )
    else:
        table = info.table().drop(columns=["Proxy prima dell'ETF"])
        table["Correlazione mensile"] = table["Correlazione mensile"].map(lambda v: fmt_num(v, 2))
        table["Tracking error annuo"] = table["Tracking error annuo"].map(fmt_pct)
        table["Differenza di rendimento annuo"] = table["Differenza di rendimento annuo"].map(
            lambda v: fmt_pct(v, 1, sign=True)
        )
        st.dataframe(table, hide_index=True, width="stretch")
        st.caption(
            f"Storia estesa: {fmt_date(ext_md.start)} – {fmt_date(ext_md.end)} "
            f"({len(ext_md.monthly_returns)} mesi). Fonti: Yahoo Finance, Banca centrale europea "
            "(data-api.ecb.europa.eu), OCSE via FRED. Una correlazione alta non elimina le "
            "differenze di livello: i risultati prima degli ETF sono indicativi."
        )

with TAB_TAX:
    st.markdown(
        """
Le imposte sono **facoltative** (interruttore nelle pagine Backtest e Obiettivi) e seguono
una versione **semplificata** del regime amministrato italiano:

- **Aliquote**: 26% sulle plusvalenze; **12,5%** per l'ETF sui titoli di Stato dell'area euro
  (emittenti in *white list*).
- **Quando**: le plusvalenze sono tassate quando si vende, cioè nei ribilanciamenti; alla fine
  si mostra anche l'imposta che si pagherebbe vendendo tutto (*valore netto se liquidato*).
- **Base di costo**: costo medio ponderato di ogni posizione.
- **Minusvalenze**: per gli ETF le plusvalenze sono *redditi di capitale* e non si compensano
  con le perdite. Le minusvalenze (*redditi diversi*) finiscono in uno "zainetto fiscale"
  utilizzabile per 4 anni oltre quello di realizzo, qui solo contro le plusvalenze dell'**ETC
  sull'oro** (anch'esse *redditi diversi*).
- **Imposta di bollo**: 0,20% annuo sul valore del portafoglio, addebitata a fine anno (e pro
  rata alla fine del periodo) e pagata vendendo una quota del portafoglio.

Semplificazioni: le cedole degli ETF a distribuzione sono trattate come reinvestite e tassate
alla vendita (in realtà sono tassate all'incasso); i costi di transazione non riducono la base
imponibile; nel Monte Carlo si usa un'aliquota media del portafoglio. Non è una consulenza
fiscale.
"""
    )

with TAB_PROF:
    st.markdown(
        """
Il questionario ha **8 domande** a risposta chiusa. Ogni risposta vale da 0 a 100 punti e
alimenta una delle due componenti:

- **Tolleranza al rischio** (disponibilità psicologica): obiettivo (35%), reazione a una
  perdita del 20% (40%), esperienza (25%).
- **Capacità di sostenere perdite** (condizione oggettiva): orizzonte (30%), età (15%), quota
  del patrimonio investita (20%), stabilità del reddito (20%), esigenze di liquidità (15%).

Il **punteggio complessivo** è il minimo delle due componenti, quindi il profilo è sempre il
più prudente tra tolleranza e capacità. Soglie: 0-20 Prudente, 20-40 Moderato, 40-60
Bilanciato, 60-80 Dinamico, 80-100 Aggressivo.

**Vincoli prudenziali** (prevale il più restrittivo): orizzonte inferiore a 3 anni o liquidità
richiesta oltre il 50% → al massimo Moderato; orizzonte 3-5 anni o liquidità 20-50% → al
massimo Bilanciato; investimento oltre il 75% del patrimonio oppure reddito incerto → al
massimo Bilanciato (entrambi → Moderato); nessuna esperienza → al massimo Bilanciato.

Non è un test di adeguatezza MiFID: mancano, tra l'altro, la verifica della conoscenza di
specifici strumenti, la situazione finanziaria completa e la documentazione del rapporto.
"""
    )
    rows = [
        {
            "Domanda": q.text,
            "Componente": q.dimension,
            "Peso": fmt_pct(q.weight, 0),
            "Risposte (punti)": " · ".join(f"{o.label} ({o.points})" for o in q.options),
        }
        for q in profiling.QUESTIONS
    ]
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    spec_rows = [
        {
            "Profilo": s.name,
            "Volatilità indicativa": f"{fmt_pct(s.vol_min, 0)}–{fmt_pct(s.vol_max, 0)}",
            "Quota azionaria massima": fmt_pct(s.max_equity, 0),
        }
        for s in config.PROFILE_SPECS.values()
    ]
    st.dataframe(pd.DataFrame(spec_rows), hide_index=True, width="stretch")

with TAB_METRICS:
    st.markdown("Le metriche usano rendimenti **mensili** *time-weighted* (r) salvo dove indicato.")
    st.markdown("**Rendimento annuo composto (CAGR)**, su giorni di calendario:")
    st.latex(r"\text{CAGR} = \left(\frac{V_{fine}}{V_{inizio}}\right)^{365{,}25/\text{giorni}} - 1")
    st.markdown("**Volatilità annualizzata** (deviazione standard campionaria):")
    st.latex(r"\sigma = \sqrt{12}\cdot \operatorname{dev.std}(r_t)")
    st.markdown("**Indice di Sharpe**, con tasso privo di rischio mensile $r_f$:")
    st.latex(r"S = \sqrt{12}\cdot\frac{\overline{r_t - r_f}}{\operatorname{dev.std}(r_t - r_f)}")
    st.markdown("**Indice di Sortino** (solo la volatilità al ribasso):")
    st.latex(
        r"\text{Sortino} = \frac{12\cdot\overline{r_t - r_f}}"
        r"{\sqrt{12}\cdot\sqrt{\tfrac{1}{n}\sum_t \min(r_t - r_f, 0)^2}}"
    )
    st.markdown("**Drawdown** (su valori giornalieri) e **massimo drawdown**:")
    st.latex(r"DD_t = \frac{V_t}{\max_{s \le t} V_s} - 1, \qquad MDD = \min_t DD_t")
    st.markdown(
        "Si riportano la data del picco, del minimo e del recupero (primo giorno in cui si "
        "torna al picco). **Calmar** = CAGR / |MDD|."
    )
    st.markdown("**VaR e CVaR storici al 95%** (mensili, espressi come perdita positiva):")
    st.latex(
        r"\text{VaR}_{95\%} = -q_{5\%}(r_t), \qquad "
        r"\text{CVaR}_{95\%} = -\,\mathbb{E}\left[r_t \mid r_t \le q_{5\%}\right]"
    )
    st.markdown(
        "**Rendimenti mobili** a 1 e 3 anni (annualizzati), **correlazioni** di Pearson sui "
        "rendimenti mensili, **rendimento money-weighted** (IRR) per i piani con versamenti. "
        "Il tasso privo di rischio di default è il rendimento composto del monetario euro "
        "(XEON) nel periodo."
    )
    st.info(
        "Perché rendimenti mensili? Sulle quotazioni milanesi gli ETF su azioni estere mostrano "
        "rumore giornaliero dovuto allo sfasamento orario tra mercati: la volatilità giornaliera "
        "annualizzata di SWDA è circa 15,8% contro 13,4% su base mensile."
    )

with TAB_BT:
    st.markdown(
        f"""
- **Pesi costanti** con ribilanciamento ad anniversario (annuale, semestrale, trimestrale),
  **a bande di tolleranza** o nessuno (*buy & hold*). Gli eventi avvengono l'ultimo giorno di
  borsa del mese. Con le bande, a ogni fine mese si controllano i pesi e si ribilancia solo se
  almeno una classe si scosta dal suo obiettivo di più della banda (es. ±5 punti percentuali):
  meno operazioni, meno costi e, con le imposte, meno plusvalenze realizzate.
- **Costi di transazione** in punti base sul controvalore negoziato: acquisto iniziale,
  versamenti del PAC e operazioni di ribilanciamento (default {config.DEFAULT_TC_BPS:.0f} pb).
- **TER**: i prezzi degli ETF sono già al netto del TER, che matura giornalmente nel NAV. Per
  evitare un doppio conteggio non viene sottratto di default; lo si può sottrarre come stress
  prudenziale. Una **commissione annua aggiuntiva** (es. consulenza) può essere applicata
  pro-rata giornaliero sui giorni di calendario.
- **Versamenti periodici (PAC)** investiti ai pesi obiettivo a fine mese. Le metriche usano
  rendimenti *time-weighted*, che non dipendono dai versamenti.
- **Imposte**: facoltative, con regole italiane semplificate (scheda *Imposte*).
- **Non considerati**: spread denaro-lettera, slippage, rischio di liquidità e di controparte,
  tracking difference rispetto agli indici.
- **Backtest ≠ previsione**: mostra che cosa sarebbe successo con regole fissate oggi su un
  passato noto (rischio di *hindsight bias*). Non dice nulla di certo sul futuro.
"""
    )

with TAB_MC:
    st.markdown(
        """
- **Rendimenti mensili simulati** per 10.000 percorsi, completamente vettorializzati, con seme
  casuale fisso (risultati riproducibili).
- **Bootstrap a blocchi circolare** (default): blocchi di 12 mesi consecutivi della storia del
  portafoglio. *Pro*: rispetta code grasse, correlazioni e parte della dipendenza temporale.
  *Contro*: può solo ricombinare il passato; con poco più di 140 mesi di storia la varietà di
  scenari è limitata.
- **Normale multivariata**: media e covarianza storiche. Per un portafoglio a pesi costanti
  equivale a estrarre il rendimento del portafoglio da N(w'μ, w'Σw). *Pro*: semplice e liscia.
  *Contro*: sottostima gli eventi estremi.
- **Prudenza**: haircut annuo h sul rendimento: (1 + r) / (1 + h)^(1/12) − 1; moltiplicatore k
  della volatilità: r' = media + k (r − media). Scenari: Prudente (h = 2,5 punti, k = 1,2),
  Base (h = 1 punto), Favorevole (h = 0).
- **Patrimonio**: W_t = W_(t−1) (1 + r_t) + versamento. **Valori reali**: divisi per
  (1 + inflazione)^(t/12). **Probabilità di successo**: quota di percorsi con W_T ≥ obiettivo
  (nominale) o W_T / (1 + π)^T ≥ obiettivo (reale). **Shortfall atteso**: media di W_T nel 5%
  peggiore dei percorsi.
- **Versamento necessario**: poiché W_T = W_0 · G_T + C · A_T è lineare nel versamento C, la
  probabilità cresce con C e si trova il minimo C che raggiunge la probabilità obiettivo per
  bisezione.
- **Fase di prelievo (decumulo)**: dopo l'accumulo si preleva ogni mese un importo netto in
  euro di oggi, eventualmente rivalutato con l'inflazione; il patrimonio che si azzera resta a
  zero. Finché il patrimonio è positivo vale W_t = A_t − X · D_t (A_t: patrimonio senza
  prelievi, D_t: valore dei prelievi unitari), quindi il prelievo massimo sostenibile di ogni
  percorso è min_t A_t / D_t e il prelievo sostenibile con probabilità q è il quantile
  (1 − q) di questi valori: un calcolo esatto, senza ricerca numerica.
- **Imposte (facoltative)**: bollo 0,20% annuo sottratto ai rendimenti mensili; imposta sulla
  plusvalenza all'aliquota media del portafoglio sul valore finale, W − τ · max(W − versato, 0);
  nei prelievi si vende di più per pagare l'imposta sulla quota di plusvalenza presente
  all'inizio della fase.
"""
    )

with TAB_FREE:
    st.markdown(
        """
La pagina **Costruisci il portafoglio** analizza un portafoglio scelto liberamente, con lo
stesso motore di backtest dei portafogli modello.

**Strumenti quotati** (azioni, ETF, ETC): prezzi rettificati Yahoo Finance scaricati al
momento, convertiti in euro con il cambio Yahoo `EUR<valuta>=X` dello stesso giorno (al
massimo 5 giorni di riporto per le festività). Tipo e categoria sono proposti dal nome e
vanno controllati. Il periodo è quello comune a tutti gli strumenti.

**Obbligazioni singole** (BTP, Bund, OAT, Bonos, societarie in euro): non esistono prezzi
gratuiti, quindi il prezzo è **stimato**.

1. La BCE pubblica ogni giorno dal settembre 2004 i sei parametri del modello di Svensson
   per due curve dei titoli di Stato dell'area euro, quella di **tutti i titoli** (media) e
   quella dei soli titoli con **rating AAA** (vicina al Bund): per ogni scadenza $m$ il
   tasso zero coupon (composto in continuo) è
"""
    )
    st.latex(
        r"z(m)=\beta_0+\beta_1 F_1(m)+\beta_2\left(F_1(m)-e^{-m/\tau_1}\right)"
        r"+\beta_3\left(F_2(m)-e^{-m/\tau_2}\right)"
    )
    st.latex(r"F_k(m)=\frac{1-e^{-m/\tau_k}}{m/\tau_k}")
    st.markdown(
        r"""
2. **Spread del paese, diverso per scadenza**: la distanza tra le due curve,
   $g_t(m)=z^{media}_t(m)-z^{AAA}_t(m)$, misura ogni giorno il premio per il rischio
   sovrano dell'area euro a ogni scadenza. Lo spread del paese sulla curva AAA si muove
   con essa: $s_t(m)=s^{10}_t\cdot g_t(m)/\bar g^{10}_t$, dove $s^{10}_t$ è il
   rendimento a 10 anni del paese (statistica mensile BCE) meno il tasso AAA a 10 anni e
   $\bar g^{10}_t$ la media mensile della distanza a 10 anni, entrambi collocati a metà
   mese e interpolati giorno per giorno. Così un BTP a 2 anni paga meno spread di uno a 30
   e lo spread reagisce alle tensioni giornaliere, mentre la media mensile a 10 anni
   coincide con il dato BCE. Salvaguardie: quando la distanza tra le curve è troppo piccola
   per leggerne la forma (2004-2008) lo spread torna uguale su tutte le scadenze; i paesi
   che rendono meno della curva AAA (Germania) hanno uno spread costante; il fattore di
   forma è limitato a 3. Gli altri Stati dell'area euro usano la curva media; le
   **societarie** la curva AAA più uno spread di credito costante scelto dall'utente
   (un'ipotesi, dichiarata).
3. **Prezzo tel quel** = somma dei flussi (cedole e rimborso a 100) scontati:
   $P_t=\sum_i CF_i\,e^{-(z^{AAA}_t(m_i)+s_t(m_i))\,m_i}$. Il **prezzo secco**, quello
   quotato in borsa, toglie il **rateo** maturato dall'ultima cedola (ACT/ACT, la
   convenzione dei BTP); se il titolo nasce tra due date di stacco la prima cedola è
   ridotta in proporzione. Le cedole incassate sono reinvestite nel titolo; con le imposte
   attive sono tassate all'incasso (12,5% per i titoli di Stato, 26% per le societarie).
   Il **rendimento netto** a scadenza applica la stessa aliquota alle cedole (la prossima
   solo per la parte maturata dopo l'acquisto) e al guadagno tra prezzo secco e 100.
4. **Verifica** (`scripts/validate_bonds.py`, maggio 2024 – novembre 2026, mesi interi):
   confronto con due ETF che detengono BTP, iShares iBonds Dec 2028 Italy (28IY) e Amundi
   Italy BTP 10Y (BTP10), al lordo dei loro costi. Un BTP teorico 2,8% 12/2028 rende il
   3,28% l'anno contro il 3,30% dell'ETF (3,46% con lo spread uguale su tutte le
   scadenze); sui 10 anni lo scarto scende da circa −0,4 a −0,3 punti l'anno (l'ETF ha
   durata costante, il titolo del modello si accorcia). Correlazione dei rendimenti mensili
   0,98, settimanali da 0,82 a 0,84 sul 2028 e da 0,94-0,95 a 0,95-0,96 sui 10 anni; il
   tracking error mensile sul 2028 sale invece da 0,5% a 0,6% annuo.
   Ricalcolando il tasso a 10 anni dai parametri si ottengono i valori pubblicati dalla BCE
   (scarto medio 0,0002 punti).

**Limiti delle stime**: lo spread di ogni paese segue la forma media del rischio sovrano
dell'area euro, non la curva propria dell'emittente; nessun effetto di liquidità o di
emissione benchmark; rischio di credito della societaria fermo allo spread scelto; solo
cedole fisse con rimborso a scadenza (esclusi indicizzati, callable, step-up, zero coupon
con disaggio); imposte semplificate (niente disaggio di emissione); la storia parte dalla
data di emissione e non prima del 2004.

**Verifica di coerenza con il profilo**: quota azionaria oltre il massimo del profilo,
volatilità fuori dall'intervallo, singola azione o obbligazione societaria oltre il 10%
(attenzione) o il 20% (non in linea), oltre il 30% in meno di 10 azioni, quota in valuta
estera oltre una soglia per profilo, meno di 5 anni di storia. Le soglie su concentrazione,
cambio e storia sono ipotesi della demo.

**Simulazione degli obiettivi**: bootstrap a blocchi dei rendimenti mensili del portafoglio
libero, solo con almeno 5 anni di storia comune (con meno anni, pochi anni favorevoli
renderebbero l'obiettivo quasi certo). Con le imposte attive si usa l'aliquota media
ponderata sulle plusvalenze.
"""
    )

with TAB_LIMITS:
    st.markdown(
        """
- **Storia breve**: con i soli ETF circa 12 anni, vincolati dall'ETF più recente (oro,
  novembre 2014). Il periodo è stato eccezionale per azioni globali e oro e pessimo per le
  obbligazioni euro nel 2022: anche il portafoglio Prudente ha avuto un drawdown superiore al
  12%. La **storia estesa** arriva al 2000, ma prima degli ETF usa proxy (scheda dedicata).
- **Correlazioni instabili**: cambiano nelle crisi; nel 2022 azioni e obbligazioni sono scese
  insieme.
- **Rischio di cambio**: gli ETF sono quotati in euro, ma i sottostanti azionari e l'oro sono
  denominati in altre valute. Il prezzo in euro incorpora le variazioni dei cambi: il rischio
  esiste, anche se non è modellato a parte.
- **Rischi non modellati**: liquidità, controparte (rilevante per l'ETF sintetico monetario e
  per l'ETC sull'oro), rischio emittente, eventi estremi fuori campione.
- **Dati pubblici**: Yahoo Finance può contenere errori o prezzi mancanti; i controlli
  automatici riducono ma non eliminano il rischio.
- **Ottimizzazione** (analisi avanzate): frontiera di Markowitz su medie e covarianze
  storiche, solo posizioni lunghe e pesi min/max per classe. I pesi ottimi su dati storici
  sono instabili e sensibili alle stime dei rendimenti attesi: nel periodo analizzato
  l'ottimizzatore concentra il portafoglio su oro e azioni globali ed elimina le obbligazioni.
- **Stress test** (analisi avanzate): shock istantanei ipotetici; l'impatto sulle
  obbligazioni usa la durata modificata (ΔP/P ≈ −durata × Δtasso) con durate ipotetiche di
  7 anni (governativi) e 4,5 anni (corporate), senza convessità. Gli episodi storici
  riapplicano i rendimenti reali di finestre passate (Covid 2020, rialzo dei tassi 2022,
  fine 2018) con pesi fermi durante l'episodio.
- **Imposte semplificate** e disattivate di default; nessun costo di consulenza nel default.
"""
    )

with TAB_LEGAL:
    st.warning(config.DISCLAIMER, icon=":material/gavel:")
    st.markdown(
        f"Strumenti e marchi citati appartengono ai rispettivi proprietari e sono usati solo a "
        f"scopo illustrativo. Progetto realizzato da [{config.AUTHOR}]({config.AUTHOR_LINKEDIN})."
    )
