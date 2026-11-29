"""Streamlit page: data sources, formulas, assumptions, limits and legal disclaimer."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd
import streamlit as st

from cpb import config, profiling, ui
from cpb.formatting import fmt_date, fmt_pct, fmt_years

ui.setup_page("Metodologia e limiti")
ui.page_header(
    "Metodologia e limiti",
    "Fonti, formule e ipotesi: che cosa calcola l'app e che cosa non può dire.",
)
md = ui.market_data()
ui.data_notice(md)

tabs = st.tabs(
    ["Dati", "Profilazione", "Metriche", "Backtest", "Monte Carlo", "Limiti", "Disclaimer"]
)

with tabs[0]:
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
            "TER indicativo": fmt_pct(i.ter, 2),
            "Primo prezzo": fmt_date(md.metadata.first_dates.get(k)),
        }
        for k, i in config.INSTRUMENTS.items()
    ]
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.caption(
        "ISIN verificati su fonti pubbliche il 29/11/2026; TER indicativi, da verificare sul KID "
        "dell'emittente (per EIMI il TER non è stato confermato da una fonte pubblica)."
    )
    if md.metadata.notes:
        with st.expander("Note dell'ultimo aggiornamento dati"):
            for note in md.metadata.notes:
                st.markdown(f"- {note}")

with tabs[1]:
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

with tabs[2]:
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

with tabs[3]:
    st.markdown(
        f"""
- **Pesi costanti** con ribilanciamento ad anniversario (annuale, semestrale, trimestrale) o
  nessuno (*buy & hold*). Gli eventi avvengono l'ultimo giorno di borsa del mese.
- **Costi di transazione** in punti base sul controvalore negoziato: acquisto iniziale,
  versamenti del PAC e operazioni di ribilanciamento (default {config.DEFAULT_TC_BPS:.0f} pb).
- **TER**: i prezzi degli ETF sono già al netto del TER, che matura giornalmente nel NAV. Per
  evitare un doppio conteggio non viene sottratto di default; lo si può sottrarre come stress
  prudenziale. Una **commissione annua aggiuntiva** (es. consulenza) può essere applicata
  pro-rata giornaliero sui giorni di calendario.
- **Versamenti periodici (PAC)** investiti ai pesi obiettivo a fine mese. Le metriche usano
  rendimenti *time-weighted*, che non dipendono dai versamenti.
- **Non considerati**: imposte (in Italia il 26% sulle plusvalenze e il 12,5% sulla quota di
  titoli di Stato), bollo, spread denaro-lettera, slippage, rischio di liquidità e di
  controparte, tracking difference rispetto agli indici.
- **Backtest ≠ previsione**: mostra che cosa sarebbe successo con regole fissate oggi su un
  passato noto (rischio di *hindsight bias*). Non dice nulla di certo sul futuro.
"""
    )

with tabs[4]:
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
"""
    )

with tabs[5]:
    st.markdown(
        """
- **Storia breve**: circa 12 anni, vincolati dall'ETF più recente (oro, novembre 2014). Il
  periodo è stato eccezionale per azioni globali e oro e pessimo per le obbligazioni euro nel
  2022: anche il portafoglio Prudente ha avuto un drawdown superiore al 12%.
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
- **Nessuna imposta** e nessun costo di consulenza nel default.
"""
    )

with tabs[6]:
    st.warning(config.DISCLAIMER, icon=":material/gavel:")
    st.markdown(
        f"Strumenti e marchi citati appartengono ai rispettivi proprietari e sono usati solo a "
        f"scopo illustrativo. Progetto realizzato da [{config.AUTHOR}]({config.AUTHOR_LINKEDIN})."
    )
