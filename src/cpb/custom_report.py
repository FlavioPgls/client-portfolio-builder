"""PDF report of a custom portfolio built by the user (stocks, ETFs, ETCs, single bonds).

Same look as the model-portfolio report (``cpb.report``): cover, composition, coherence with
the profile, backtest against the model portfolio, optional goal simulation, risks and
methodology, glossary and legal notice.
"""

from __future__ import annotations

import io
import math
from dataclasses import dataclass
from datetime import date

import matplotlib.pyplot as plt

from cpb import charts, config, metrics
from cpb.analysis import GoalAnalysis, plain_language_summary
from cpb.builder import BuilderResult
from cpb.formatting import fmt_date, fmt_eur, fmt_num, fmt_pct, fmt_years
from cpb.report import (
    _EUR_FMT,
    _PCT_FMT,
    GLOSSARY,
    MUTED_RGB,
    NAVY_RGB,
    _png,
    _ReportPDF,
    _setup_matplotlib,
    _source,
    chart_fan,
)
from cpb.universe import BOND_KIND, KINDS

SOURCE = "Fonte: elaborazioni su prezzi Yahoo Finance in euro e curva dei rendimenti BCE"
PDF_METRICS: tuple[str, ...] = (
    "Valore finale",
    "Capitale versato",
    "Rendimento annuo composto (CAGR)",
    "Volatilità annua",
    "Indice di Sharpe",
    "Massimo drawdown",
    "Recupero del picco",
    "VaR storico 95% (mensile)",
    "Miglior anno solare",
    "Peggior anno solare",
    "Costi di transazione totali",
    "Imposte pagate sui ribilanciamenti",
    "Imposte su dividendi e cedole",
    "Imposta di bollo pagata",
    "Valore netto se liquidato",
)
STATUS_TEXT = {"ok": "In linea", "warning": "Attenzione", "fail": "Non in linea"}
STATUS_RGB = {"ok": (27, 122, 74), "warning": (176, 110, 0), "fail": (180, 35, 24)}

EXTRA_GLOSSARY: tuple[tuple[str, str], ...] = (
    (
        "Prezzo teorico",
        "Valore di un'obbligazione stimato scontando cedole e rimborso sulla curva dei "
        "rendimenti: non è un prezzo di mercato.",
    ),
    (
        "Duration",
        "Sensibilità del prezzo di un'obbligazione ai tassi: con duration 7 un rialzo dei "
        "tassi di 1 punto riduce il prezzo di circa il 7%.",
    ),
    (
        "Spread",
        "Rendimento aggiuntivo richiesto a un emittente rispetto a un riferimento (qui la "
        "curva dei titoli di Stato dell'area euro con rating AAA, vicina a quella del Bund).",
    ),
    (
        "Prezzo secco e rateo",
        "Le obbligazioni si quotano al prezzo secco; chi compra paga anche il rateo, la "
        "parte di cedola maturata dall'ultimo pagamento. Secco più rateo è il prezzo tel quel.",
    ),
    (
        "Rendimento netto",
        "Rendimento a scadenza dopo le imposte su cedole e guadagno in conto capitale "
        "(12,5% per i titoli di Stato dell'area euro, 26% per le societarie).",
    ),
)


@dataclass
class CustomReportInputs:
    """What the custom-portfolio report needs."""

    client_name: str
    profile: str
    result: BuilderResult
    params: dict
    goal: GoalAnalysis | None
    generated_on: date


# ---------------------------------------------------------------------------
# Charts
# ---------------------------------------------------------------------------
def _short(name: str, limit: int = 48) -> str:
    """Name trimmed to ``limit`` characters, with an ellipsis when cut."""
    return name if len(name) <= limit else name[: limit - 1].rstrip() + "…"


def chart_composition(result: BuilderResult) -> io.BytesIO:
    """Weights by instrument, coloured by category."""
    _setup_matplotlib()
    w = result.weights.sort_values()
    fig, ax = plt.subplots(figsize=(7.0, 0.3 * len(w) + 0.7))
    names = [_short(result.instruments[t].name) for t in w.index]
    colors = [charts.CATEGORY_COLORS[result.instruments[t].category] for t in w.index]
    ax.barh(names, w.to_numpy(), color=colors, height=0.6)
    for y, v in enumerate(w.to_numpy()):
        ax.text(v + 0.003, y, fmt_pct(v), va="center", fontsize=8, color=charts.INK)
    ax.xaxis.set_major_formatter(_PCT_FMT)
    ax.set_xlim(0, float(w.max()) * 1.22)
    ax.grid(axis="y", visible=False)
    ax.set_title("Composizione per strumento (colore = categoria)")
    return _png(fig)


def chart_backtest_custom(result: BuilderResult) -> io.BytesIO:
    """Value (top) and drawdown (bottom) of the portfolio and of the model portfolio."""
    _setup_matplotlib()
    fig, (ax, ax_dd) = plt.subplots(
        2, 1, figsize=(7.0, 3.9), sharex=True, gridspec_kw={"height_ratios": [2.1, 1]}
    )
    p = result.portfolio
    ax.plot(p.values, color=charts.PORTFOLIO_COLOR, lw=1.4, label="Il tuo portafoglio")
    dd = metrics.drawdown_series(p.twr_index)
    ax_dd.fill_between(dd.index, dd.to_numpy(), 0, color=charts.PORTFOLIO_COLOR, alpha=0.18)
    ax_dd.plot(dd, color=charts.PORTFOLIO_COLOR, lw=1.2)
    if result.model is not None:
        ax.plot(result.model.values, color=charts.BENCHMARK_COLOR, lw=1.2, label=result.model_name)
        ax_dd.plot(metrics.drawdown_series(result.model.twr_index), color=charts.BENCHMARK_COLOR)
    if p.flows.iloc[1:].sum() > 0:
        ax.step(
            p.invested.index,
            p.invested.to_numpy(),
            where="post",
            color=charts.INK_MUTED,
            lw=1,
            ls="--",
            label="Capitale versato",
        )
    ax.yaxis.set_major_formatter(_EUR_FMT)
    ax.set_title("Valore del portafoglio (€)")
    ax.legend(loc="upper left")
    ax_dd.yaxis.set_major_formatter(_PCT_FMT)
    ax_dd.set_title("Drawdown (perdita dal massimo precedente)")
    fig.tight_layout(h_pad=1.2)
    _source(fig, SOURCE)
    return _png(fig)


# ---------------------------------------------------------------------------
# Sections
# ---------------------------------------------------------------------------
def _fmt_spread(value: object) -> str:
    """Spread in basis points (``n.d.`` when the AAA curve is not available)."""
    v = float(value)  # type: ignore[arg-type]
    return "n.d." if math.isnan(v) else f"{v:.0f} pb"


def _has_bonds(result: BuilderResult) -> bool:
    return any(i.kind == BOND_KIND for i in result.instruments.values())


def _cover(pdf: _ReportPDF, inp: CustomReportInputs) -> None:
    r = inp.result
    pdf.add_page()
    pdf.set_fill_color(*NAVY_RGB)
    pdf.rect(0, 0, pdf.w, 70, style="F")
    pdf.set_xy(18, 22)
    pdf.set_text_color(255, 255, 255)
    pdf.set_font("DejaVu", "", 10)
    pdf.cell(0, 6, "Client Portfolio Builder — documento dimostrativo", new_x="LMARGIN")
    pdf.set_xy(18, 28)
    pdf.set_font("DejaVu", "B", 24)
    pdf.cell(0, 14, "Portafoglio personalizzato", new_x="LMARGIN", new_y="NEXT")
    pdf.set_x(18)
    pdf.set_font("DejaVu", "", 11)
    pdf.cell(0, 7, "Composizione, coerenza con il profilo, backtest e obiettivi")
    pdf.set_y(85)
    name = inp.client_name.strip() or "Cliente dimostrativo"
    data = "Yahoo Finance (reali)" + (
        ", obbligazioni a prezzo teorico (curva BCE)" if _has_bonds(r) else ""
    )
    pdf.kv_table(
        [
            ["Cliente (nome fittizio)", name],
            ["Data del documento", fmt_date(inp.generated_on)],
            ["Profilo di rischio", inp.profile],
            ["Strumenti", f"{len(r.weights)}"],
            ["Dati", f"{data}, {fmt_date(r.md.start)} – {fmt_date(r.md.end)}"],
            ["Esito della verifica", r.suitability.verdict],
        ],
        widths=(55, 119),
        size=10,
    )
    pdf.ln(2)
    pdf.h2("Contenuto")
    sections = [
        "1. Composizione del portafoglio",
        "2. Coerenza con il profilo di rischio",
        "3. Backtest storico" + (f" e confronto con il {r.model_name}" if r.model else ""),
    ]
    if inp.goal is not None:
        sections.append("4. Simulazione degli obiettivi (Monte Carlo)")
    sections.append(f"{len(sections) + 1}. Rischi, fonti e metodologia; glossario")
    for line in sections:
        pdf.para(line, size=10)
    pdf.set_y(-62)
    pdf.box(config.DISCLAIMER, size=8)


def _composition(pdf: _ReportPDF, inp: CustomReportInputs) -> None:
    r = inp.result
    pdf.add_page()
    pdf.h1("1. Composizione del portafoglio")
    cats = r.categories
    pdf.para(
        "Per categoria: "
        + ", ".join(f"{c.lower()} {fmt_pct(v)}" for c, v in cats.items() if v > 0)
        + "."
    )
    rows = [
        [
            i.name[:52],
            KINDS[i.kind],
            i.category,
            i.currency,
            fmt_pct(float(r.weights[t])),
        ]
        for t, i in sorted(r.instruments.items(), key=lambda kv: -float(r.weights[kv[0]]))
    ]
    pdf.kv_table(
        rows,
        header=["Strumento", "Tipo", "Categoria", "Valuta", "Peso"],
        widths=(72, 38, 28, 16, 20),
        size=8,
    )
    pdf.image_full(chart_composition(r))
    if r.bonds is not None:
        pdf.h2("Obbligazioni singole (prezzi stimati)")
        pdf.kv_table(
            [
                [
                    str(b["Obbligazione"]),
                    str(b["Scadenza"]),
                    fmt_num(float(b["Prezzo secco"]), 2),
                    fmt_pct(float(b["Rendimento lordo"]), 2),
                    fmt_pct(float(b["Rendimento netto"]), 2),
                    fmt_num(float(b["Duration modificata"]), 1),
                    _fmt_spread(b["Spread AAA (pb)"]),
                ]
                for _, b in r.bonds.iterrows()
            ],
            header=["Obbligazione", "Scadenza", "Prezzo", "Lordo", "Netto", "Duration", "Spread"],
            widths=(55, 25, 17, 17, 17, 19, 24),
            size=8,
        )
        pdf.para(
            f"Stime al {r.bonds['Data della stima'].iloc[0]} dalle curve dei rendimenti dei "
            "titoli di Stato dell'area euro pubblicate dalla BCE: non sono prezzi di mercato. "
            "Prezzo secco (senza rateo) per 100 di nominale; rendimento a scadenza lordo e "
            "netto delle imposte (12,5% sui titoli di Stato, 26% sulle societarie); spread in "
            "punti base sulla curva dei titoli di Stato con rating AAA, alla scadenza del titolo.",
            size=8,
            color=MUTED_RGB,
        )


def _suitability(pdf: _ReportPDF, inp: CustomReportInputs) -> None:
    rep = inp.result.suitability
    if pdf.get_y() > pdf.h - pdf.b_margin - 80:
        pdf.add_page()
    pdf.h1("2. Coerenza con il profilo di rischio")
    pdf.set_font("DejaVu", "B", 10.5)
    pdf.set_text_color(*STATUS_RGB[rep.status])
    pdf.multi_cell(0, 6, rep.verdict, new_x="LMARGIN", new_y="NEXT")
    pdf.ln(1)
    pdf.kv_table(
        [[c.title, STATUS_TEXT[c.status], c.detail] for c in rep.checks],
        header=["Verifica", "Esito", "Dettaglio"],
        widths=(42, 24, 108),
        size=8,
    )
    pdf.para(
        "Verifica indicativa ispirata alla logica di adeguatezza MiFID II, non regolamentare. "
        "Le soglie su concentrazione, cambio e storia sono ipotesi della demo.",
        size=8,
        color=MUTED_RGB,
    )


def _backtest(pdf: _ReportPDF, inp: CustomReportInputs) -> None:
    r = inp.result
    p = inp.params
    pdf.add_page()
    pdf.h1("3. Backtest storico")
    pdf.para(
        f"Periodo {fmt_date(r.md.start)} – {fmt_date(r.md.end)} ({fmt_years(r.md.n_years)}), "
        f"capitale iniziale {fmt_eur(float(p['initial_capital']), 0)}"
        + (
            f", versamento mensile {fmt_eur(float(p['monthly_contribution']), 0)}"
            if float(p["monthly_contribution"]) > 0
            else ""
        )
        + f", ribilanciamento {config.REBALANCING_OPTIONS[str(p['rebalancing'])].lower()}, "
        f"costi di transazione {fmt_num(float(p['tc_bps']), 0)} punti base"
        + (", imposte italiane semplificate e bollo." if p["apply_taxes"] else ", senza imposte.")
    )
    table = r.metrics_table()
    table = table[table["Metrica"].isin(PDF_METRICS)]
    pdf.kv_table(
        table.astype(str).values.tolist(),
        header=list(table.columns),
        widths=(80, 47, 47) if r.model is not None else (100, 74),
        size=7.8,
    )
    pdf.image_full(chart_backtest_custom(r))
    pdf.para(
        f"Sharpe e Sortino con tasso privo di rischio {fmt_pct(r.rf, 2)} ({r.rf_note}). "
        "Rendimenti passati non sono indicativi di quelli futuri.",
        size=8,
        color=MUTED_RGB,
    )


def _goals(pdf: _ReportPDF, inp: CustomReportInputs) -> None:
    g = inp.goal
    assert g is not None
    res = g.result
    c = res.config
    pdf.add_page()
    pdf.h1("4. Simulazione degli obiettivi")
    pdf.para(
        f"Capitale iniziale {fmt_eur(c.initial_capital, 0)}, versamento mensile "
        f"{fmt_eur(c.monthly_contribution, 0)}, orizzonte {c.horizon_years} anni, obiettivo "
        f"{fmt_eur(c.goal, 0)}, inflazione {fmt_pct(c.inflation)}. {fmt_num(c.n_paths, 0)} "
        f"scenari dai {g.history_months} rendimenti mensili del portafoglio, con riduzione "
        f"prudenziale del rendimento medio di {fmt_num(c.haircut * 100, 2)} punti annui."
    )
    pdf.kv_table(
        [
            ["Probabilità di raggiungere l'obiettivo (nominale)", fmt_pct(res.prob_nominal, 0)],
            ["Probabilità al netto dell'inflazione", fmt_pct(res.prob_real, 0)],
            ["Patrimonio finale mediano", fmt_eur(res.median_final, 0)],
            [
                "Intervallo 5°–95° percentile",
                f"{fmt_eur(res.p5_final, 0)} – {fmt_eur(res.p95_final, 0)}",
            ],
            ["Totale versato", fmt_eur(c.total_contributed, 0)],
        ]
        + ([["Imposte stimate alla liquidazione", fmt_pct(c.tax_rate)]] if c.tax_rate else []),
        widths=(110, 64),
    )
    pdf.image_full(chart_fan(g))
    pdf.h2("In parole semplici")
    pdf.bullets(plain_language_summary(g))
    if g.history_months < 120:
        pdf.box(
            f"La simulazione usa solo {g.history_months} mesi di storia comune: con meno di "
            "10 anni i percorsi possono non includere fasi di mercato sfavorevoli."
        )


def _risks(pdf: _ReportPDF, inp: CustomReportInputs, number: int) -> None:
    r = inp.result
    if pdf.get_y() > pdf.h - pdf.b_margin - 90:
        pdf.add_page()
    else:
        pdf.ln(4)
    pdf.h1(f"{number}. Rischi, fonti e metodologia")
    items = [
        "Rischio di mercato: il valore può scendere in modo marcato, soprattutto per le "
        "azioni singole, che hanno anche un rischio specifico della società.",
        "Rischio di cambio: gli strumenti in valuta estera sono convertiti in euro con il "
        "cambio Yahoo del giorno; un ETF quotato in euro può comunque contenere titoli esteri.",
        "Selezione con il senno di poi: si analizzano strumenti oggi quotati, quindi i "
        "risultati passati sono tendenzialmente ottimistici (survivorship e hindsight bias).",
        "Prezzi: chiusure rettificate Yahoo Finance (dividendi reinvestiti, split); periodo "
        "comune a tutti gli strumenti, a mesi interi.",
    ]
    if _has_bonds(r):
        items.append(
            "Obbligazioni singole: prezzo teorico ottenuto scontando cedole e rimborso sulle "
            "curve dei rendimenti dei titoli di Stato dell'area euro pubblicate ogni giorno "
            "dalla BCE (modello di Svensson, tutti i titoli e solo AAA). Lo spread del paese "
            "cambia con la scadenza e giorno per giorno, seguendo il premio per il rischio "
            "sovrano dell'area euro; alle societarie si aggiunge alla curva AAA lo spread "
            "indicato, costante. Prima cedola ridotta in proporzione, rateo ACT/ACT. Non "
            "considera liquidità, rischio di insolvenza oltre allo spread, titoli indicizzati "
            "o con cedole variabili."
        )
    if inp.params.get("apply_taxes"):
        items.append(
            "Imposte semplificate (regime amministrato): 26% e 12,5% sui titoli di Stato; "
            "dividendi e cedole tassati all'incasso, con la ritenuta estera sulle azioni; "
            "minusvalenze compensabili solo con plusvalenze di azioni, obbligazioni ed ETC; "
            "bollo 0,20% annuo."
        )
    else:
        items.append("Imposte, bollo e costi di consulenza non sono inclusi nei risultati.")
    pdf.bullets(items)


def build_custom_report(inp: CustomReportInputs) -> bytes:
    """Render the custom-portfolio report and return the PDF bytes."""
    pdf = _ReportPDF()
    _cover(pdf, inp)
    _composition(pdf, inp)
    _suitability(pdf, inp)
    _backtest(pdf, inp)
    number = 4
    if inp.goal is not None:
        _goals(pdf, inp)
        number = 5
    _risks(pdf, inp, number)
    pdf.add_page()
    pdf.h1("Glossario")
    terms = GLOSSARY + (EXTRA_GLOSSARY if _has_bonds(inp.result) else ())
    pdf.kv_table([[t, d] for t, d in terms], widths=(36, 138), size=8.8)
    pdf.h2("Avvertenza legale")
    pdf.box(config.DISCLAIMER, size=8.5)
    return bytes(pdf.output())


def default_inputs(
    result: BuilderResult,
    profile: str,
    params: dict,
    goal: GoalAnalysis | None = None,
    client_name: str = "",
    generated_on: date | None = None,
) -> CustomReportInputs:
    """Convenience constructor."""
    return CustomReportInputs(
        client_name=client_name,
        profile=profile,
        result=result,
        params=dict(params),
        goal=goal,
        generated_on=generated_on or date.today(),
    )


__all__ = ["CustomReportInputs", "build_custom_report", "default_inputs"]
