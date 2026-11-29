"""PDF client report generation (fpdf2 + matplotlib charts).

The report is an A4 document of about six pages: cover, risk profile and proposed
portfolio, backtest, goal simulation, risks and methodology, glossary. Fonts are the
DejaVu TTF files shipped with matplotlib, so the euro sign and accented letters render
without extra assets.
"""

from __future__ import annotations

import io
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from fpdf import FPDF
from fpdf.fonts import FontFace
from matplotlib.ticker import FuncFormatter
from PIL import Image

from cpb import charts, config, metrics, profiling
from cpb import portfolio as pf
from cpb.analysis import (
    BacktestBundle,
    GoalAnalysis,
    plain_language_summary,
)
from cpb.data import MarketData
from cpb.formatting import (
    fmt_date,
    fmt_eur,
    fmt_eur_compact,
    fmt_num,
    fmt_pct,
    fmt_years,
)

FONT_DIR = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
NAVY_RGB = (31, 58, 95)
INK_RGB = (27, 36, 48)
MUTED_RGB = (107, 106, 102)
RULE_RGB = (225, 224, 217)
LIGHT_RGB = (241, 244, 248)
HEADER_TEXT = "Client Portfolio Builder — documento dimostrativo"

GLOSSARY: tuple[tuple[str, str], ...] = (
    ("ETF", "Fondo quotato in borsa che replica un indice; si compra e vende come un'azione."),
    (
        "TER",
        "Total Expense Ratio: costo annuo di gestione del fondo, già incluso nel suo prezzo.",
    ),
    (
        "Volatilità",
        "Ampiezza tipica delle oscillazioni dei rendimenti in un anno; misura di rischio.",
    ),
    (
        "Drawdown",
        "Perdita dal valore massimo raggiunto in precedenza fino al minimo successivo.",
    ),
    (
        "CAGR",
        "Tasso di crescita annuo composto: il rendimento medio annuo equivalente del periodo.",
    ),
    (
        "Indice di Sharpe",
        "Rendimento in eccesso rispetto al tasso privo di rischio per unità di volatilità.",
    ),
    (
        "VaR 95%",
        "Perdita mensile che, nei dati storici, è stata superata solo nel 5% dei mesi.",
    ),
    (
        "Ribilanciamento",
        "Riportare periodicamente i pesi del portafoglio ai valori obiettivo.",
    ),
    (
        "PAC",
        "Piano di accumulo: versamenti periodici di importo prefissato nel portafoglio.",
    ),
    (
        "Monte Carlo",
        "Tecnica che simula migliaia di scenari casuali per stimare probabilità e intervalli.",
    ),
)


@dataclass
class ReportInputs:
    """Everything the report needs (computed by the app or by the sample script)."""

    client_name: str
    profile: str
    profile_result: profiling.ProfileResult | None
    weights: pd.Series
    weights_custom: bool
    market: MarketData
    backtest: BacktestBundle
    goal: GoalAnalysis
    generated_on: date


# ---------------------------------------------------------------------------
# Matplotlib charts (PNG bytes)
# ---------------------------------------------------------------------------
def _setup_matplotlib() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.edgecolor": charts.AXIS,
            "axes.labelcolor": charts.INK_SECONDARY,
            "axes.titleweight": "bold",
            "axes.titlesize": 10,
            "axes.titlecolor": charts.INK,
            "axes.titlelocation": "left",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.color": charts.INK_SECONDARY,
            "ytick.color": charts.INK_SECONDARY,
            "axes.grid": True,
            "grid.color": charts.GRID,
            "grid.linewidth": 0.6,
            "legend.frameon": False,
            "legend.fontsize": 8,
        }
    )


def _png(fig: plt.Figure) -> io.BytesIO:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    buf.seek(0)
    return buf


def _source(fig: plt.Figure, text: str) -> None:
    """Source note placed a fixed distance below the axes, whatever the figure height."""
    height_in = fig.get_size_inches()[1]
    fig.text(0.01, -0.30 / height_in, text, fontsize=7, color=charts.INK_MUTED)


_EUR_FMT = FuncFormatter(lambda v, _: fmt_eur_compact(v))
_PCT_FMT = FuncFormatter(lambda v, _: fmt_pct(v, 0))


def chart_allocation(weights: pd.Series) -> io.BytesIO:
    """Horizontal allocation bars with direct labels."""
    _setup_matplotlib()
    w = weights[weights > 0].sort_values()
    fig, ax = plt.subplots(figsize=(5.2, 0.34 * len(w) + 0.5))
    labels = [config.ASSET_CLASS_LABELS[k] for k in w.index]
    ax.barh(labels, w.to_numpy(), color=[charts.ASSET_COLORS[k] for k in w.index], height=0.6)
    for y, v in enumerate(w.to_numpy()):
        ax.text(v + 0.005, y, fmt_pct(v), va="center", fontsize=8.5, color=charts.INK)
    ax.xaxis.set_major_formatter(_PCT_FMT)
    ax.set_xlim(0, float(w.max()) * 1.2)
    ax.grid(axis="y", visible=False)
    ax.set_title("Composizione del portafoglio proposto")
    return _png(fig)


def chart_backtest(bundle: BacktestBundle, source: str) -> io.BytesIO:
    """Two stacked panels sharing the time axis: value (top) and drawdown (bottom)."""
    _setup_matplotlib()
    fig, (ax, ax_dd) = plt.subplots(
        2, 1, figsize=(7.0, 3.9), sharex=True, gridspec_kw={"height_ratios": [2.1, 1]}
    )
    ax.plot(bundle.portfolio.values, color=charts.PORTFOLIO_COLOR, lw=1.4, label="Portafoglio")
    ax.plot(
        bundle.benchmark.values,
        color=charts.BENCHMARK_COLOR,
        lw=1.2,
        label=f"Benchmark: {bundle.benchmark_name}",
    )
    if bundle.portfolio.flows.iloc[1:].sum() > 0:
        ax.step(
            bundle.portfolio.invested.index,
            bundle.portfolio.invested.to_numpy(),
            where="post",
            color=charts.INK_MUTED,
            lw=1,
            ls="--",
            label="Capitale versato",
        )
    ax.yaxis.set_major_formatter(_EUR_FMT)
    ax.set_title("Valore del portafoglio (€)")
    ax.legend(loc="upper left")

    dd_p = metrics.drawdown_series(bundle.portfolio.twr_index)
    dd_b = metrics.drawdown_series(bundle.benchmark.twr_index)
    ax_dd.fill_between(dd_p.index, dd_p.to_numpy(), 0, color=charts.PORTFOLIO_COLOR, alpha=0.18)
    ax_dd.plot(dd_p, color=charts.PORTFOLIO_COLOR, lw=1.2)
    ax_dd.plot(dd_b, color=charts.BENCHMARK_COLOR, lw=1.0)
    ax_dd.yaxis.set_major_formatter(_PCT_FMT)
    ax_dd.set_title("Drawdown (perdita dal massimo precedente)")
    fig.tight_layout(h_pad=1.2)
    _source(fig, source)
    return _png(fig)


def chart_fan(goal: GoalAnalysis) -> io.BytesIO:
    """Fan chart of nominal wealth with the goal line."""
    _setup_matplotlib()
    pct = goal.result.percentiles_nominal
    years = pct.index.to_numpy() / config.MONTHS_PER_YEAR
    fig, ax = plt.subplots(figsize=(7.0, 2.5))
    ax.fill_between(years, pct[5], pct[95], color=charts.BLUE_RAMP[0], label="5°-95° percentile")
    ax.fill_between(years, pct[25], pct[75], color=charts.BLUE_RAMP[2], label="25°-75° percentile")
    ax.plot(years, pct[50], color=charts.BLUE_RAMP[-1], lw=1.6, label="Mediana")
    ax.axhline(goal.result.config.goal, color=charts.INK, lw=1, ls="--")
    if goal.result.config.has_decumulation:
        ax.axvline(goal.result.config.horizon_years, color=charts.INK_MUTED, lw=1, ls=":")
        ax.text(
            goal.result.config.horizon_years,
            ax.get_ylim()[1] * 0.95,
            " inizio prelievi",
            fontsize=7.5,
            color=charts.INK_SECONDARY,
            va="top",
        )
    ax.text(
        0.2,
        goal.result.config.goal,
        f" Obiettivo {fmt_eur(goal.result.config.goal, 0)}",
        va="bottom",
        fontsize=8,
        color=charts.INK,
    )
    ax.yaxis.set_major_formatter(_EUR_FMT)
    ax.set_xlabel("Anni")
    ax.set_ylim(bottom=0)
    ax.set_title("Evoluzione simulata del patrimonio (valori nominali)")
    ax.legend(loc="upper left")
    n_paths = fmt_num(goal.result.config.n_paths, 0)
    _source(fig, f"Fonte: simulazione Monte Carlo, {n_paths} percorsi")
    return _png(fig)


# ---------------------------------------------------------------------------
# PDF document
# ---------------------------------------------------------------------------
class _ReportPDF(FPDF):
    """A4 document with a neutral header and a numbered footer."""

    def __init__(self) -> None:
        super().__init__(orientation="P", unit="mm", format="A4")
        self.add_font("DejaVu", "", str(FONT_DIR / "DejaVuSans.ttf"))
        self.add_font("DejaVu", "B", str(FONT_DIR / "DejaVuSans-Bold.ttf"))
        self.add_font("DejaVu", "I", str(FONT_DIR / "DejaVuSans-Oblique.ttf"))
        self.set_font("DejaVu", size=10)
        self.set_auto_page_break(auto=True, margin=18)
        self.set_margins(18, 20, 18)
        self.alias_nb_pages()
        self.set_title("Client Portfolio Builder — report dimostrativo")
        self.set_author(config.APP_NAME)
        self.set_creator(config.APP_NAME)

    def header(self) -> None:
        if self.page_no() == 1:
            return
        self.set_font("DejaVu", "", 8)
        self.set_text_color(*MUTED_RGB)
        self.cell(0, 6, HEADER_TEXT, new_x="LMARGIN", new_y="NEXT")
        self.set_draw_color(*RULE_RGB)
        self.line(self.l_margin, self.get_y(), self.w - self.r_margin, self.get_y())
        self.ln(5)

    def footer(self) -> None:
        self.set_y(-13)
        self.set_font("DejaVu", "", 7)
        self.set_text_color(*MUTED_RGB)
        self.cell(
            0,
            5,
            "Documento dimostrativo a scopo didattico: non costituisce consulenza in materia "
            "di investimenti.",
            align="L",
        )
        self.set_x(self.l_margin)
        self.cell(0, 5, f"Pagina {self.page_no()} di {{nb}}", align="R")

    # -- building blocks --------------------------------------------------
    def h1(self, text: str) -> None:
        self.set_font("DejaVu", "B", 16)
        self.set_text_color(*NAVY_RGB)
        self.multi_cell(0, 8, text, new_x="LMARGIN", new_y="NEXT")
        self.ln(2)

    def h2(self, text: str) -> None:
        self.ln(2)
        self.set_font("DejaVu", "B", 11.5)
        self.set_text_color(*NAVY_RGB)
        self.multi_cell(0, 6, text, new_x="LMARGIN", new_y="NEXT")
        self.ln(1)

    def para(self, text: str, size: float = 9.5, color: tuple[int, int, int] = INK_RGB) -> None:
        self.set_font("DejaVu", "", size)
        self.set_text_color(*color)
        self.multi_cell(0, 4.8, text, new_x="LMARGIN", new_y="NEXT")
        self.ln(1.2)

    def bullets(self, items: list[str], size: float = 9.5) -> None:
        self.set_font("DejaVu", "", size)
        self.set_text_color(*INK_RGB)
        for item in items:
            self.set_x(self.l_margin)
            self.cell(4, 4.8, "•")
            self.multi_cell(0, 4.8, item, new_x="LMARGIN", new_y="NEXT")
            self.ln(0.6)
        self.ln(0.8)

    def box(self, text: str, fill: tuple[int, int, int] = LIGHT_RGB, size: float = 8.5) -> None:
        self.set_fill_color(*fill)
        self.set_font("DejaVu", "", size)
        self.set_text_color(*INK_RGB)
        self.multi_cell(0, 4.4, text, fill=True, padding=3, new_x="LMARGIN", new_y="NEXT")
        self.ln(2)

    def kv_table(
        self,
        rows: list[list[str]],
        header: list[str] | None = None,
        widths: tuple[float, ...] | None = None,
        size: float = 8.5,
    ) -> None:
        self.set_font("DejaVu", "", size)
        self.set_text_color(*INK_RGB)
        self.set_draw_color(*RULE_RGB)
        self.set_fill_color(246, 247, 249)  # zebra rows (fpdf2 fills with the current colour)
        heading = FontFace(emphasis="BOLD", color=NAVY_RGB, fill_color=LIGHT_RGB)
        with self.table(
            col_widths=widths,
            line_height=5.2,
            borders_layout="HORIZONTAL_LINES",
            headings_style=heading,
            first_row_as_headings=header is not None,
            text_align="LEFT",
            padding=(1.2, 2),
            cell_fill_color=(248, 249, 251),
            cell_fill_mode="ROWS",
        ) as table:
            for row in [header] if header else []:
                table.row(row)
            for row in rows:
                table.row(row)
        self.ln(3)

    def image_full(self, png: io.BytesIO, width: float | None = None) -> None:
        """Insert a PNG at full text width (or ``width`` mm), breaking the page if needed."""
        full = self.w - self.l_margin - self.r_margin
        w = min(width or full, full)
        with Image.open(png) as img:
            h = w * img.height / img.width
        png.seek(0)
        if self.get_y() + h > self.h - self.b_margin:
            self.add_page()
        self.image(png, x=self.l_margin + (full - w) / 2, w=w, h=h)
        self.ln(2)


# ---------------------------------------------------------------------------
# Sections
# ---------------------------------------------------------------------------
def _cover(pdf: _ReportPDF, inp: ReportInputs) -> None:
    pdf.add_page()
    pdf.set_fill_color(*NAVY_RGB)
    pdf.rect(0, 0, pdf.w, 70, style="F")
    pdf.set_xy(18, 22)
    pdf.set_text_color(255, 255, 255)
    pdf.set_font("DejaVu", "", 10)
    pdf.cell(0, 6, HEADER_TEXT, new_x="LMARGIN", new_y="NEXT")
    pdf.set_x(18)
    pdf.set_font("DejaVu", "B", 24)
    pdf.cell(0, 14, "Proposta di portafoglio", new_x="LMARGIN", new_y="NEXT")
    pdf.set_x(18)
    pdf.set_font("DejaVu", "", 11)
    pdf.cell(0, 7, "Profilo di rischio, portafoglio modello, backtest e obiettivi")
    pdf.set_y(85)
    name = inp.client_name.strip() or "Cliente dimostrativo"
    rows = [
        ["Cliente (nome fittizio)", name],
        ["Data del documento", fmt_date(inp.generated_on)],
        [
            "Profilo di rischio",
            inp.profile + (" (pesi personalizzati)" if inp.weights_custom else ""),
        ],
        [
            "Dati di mercato",
            ("SINTETICI — non reali" if inp.market.is_synthetic else "Yahoo Finance (reali)")
            + (", storia estesa mensile con indici e proxy" if inp.market.is_extended else "")
            + f", {fmt_date(inp.market.start)} – {fmt_date(inp.market.end)}",
        ],
    ]
    pdf.kv_table(rows, widths=(55, 119), size=10)
    pdf.ln(4)
    pdf.h2("Contenuto")
    for line in (
        "1. Profilo di rischio e motivazione",
        "2. Portafoglio proposto e sue caratteristiche",
        "3. Backtest storico con costi",
        "4. Simulazione degli obiettivi (Monte Carlo)",
        "5. Rischi, avvertenze, fonti e metodologia",
        "6. Glossario",
    ):
        pdf.para(line, size=10)
    if inp.market.is_synthetic:
        pdf.box(
            "ATTENZIONE: questo documento usa DATI SINTETICI generati per test. I numeri non "
            "rappresentano dati di mercato reali.",
            fill=(250, 228, 226),
            size=9.5,
        )
    pdf.set_y(-62)
    pdf.box(config.DISCLAIMER, size=8)


def _profile_and_portfolio(pdf: _ReportPDF, inp: ReportInputs) -> None:
    pdf.add_page()
    pdf.h1("1. Profilo di rischio")
    spec = config.PROFILE_SPECS[inp.profile]
    r = inp.profile_result
    if r is not None:
        pdf.para(
            f"Il questionario (8 domande ispirate alla logica di adeguatezza MiFID, non "
            f"regolamentare) indica un profilo {r.final_profile}, il più prudente tra "
            "tolleranza al rischio e capacità di sostenere perdite, dopo i vincoli prudenziali."
        )
        pdf.bullets(profiling.explain(r))
        if inp.profile != r.final_profile:
            pdf.box(
                f"Il profilo utilizzato ({inp.profile}) è stato scelto manualmente e differisce "
                f"da quello risultante dal questionario ({r.final_profile}). "
                + (profiling.override_warning(r.final_profile, inp.profile) or "")
            )
    else:
        pdf.para(f"Profilo selezionato manualmente: {inp.profile} (questionario non compilato).")
    pdf.para(
        f"Profilo {inp.profile}: {spec.description} Volatilità annua indicativa "
        f"{fmt_pct(spec.vol_min, 0)}–{fmt_pct(spec.vol_max, 0)}, quota azionaria massima "
        f"indicativa {fmt_pct(spec.max_equity, 0)}."
    )

    pdf.h1("2. Portafoglio proposto")
    pdf.para(spec.logic)
    pdf.image_full(chart_allocation(inp.weights), width=130)
    table = pf.instruments_table(inp.weights)
    rows = [
        [
            row["Classe di attivo"],
            row["Ticker"],
            row["ISIN"],
            fmt_pct(row["TER indicativo"], 2),
            fmt_pct(row["Peso"], 1),
        ]
        for _, row in table.iterrows()
        if row["Peso"] > 0
    ]
    pdf.kv_table(
        rows,
        header=["Classe di attivo", "Ticker", "ISIN", "TER ind.", "Peso"],
        widths=(66, 24, 40, 22, 22),
    )
    buckets = pf.allocation_by_bucket(inp.weights)
    vol = pf.portfolio_volatility(inp.weights, inp.market.monthly_returns)
    pdf.para(
        f"Azionario {fmt_pct(buckets['Azionario'])} · Obbligazionario "
        f"{fmt_pct(buckets['Obbligazionario'])} · Oro {fmt_pct(buckets['Alternativi'])} · "
        f"Monetario {fmt_pct(buckets['Monetario'])} · TER medio ponderato "
        f"{fmt_pct(pf.weighted_ter(inp.weights), 2)} · Volatilità storica {fmt_pct(vol)}."
    )
    pdf.para(
        "TER indicativi, da verificare sul KID dell'emittente. ISIN verificati su fonti "
        "pubbliche il 29/11/2026.",
        size=8,
        color=MUTED_RGB,
    )
    for warning in pf.profile_limit_warnings(inp.weights, inp.profile, vol):
        pdf.box("Avviso: " + warning, fill=(253, 243, 224))


def _backtest(pdf: _ReportPDF, inp: ReportInputs) -> None:
    pdf.add_page()
    b = inp.backtest
    s, sb = b.summary, b.benchmark_summary
    p = b.portfolio.config
    assert p is not None
    pdf.h1("3. Backtest storico")
    warning = (
        "I rendimenti passati non sono indicativi di quelli futuri. Backtest su periodo "
        "limitato, con imposte italiane stimate in modo semplificato."
        if p.apply_taxes
        else config.BACKTEST_WARNING
    )
    pdf.box(warning, fill=(253, 243, 224), size=9)
    rule = config.REBALANCING_OPTIONS[p.rebalancing].lower()
    if p.rebalancing == "bands":
        rule += f" (±{fmt_num(p.band_threshold * 100, 0)} punti)"
    pdf.para(
        f"Periodo {fmt_date(inp.market.start)} – {fmt_date(inp.market.end)} "
        f"({fmt_years(inp.market.n_years)}). Capitale iniziale {fmt_eur(p.initial_capital, 0)}"
        + (
            f", versamento mensile {fmt_eur(p.monthly_contribution, 0)}"
            if p.monthly_contribution > 0
            else ""
        )
        + f", ribilanciamento {rule} ({b.portfolio.n_rebalances} operazioni), costi di "
        f"transazione {fmt_num(p.transaction_cost_bps, 0)} punti base. Benchmark: "
        f"{b.benchmark_name}."
        + (
            " Dati mensili: prima dell'arrivo degli ETF si usano indici e proxy."
            if inp.market.is_extended
            else ""
        )
    )
    dd = s.drawdown
    rows = [
        ["Valore finale", fmt_eur(b.portfolio.final_value, 0), fmt_eur(b.benchmark.final_value, 0)],
        ["Rendimento annuo composto (CAGR)", fmt_pct(s.cagr, 2), fmt_pct(sb.cagr, 2)],
        ["Volatilità annua", fmt_pct(s.volatility), fmt_pct(sb.volatility)],
        ["Massimo drawdown", fmt_pct(dd.max_drawdown), fmt_pct(sb.drawdown.max_drawdown)],
        ["Indice di Sharpe", fmt_num(s.sharpe, 2), fmt_num(sb.sharpe, 2)],
        ["VaR storico 95% mensile", fmt_pct(s.var_95), fmt_pct(sb.var_95)],
        [
            "Peggior anno solare",
            f"{fmt_pct(s.worst_year)} ({s.worst_year_label})",
            f"{fmt_pct(sb.worst_year)} ({sb.worst_year_label})",
        ],
        ["Mesi positivi", fmt_pct(s.positive_months, 0), fmt_pct(sb.positive_months, 0)],
    ]
    if p.apply_taxes:
        rows += [
            [
                "Imposte e bollo pagati",
                fmt_eur(b.portfolio.total_taxes + b.portfolio.total_stamp_duty, 0),
                fmt_eur(b.benchmark.total_taxes + b.benchmark.total_stamp_duty, 0),
            ],
            [
                "Valore netto se liquidato",
                fmt_eur(b.portfolio.net_liquidation_value, 0),
                fmt_eur(b.benchmark.net_liquidation_value, 0),
            ],
        ]
    pdf.kv_table(rows, header=["Metrica", "Portafoglio", "Benchmark"], widths=(74, 50, 50))
    recovery = (
        f"recuperato il {fmt_date(dd.recovery_date)}" if dd.recovered else "non ancora recuperato"
    )
    pdf.para(
        f"Fase peggiore: {fmt_pct(dd.max_drawdown)} dal {fmt_date(dd.peak_date)} al "
        f"{fmt_date(dd.trough_date)}, {recovery}. Tasso privo di rischio usato per lo Sharpe: "
        f"{fmt_pct(b.rf, 2)}."
    )
    source = config.SYNTHETIC_SOURCE_NOTE if inp.market.is_synthetic else config.DATA_SOURCE_NOTE
    pdf.image_full(chart_backtest(b, source))


def _goals(pdf: _ReportPDF, inp: ReportInputs) -> None:
    pdf.add_page()
    g = inp.goal
    r = g.result
    c = r.config
    pdf.h1("4. Simulazione degli obiettivi")
    pdf.para(
        f"Capitale iniziale {fmt_eur(c.initial_capital, 0)}, versamento mensile "
        f"{fmt_eur(c.monthly_contribution, 0)}, orizzonte {c.horizon_years} anni, obiettivo "
        f"{fmt_eur(c.goal, 0)}, inflazione attesa {fmt_pct(c.inflation)}. "
        f"{fmt_num(c.n_paths, 0)} scenari simulati con metodo "
        f"{'bootstrap a blocchi' if c.method == 'bootstrap' else 'normale multivariata'} e "
        f"riduzione prudenziale del rendimento medio di {fmt_num(c.haircut * 100, 2)} punti "
        "percentuali annui."
    )
    pdf.kv_table(
        [
            ["Probabilità di raggiungere l'obiettivo (nominale)", fmt_pct(r.prob_nominal, 0)],
            ["Probabilità al netto dell'inflazione", fmt_pct(r.prob_real, 0)],
            ["Patrimonio finale mediano", fmt_eur(r.median_final, 0)],
            [
                "Intervallo 5°–95° percentile",
                f"{fmt_eur(r.p5_final, 0)} – {fmt_eur(r.p95_final, 0)}",
            ],
            ["Shortfall atteso (media del 5% peggiore)", fmt_eur(r.expected_shortfall, 0)],
            ["Totale versato", fmt_eur(c.total_contributed, 0)],
        ]
        + (
            [["Valori finali al netto di imposte stimate", f"aliquota {fmt_pct(c.tax_rate)}"]]
            if c.tax_rate > 0
            else []
        ),
        widths=(110, 64),
    )
    dec = r.decumulation
    if dec is not None:
        depletion = dec.median_depletion_year
        pdf.kv_table(
            [
                [
                    "Fase di prelievo",
                    f"{c.withdrawal_years} anni, {fmt_eur(c.monthly_withdrawal, 0)} al mese "
                    + ("(rivalutati)" if c.index_withdrawals else "(fissi)"),
                ],
                ["Probabilità che il patrimonio duri", fmt_pct(dec.success_rate, 0)],
                [
                    f"Prelievo sostenibile al {fmt_pct(dec.target_probability, 0)}",
                    f"{fmt_eur(dec.sustainable_withdrawal, 0)} al mese (€ di oggi)",
                ],
                [
                    "Esaurimento (mediana, se avviene)",
                    "mai" if not np.isfinite(depletion) else f"dopo {fmt_num(depletion, 1)} anni",
                ],
            ],
            widths=(110, 64),
        )
    pdf.image_full(chart_fan(g))
    pdf.h2("In parole semplici")
    pdf.bullets(plain_language_summary(g))
    pdf.para(
        "Le simulazioni descrivono scenari coerenti con le ipotesi adottate e con la storia "
        "disponibile: non sono previsioni né garanzie di risultato.",
        size=8.5,
        color=MUTED_RGB,
    )


def _risks_and_method(pdf: _ReportPDF, inp: ReportInputs) -> None:
    # a new page only when the previous section left little room (keeps the report compact)
    if pdf.get_y() > pdf.h - pdf.b_margin - 90:
        pdf.add_page()
    else:
        pdf.ln(4)
    pdf.h1("5. Rischi e avvertenze")
    pdf.bullets(
        [
            "Rischio di mercato: il valore del portafoglio può scendere anche in modo marcato; "
            "nel periodo analizzato anche i portafogli prudenti hanno avuto perdite superiori "
            "al 10% (crisi obbligazionaria del 2022).",
            "Rischio di tasso: le obbligazioni perdono valore quando i tassi salgono, tanto più "
            "quanto più lunga è la loro durata.",
            "Rischio di credito: le obbligazioni societarie dipendono dalla solvibilità degli "
            "emittenti.",
            "Rischio di cambio: gli ETF sono quotati in euro ma investono in titoli e materie "
            "prime denominati in altre valute.",
            "Rischio di controparte e di replica: l'ETF monetario usa una replica sintetica "
            "(swap) e l'oro è detenuto tramite un ETC garantito da metallo fisico.",
            "Rischio di modello: backtest e simulazioni dipendono da dati storici limitati e da "
            "ipotesi semplificate; correlazioni e rendimenti futuri possono essere diversi.",
            (
                "Imposte e bollo sono stimati in modo semplificato (regime amministrato); "
                "costi di consulenza non inclusi."
                if inp.backtest.portfolio.config is not None
                and inp.backtest.portfolio.config.apply_taxes
                else "Imposte, bolli e costi di consulenza non sono inclusi nei risultati."
            ),
        ]
    )
    pdf.h2("Fonti dati e metodologia in breve")
    md = inp.market
    pdf.bullets(
        [
            f"Prezzi giornalieri rettificati da Yahoo Finance (listino Borsa Italiana, EUR), "
            f"aggiornati al {fmt_date(md.metadata.updated_at[:10])}; periodo comune "
            f"{fmt_date(md.start)} – {fmt_date(md.end)} a mesi completi.",
            "Profilo: punteggio = minimo tra tolleranza e capacità, con vincoli prudenziali su "
            "orizzonte, liquidità, concentrazione del patrimonio, reddito ed esperienza.",
            "Metriche su rendimenti mensili time-weighted; drawdown su valori giornalieri; "
            "VaR e CVaR storici al 95%.",
            "Backtest a pesi costanti con ribilanciamento periodico e costi di transazione sul "
            "controvalore negoziato; il TER è già incluso nei prezzi degli ETF.",
            "Monte Carlo su rendimenti mensili del portafoglio (bootstrap a blocchi o normale "
            "multivariata), seme fisso, haircut prudenziale sul rendimento medio.",
        ]
        + (
            [
                "Storia estesa: dal 2000 rendimenti mensili; prima di ciascun ETF si usano "
                "fondi indice Vanguard e future sull'oro convertiti in euro (cambio BCE), "
                "rendimenti dei titoli di Stato dell'area euro (BCE) e tassi interbancari (OCSE)."
            ]
            if md.is_extended
            else []
        )
    )


def _legal(pdf: _ReportPDF) -> None:
    if pdf.get_y() > pdf.h - pdf.b_margin - 40:
        pdf.add_page()
    pdf.h2("Avvertenza legale")
    pdf.box(config.DISCLAIMER, size=8.5)


def _glossary(pdf: _ReportPDF) -> None:
    pdf.h1("6. Glossario")
    pdf.kv_table([[term, text] for term, text in GLOSSARY], widths=(36, 138), size=8.8)


def build_report(inp: ReportInputs) -> bytes:
    """Render the client report and return the PDF bytes."""
    pdf = _ReportPDF()
    _cover(pdf, inp)
    _profile_and_portfolio(pdf, inp)
    _backtest(pdf, inp)
    _goals(pdf, inp)
    _risks_and_method(pdf, inp)
    pdf.add_page()
    _glossary(pdf)
    _legal(pdf)
    return bytes(pdf.output())


def default_report_inputs(
    market: MarketData,
    profile: str,
    backtest: BacktestBundle,
    goal: GoalAnalysis,
    client_name: str = "",
    profile_result: profiling.ProfileResult | None = None,
    weights: pd.Series | None = None,
    weights_custom: bool = False,
    generated_on: date | None = None,
) -> ReportInputs:
    """Convenience constructor with sensible defaults."""
    return ReportInputs(
        client_name=client_name,
        profile=profile,
        profile_result=profile_result,
        weights=weights if weights is not None else pf.model_weights(profile),
        weights_custom=weights_custom,
        market=market,
        backtest=backtest,
        goal=goal,
        generated_on=generated_on or date.today(),
    )


__all__ = ["ReportInputs", "build_report", "default_report_inputs"]
