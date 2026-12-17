"""Reusable Plotly charts with a consistent style and Italian labels.

Colour roles (validated with the dataviz palette checker on a white surface):

* asset classes — fixed categorical slots, one per class, never re-assigned;
* strategies — portfolio (deep blue), benchmark (orange), comparison (aqua);
* polarity — green for gains, desaturated red for losses (always paired with the bar
  direction or a sign, never colour alone);
* magnitude — single-hue blue ramp; correlation — blue/red diverging with grey midpoint.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from cpb import config
from cpb.formatting import PLOTLY_SEPARATORS, fmt_eur, fmt_pct

# ---------------------------------------------------------------------------
# Palette
# ---------------------------------------------------------------------------
NAVY = "#1F3A5F"
INK = "#1B2430"
INK_SECONDARY = "#52514e"
INK_MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
SURFACE = "#FFFFFF"
POSITIVE = "#2E7D4F"
NEGATIVE = "#B5483F"

PORTFOLIO_COLOR = "#1c5cab"
BENCHMARK_COLOR = "#eb6834"
COMPARISON_COLOR = "#1baf7a"
STRATEGY_COLORS = (PORTFOLIO_COLOR, BENCHMARK_COLOR, COMPARISON_COLOR)

ASSET_COLORS: dict[str, str] = {
    config.EQ_GLOBAL: "#256abf",
    config.EQ_EM: "#eb6834",
    config.BOND_GOV: "#1baf7a",
    config.BOND_CORP: "#e87ba4",
    config.GOLD: "#eda100",
    config.CASH: "#6250d6",
}

CATEGORY_COLORS: dict[str, str] = {
    "Azionario": "#256abf",
    "Obbligazionario": "#1baf7a",
    "Alternativi": "#eda100",
    "Monetario": "#6250d6",
}

BLUE_RAMP = ("#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#1c5cab", "#104281")
DIVERGING = [[0.0, "#B5483F"], [0.5, "#f0efec"], [1.0, "#1c5cab"]]
FONT = 'system-ui, -apple-system, "Segoe UI", Roboto, Helvetica, Arial, sans-serif'


# ---------------------------------------------------------------------------
# Layout helpers
# ---------------------------------------------------------------------------
def _layout(
    fig: go.Figure,
    title: str,
    source: str = config.DATA_SOURCE_NOTE,
    height: int = 420,
    y_title: str | None = None,
    x_title: str | None = None,
    legend: bool = True,
) -> go.Figure:
    """Apply the house style: title, axes, legend, source note, Italian separators."""
    bottom = 92 if x_title else 70
    fig.update_layout(
        title={"text": title, "x": 0.0, "xanchor": "left", "font": {"size": 16, "color": INK}},
        font={"family": FONT, "size": 13, "color": INK},
        paper_bgcolor=SURFACE,
        plot_bgcolor=SURFACE,
        separators=PLOTLY_SEPARATORS,
        height=height,
        margin={"l": 60, "r": 24, "t": 64, "b": bottom},
        showlegend=legend,
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.0,
            "xanchor": "left",
            "x": 0.0,
            "font": {"size": 12, "color": INK_SECONDARY},
        },
        hoverlabel={"font": {"family": FONT, "size": 13}, "bgcolor": SURFACE},
    )
    fig.update_xaxes(
        automargin=True,
        showgrid=False,
        linecolor=AXIS,
        ticks="outside",
        tickcolor=AXIS,
        tickfont={"color": INK_SECONDARY},
        title={"text": x_title or "", "font": {"color": INK_SECONDARY, "size": 12}},
    )
    fig.update_yaxes(
        automargin=True,
        gridcolor=GRID,
        zeroline=False,
        linecolor=AXIS,
        tickfont={"color": INK_SECONDARY},
        title={"text": y_title or "", "font": {"color": INK_SECONDARY, "size": 12}},
    )
    if source:
        fig.add_annotation(
            text=source,
            xref="paper",
            yref="paper",
            x=0.0,
            y=0.0,
            yshift=-(bottom - 18),
            xanchor="left",
            yanchor="top",
            showarrow=False,
            font={"size": 11, "color": INK_MUTED},
        )
    return fig


def _zero_line(fig: go.Figure) -> None:
    fig.add_hline(y=0, line={"color": AXIS, "width": 1})


# ---------------------------------------------------------------------------
# Portfolio composition
# ---------------------------------------------------------------------------
def allocation_bar(
    weights: pd.Series,
    title: str = "Composizione del portafoglio",
    labels: Mapping[str, str] | None = None,
    colors: Mapping[str, str] | None = None,
) -> go.Figure:
    """Horizontal bars of the weights, largest at the top, with direct % labels.

    ``labels`` and ``colors`` map keys to display names and colours (default: asset classes).
    """
    w = weights[weights > 0].sort_values()
    names = dict(labels or {})
    palette = {**ASSET_COLORS, **dict(colors or {})}
    bar_labels = [names.get(k, config.ASSET_CLASS_LABELS.get(k, k)) for k in w.index]
    fig = go.Figure(
        go.Bar(
            x=w.to_numpy(),
            y=bar_labels,
            orientation="h",
            marker={
                "color": [palette.get(k, PORTFOLIO_COLOR) for k in w.index],
                "cornerradius": 4,
            },
            text=[fmt_pct(v) for v in w.to_numpy()],
            textposition="outside",
            cliponaxis=False,
            hovertemplate="%{y}: %{x:.1%}<extra></extra>",
        )
    )
    _layout(fig, title, source="", height=80 + 48 * len(w), legend=False, x_title="Peso")
    fig.update_xaxes(tickformat=".0%", range=[0, min(1.0, float(w.max()) * 1.25 + 0.02)])
    fig.update_yaxes(gridcolor=SURFACE)
    fig.update_layout(bargap=0.35, margin={"l": 10, "r": 40, "t": 56, "b": 40})
    return fig


def risk_vs_weight(weights: pd.Series, risk: pd.Series) -> go.Figure:
    """Grouped bars: capital weight vs share of portfolio risk, per asset class."""
    keys = [k for k in config.ASSET_CLASSES if weights.get(k, 0) > 0]
    labels = [config.ASSET_CLASS_SHORT[k] for k in keys]
    fig = go.Figure()
    fig.add_bar(
        name="Peso nel capitale",
        x=labels,
        y=[weights[k] for k in keys],
        marker={"color": BLUE_RAMP[2], "cornerradius": 4},
        hovertemplate="%{x}<br>Peso: %{y:.1%}<extra></extra>",
    )
    fig.add_bar(
        name="Contributo al rischio",
        x=labels,
        y=[risk[k] for k in keys],
        marker={"color": PORTFOLIO_COLOR, "cornerradius": 4},
        hovertemplate="%{x}<br>Contributo al rischio: %{y:.1%}<extra></extra>",
    )
    _layout(fig, "Peso nel capitale e contributo al rischio (varianza)", y_title="Quota")
    fig.update_yaxes(tickformat=".0%")
    fig.update_layout(barmode="group", bargap=0.3, bargroupgap=0.06)
    return fig


# ---------------------------------------------------------------------------
# Backtest
# ---------------------------------------------------------------------------
def value_chart(
    series: Mapping[str, pd.Series],
    invested: pd.Series | None = None,
    log_scale: bool = False,
    title: str = "Valore del portafoglio",
    source: str = config.DATA_SOURCE_NOTE,
) -> go.Figure:
    """Value of each strategy over time (euro), optional invested-capital reference line."""
    fig = go.Figure()
    for (name, s), color in zip(series.items(), STRATEGY_COLORS, strict=False):
        fig.add_scatter(
            x=s.index,
            y=s.to_numpy(),
            name=name,
            mode="lines",
            line={"color": color, "width": 2},
            hovertemplate=f"{name}: %{{y:,.0f}} €<extra></extra>",
        )
    if invested is not None:
        fig.add_scatter(
            x=invested.index,
            y=invested.to_numpy(),
            name="Capitale versato",
            mode="lines",
            line={"color": INK_MUTED, "width": 1.5, "dash": "dash", "shape": "hv"},
            hovertemplate="Capitale versato: %{y:,.0f} €<extra></extra>",
        )
    _layout(fig, title, source=source, y_title="Valore (€)")
    fig.update_layout(hovermode="x unified")
    fig.update_xaxes(hoverformat="%d/%m/%Y", tickformat="%Y")
    fig.update_yaxes(tickformat=",.0f", ticksuffix=" €", type="log" if log_scale else "linear")
    return fig


def drawdown_chart(
    series: Mapping[str, pd.Series], source: str = config.DATA_SOURCE_NOTE
) -> go.Figure:
    """Drawdown from the running peak: area for the first series, lines for the others."""
    fig = go.Figure()
    for i, ((name, dd), color) in enumerate(zip(series.items(), STRATEGY_COLORS, strict=False)):
        fig.add_scatter(
            x=dd.index,
            y=dd.to_numpy(),
            name=name,
            mode="lines",
            line={"color": color, "width": 2 if i == 0 else 1.5},
            fill="tozeroy" if i == 0 else None,
            fillcolor="rgba(28,92,171,0.15)" if i == 0 else None,
            hovertemplate=f"{name}: %{{y:.1%}}<extra></extra>",
        )
    _layout(fig, "Drawdown (perdita dal massimo precedente)", source=source, y_title="Drawdown")
    fig.update_layout(hovermode="x unified")
    fig.update_xaxes(hoverformat="%d/%m/%Y", tickformat="%Y")
    fig.update_yaxes(tickformat=".0%")
    return fig


def annual_returns_chart(
    yearly: pd.DataFrame, partial_years: set[int], source: str = config.DATA_SOURCE_NOTE
) -> go.Figure:
    """Grouped bars of calendar-year returns; partial years are marked with '*'."""
    labels = [f"{y}*" if y in partial_years else str(y) for y in yearly.index]
    fig = go.Figure()
    for col, color in zip(yearly.columns, STRATEGY_COLORS, strict=False):
        fig.add_bar(
            name=col,
            x=labels,
            y=yearly[col].to_numpy(),
            marker={"color": color, "cornerradius": 4},
            hovertemplate=f"{col} · %{{x}}: %{{y:.1%}}<extra></extra>",
        )
    _zero_line(fig)
    note = source + ("  ·  * anno parziale" if partial_years else "")
    _layout(fig, "Rendimenti per anno solare", source=note, y_title="Rendimento")
    fig.update_yaxes(tickformat=".0%")
    fig.update_layout(barmode="group", bargap=0.25, bargroupgap=0.05)
    return fig


def rolling_chart(
    series: Mapping[str, pd.Series], window_label: str, source: str = config.DATA_SOURCE_NOTE
) -> go.Figure:
    """Rolling annualised returns of each strategy."""
    fig = go.Figure()
    for (name, s), color in zip(series.items(), STRATEGY_COLORS, strict=False):
        fig.add_scatter(
            x=s.index,
            y=s.to_numpy(),
            name=name,
            mode="lines",
            line={"color": color, "width": 2},
            hovertemplate=f"{name}: %{{y:.1%}}<extra></extra>",
        )
    _zero_line(fig)
    _layout(
        fig,
        f"Rendimento mobile a {window_label} (annualizzato)",
        source=source,
        y_title="Rendimento annuo",
    )
    fig.update_layout(hovermode="x unified")
    fig.update_xaxes(hoverformat="%m/%Y", tickformat="%Y")
    fig.update_yaxes(tickformat=".0%")
    return fig


def correlation_heatmap(
    corr: pd.DataFrame,
    source: str = config.DATA_SOURCE_NOTE,
    title: str = "Correlazioni tra classi di attivo (rendimenti mensili)",
) -> go.Figure:
    """Correlation matrix with annotated cells (diverging scale, grey at zero).

    Rows and columns may carry different labels (e.g. full names on the rows and short
    tickers on the columns, so that long names do not crowd the horizontal axis).
    """
    x_labels = [config.ASSET_CLASS_SHORT.get(c, c) for c in corr.columns]
    labels = [config.ASSET_CLASS_SHORT.get(c, c) for c in corr.index]
    z = corr.to_numpy()
    text = [[f"{v:.2f}".replace(".", ",") for v in row] for row in z]
    fig = go.Figure(
        go.Heatmap(
            z=z,
            x=x_labels,
            y=labels,
            zmin=-1,
            zmax=1,
            colorscale=DIVERGING,
            text=text,
            texttemplate="%{text}",
            textfont={"size": 12},
            xgap=2,
            ygap=2,
            colorbar={"title": {"text": "ρ"}, "tickformat": ".1f"},
            hovertemplate="%{y} / %{x}: %{text}<extra></extra>",
        )
    )
    _layout(fig, title, source=source, legend=False, height=max(460, 140 + 42 * len(labels)))
    fig.update_yaxes(autorange="reversed", gridcolor=SURFACE)
    return fig


def contribution_chart(
    table: pd.DataFrame,
    source: str = config.DATA_SOURCE_NOTE,
    title: str = "Contributo al risultato per classe di attivo (€)",
) -> go.Figure:
    """Euro P&L by asset class and frictions (green gains, red losses, signed labels)."""
    t = table.iloc[::-1]
    colors = [POSITIVE if v >= 0 else NEGATIVE for v in t["Euro"]]
    fig = go.Figure(
        go.Bar(
            x=t["Euro"].to_numpy(),
            y=t["Voce"].to_list(),
            orientation="h",
            marker={"color": colors, "cornerradius": 4},
            text=[fmt_eur(v, 0, sign=True) for v in t["Euro"]],
            textposition="outside",
            cliponaxis=False,
            hovertemplate="%{y}: %{x:,.0f} €<extra></extra>",
        )
    )
    _layout(
        fig,
        title,
        source=source,
        legend=False,
        height=120 + 44 * len(t),
        x_title="Euro",
    )
    fig.update_xaxes(tickformat=",.0f", zeroline=True, zerolinecolor=AXIS)
    fig.update_yaxes(gridcolor=SURFACE)
    fig.update_layout(margin={"l": 10, "r": 90, "t": 56, "b": 92})
    return fig


# ---------------------------------------------------------------------------
# Monte Carlo
# ---------------------------------------------------------------------------
def fan_chart(
    percentiles: pd.DataFrame,
    goal: float | None,
    real: bool,
    source: str = "Fonte: simulazione Monte Carlo su rendimenti storici",
    phase_start_years: float | None = None,
) -> go.Figure:
    """Fan chart of wealth percentiles (5-95 and 25-75 bands, median line)."""
    years = percentiles.index.to_numpy() / config.MONTHS_PER_YEAR
    fig = go.Figure()
    bands = (
        (5, 95, BLUE_RAMP[0], "5°-95° percentile"),
        (25, 75, BLUE_RAMP[2], "25°-75° percentile"),
    )
    for lo, hi, color, name in bands:
        fig.add_scatter(
            x=years,
            y=percentiles[hi],
            mode="lines",
            line={"width": 0},
            showlegend=False,
            hoverinfo="skip",
        )
        fig.add_scatter(
            x=years,
            y=percentiles[lo],
            mode="lines",
            line={"width": 0},
            fill="tonexty",
            fillcolor=color,
            name=name,
            hoverinfo="skip",
        )
    fig.add_scatter(
        x=years,
        y=percentiles[50],
        mode="lines",
        name="Mediana",
        line={"color": BLUE_RAMP[-1], "width": 2},
        customdata=np.stack([percentiles[5], percentiles[95]], axis=1),
        hovertemplate=(
            "Anno %{x:.1f}<br>Mediana: %{y:,.0f} €"
            "<br>5°-95°: %{customdata[0]:,.0f} € – %{customdata[1]:,.0f} €<extra></extra>"
        ),
    )
    if goal is not None:
        fig.add_hline(
            y=goal,
            line={"color": INK, "width": 1.5, "dash": "dash"},
            annotation_text=f"Obiettivo {fmt_eur(goal, 0)}",
            annotation_position="top left",
            annotation_font={"color": INK, "size": 12},
        )
    if phase_start_years is not None:
        fig.add_vline(
            x=phase_start_years,
            line={"color": INK_MUTED, "width": 1, "dash": "dot"},
            annotation_text="Inizio prelievi",
            annotation_position="top right",
            annotation_font={"color": INK_SECONDARY, "size": 11},
        )
    kind = "reali (potere d'acquisto di oggi)" if real else "nominali"
    _layout(
        fig,
        f"Evoluzione del patrimonio — valori {kind}",
        source=source,
        y_title="Patrimonio (€)",
        x_title="Anni",
    )
    fig.update_yaxes(tickformat=",.0f", ticksuffix=" €", rangemode="tozero")
    fig.update_xaxes(tickformat=".0f")
    return fig


def final_histogram(
    final_values: np.ndarray, goal: float, source: str = "Fonte: simulazione Monte Carlo"
) -> go.Figure:
    """Distribution of terminal wealth, with the goal as a vertical reference line."""
    cap = float(np.percentile(final_values, 99.5))
    clipped = final_values[final_values <= cap]
    fig = go.Figure(
        go.Histogram(
            x=clipped,
            nbinsx=60,
            marker={"color": BLUE_RAMP[4], "line": {"color": SURFACE, "width": 1}},
            hovertemplate="%{x} €<br>Percorsi: %{y}<extra></extra>",
            name="Percorsi simulati",
        )
    )
    fig.add_vline(
        x=goal,
        line={"color": INK, "width": 1.5, "dash": "dash"},
        annotation_text=f"Obiettivo {fmt_eur(goal, 0)}",
        annotation_position="top right",
        annotation_font={"color": INK, "size": 12},
    )
    _layout(
        fig,
        "Distribuzione del patrimonio finale (nominale)",
        source=source + " · coda oltre il 99,5° percentile esclusa dal grafico",
        legend=False,
        x_title="Patrimonio finale (€)",
        y_title="Numero di percorsi",
    )
    fig.update_xaxes(tickformat=",.0f")
    fig.update_layout(bargap=0.02)
    return fig


def sensitivity_heatmap(grid: pd.DataFrame, title: str) -> go.Figure:
    """Success probability by monthly contribution (rows) and horizon (columns)."""
    z = grid.to_numpy(dtype=float)
    text = [[fmt_pct(v, 0) for v in row] for row in z]
    y_labels = [fmt_eur(c, 0) for c in grid.index]
    x_labels = [f"{h} anni" for h in grid.columns]
    scale = [[i / (len(BLUE_RAMP) - 1), c] for i, c in enumerate(BLUE_RAMP)]
    fig = go.Figure(
        go.Heatmap(
            z=z,
            x=x_labels,
            y=y_labels,
            zmin=0,
            zmax=1,
            colorscale=scale,
            text=text,
            texttemplate="%{text}",
            textfont={"size": 12},
            xgap=2,
            ygap=2,
            colorbar={"title": {"text": "Prob."}, "tickformat": ".0%"},
            hovertemplate="Versamento %{y} · %{x}: %{text}<extra></extra>",
        )
    )
    _layout(
        fig,
        title,
        source="Fonte: simulazione Monte Carlo (stessi percorsi casuali)",
        legend=False,
        height=440,
        x_title="Orizzonte",
        y_title="Versamento mensile",
    )
    fig.update_yaxes(gridcolor=SURFACE)
    return fig


# ---------------------------------------------------------------------------
# Stretch: stress test, frontier
# ---------------------------------------------------------------------------
def stress_chart(impacts: pd.Series, title: str = "Impatto stimato degli shock") -> go.Figure:
    """Horizontal bars of scenario impacts on the portfolio (signed labels)."""
    s = impacts.iloc[::-1]
    fig = go.Figure(
        go.Bar(
            x=s.to_numpy(),
            y=s.index.to_list(),
            orientation="h",
            marker={"color": [POSITIVE if v >= 0 else NEGATIVE for v in s], "cornerradius": 4},
            text=[fmt_pct(v, 1, sign=True) for v in s],
            textposition="outside",
            cliponaxis=False,
            hovertemplate="%{y}: %{x:.1%}<extra></extra>",
        )
    )
    _layout(
        fig,
        title,
        source="Ipotesi parametriche, non previsioni",
        legend=False,
        height=120 + 52 * len(s),
        x_title="Variazione del valore del portafoglio",
    )
    lo, hi = min(0.0, float(s.min())), max(0.0, float(s.max()))
    pad = 0.3 * max(hi - lo, 0.01)
    fig.update_xaxes(
        tickformat=".0%",
        zeroline=True,
        zerolinecolor=AXIS,
        range=[lo - pad if lo < 0 else -0.005, hi + pad if hi > 0 else 0.005],
    )
    fig.update_yaxes(gridcolor=SURFACE)
    fig.update_layout(margin={"l": 10, "r": 40, "t": 56, "b": 92})
    return fig


def frontier_chart(
    frontier: pd.DataFrame,
    points: Mapping[str, tuple[float, float]],
    source: str = config.DATA_SOURCE_NOTE,
) -> go.Figure:
    """Efficient frontier (vol, return) with highlighted portfolios."""
    fig = go.Figure()
    fig.add_scatter(
        x=frontier["volatility"],
        y=frontier["return"],
        mode="lines",
        name="Frontiera efficiente (vincolata)",
        line={"color": BLUE_RAMP[3], "width": 2},
        hovertemplate="Volatilità %{x:.1%}<br>Rendimento %{y:.1%}<extra></extra>",
    )
    symbols = ("circle", "diamond", "square", "triangle-up", "x")
    for (name, (vol, ret)), color, symbol in zip(
        points.items(),
        (PORTFOLIO_COLOR, BENCHMARK_COLOR, COMPARISON_COLOR, INK, INK_MUTED),
        symbols,
        strict=False,
    ):
        fig.add_scatter(
            x=[vol],
            y=[ret],
            mode="markers+text",
            name=name,
            text=[name],
            textposition="top center",
            marker={
                "size": 12,
                "color": color,
                "symbol": symbol,
                "line": {"color": SURFACE, "width": 2},
            },
            hovertemplate=(
                f"{name}<br>Volatilità %{{x:.1%}}<br>Rendimento %{{y:.1%}}<extra></extra>"
            ),
        )
    _layout(
        fig,
        "Frontiera efficiente su dati storici (rendimento medio annuo vs volatilità)",
        source=source,
        x_title="Volatilità annua",
        y_title="Rendimento medio annuo",
        height=480,
    )
    fig.update_xaxes(tickformat=".0%", showgrid=True, gridcolor=GRID)
    fig.update_yaxes(tickformat=".0%")
    return fig


def sustainability_curve(
    thresholds: np.ndarray, current: float, target_probability: float
) -> go.Figure:
    """Share of scenarios that sustain each monthly withdrawal for the whole phase."""
    upper = max(float(np.percentile(thresholds, 95)) * 1.2, current * 1.5, 100.0)
    amounts = np.linspace(0.0, upper, 160)
    sorted_thr = np.sort(thresholds)
    share = 1.0 - np.searchsorted(sorted_thr, amounts, side="left") / len(sorted_thr)
    fig = go.Figure(
        go.Scatter(
            x=amounts,
            y=share,
            mode="lines",
            line={"color": PORTFOLIO_COLOR, "width": 2},
            name="Probabilità che il patrimonio duri",
            hovertemplate="Prelievo %{x:,.0f} €<br>Probabilità %{y:.0%}<extra></extra>",
        )
    )
    fig.add_hline(
        y=target_probability,
        line={"color": INK_MUTED, "width": 1, "dash": "dot"},
        annotation_text=f"Probabilità obiettivo {fmt_pct(target_probability, 0)}",
        annotation_position="bottom left",
        annotation_font={"color": INK_SECONDARY, "size": 11},
    )
    if current > 0:
        fig.add_vline(
            x=current,
            line={"color": INK, "width": 1.5, "dash": "dash"},
            annotation_text=f"Prelievo scelto {fmt_eur(current, 0)}",
            annotation_position="top right",
            annotation_font={"color": INK, "size": 12},
        )
    _layout(
        fig,
        "Sostenibilità dei prelievi: probabilità che il patrimonio duri",
        source="Fonte: simulazione Monte Carlo",
        legend=False,
        x_title="Prelievo mensile (€ di oggi)",
        y_title="Probabilità",
    )
    fig.update_xaxes(tickformat=",.0f", ticksuffix=" €")
    fig.update_yaxes(tickformat=".0%", range=[0, 1.02])
    return fig
