"""Grafik Plotly dengan gaya seragam."""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go

from app.components.ui import LATE, MUTED, ONTIME, PRIMARY

FONT = dict(family="sans-serif", size=12, color="#16113A")


def _p(v: float) -> str:
    return f"{v:.1%}".replace(".", ",")


def _layout(fig: go.Figure, title: str | None = None, height: int = 360) -> go.Figure:
    fig.update_layout(template="olist", font=FONT, height=height, margin=dict(l=10, r=10, t=50 if title else 15, b=10),
                      title=dict(text=title, x=0, xanchor="left", font=dict(size=15)) if title else None,
                      hoverlabel=dict(bgcolor="white"), showlegend=False)
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(gridcolor="#EEEEF5")
    return fig


def rate_table(df: pd.DataFrame, by: str, min_n: int = 0) -> pd.DataFrame:
    g = df.groupby(by, observed=True)["is_late_delivery"].agg(late_rate="mean", orders="size").reset_index()
    return g[g.orders >= min_n]


def hbar_rate(g: pd.DataFrame, cat: str, overall: float, title: str, highlight: float | None = 1.5,
              height: int | None = None) -> go.Figure:
    g = g.sort_values("late_rate")
    colors = [LATE if highlight and v > overall * highlight else PRIMARY for v in g.late_rate]
    fig = go.Figure(go.Bar(x=g.late_rate, y=g[cat].astype(str), orientation="h", marker_color=colors,
                           customdata=g.orders, text=[_p(v) for v in g.late_rate], textposition="outside",
                           hovertemplate="%{y}<br>late rate %{x:.1%}<br>%{customdata:,} order<extra></extra>"))
    fig.add_vline(x=overall, line_dash="dash", line_color=MUTED,
                  annotation_text=f"rata-rata {_p(overall)}", annotation_position="top")
    fig.update_xaxes(tickformat=".0%", range=[0, g.late_rate.max() * 1.25 if len(g) else 1])
    return _layout(fig, title, height or max(300, 22 * len(g) + 80))


def vbar_rate(g: pd.DataFrame, cat: str, overall: float, title: str, xlabel: str = "") -> go.Figure:
    fig = go.Figure(go.Bar(x=g[cat].astype(str), y=g.late_rate, marker_color=PRIMARY, customdata=g.orders,
                           text=[_p(v) for v in g.late_rate], textposition="outside",
                           hovertemplate="%{x}<br>late rate %{y:.1%}<br>%{customdata:,} order<extra></extra>"))
    fig.add_hline(y=overall, line_dash="dash", line_color=MUTED,
                  annotation_text=f"rata-rata {_p(overall)}", annotation_position="top left")
    fig.update_yaxes(tickformat=".0%", range=[0, max(g.late_rate.max(), overall) * 1.25])
    fig.update_xaxes(title=xlabel)
    return _layout(fig, title)


def monthly_trend(m: pd.DataFrame, overall: float) -> go.Figure:
    from plotly.subplots import make_subplots
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.62, 0.38], vertical_spacing=0.08,
                        subplot_titles=("Late rate per bulan pembelian", "Jumlah order per bulan"))
    fig.add_trace(go.Scatter(x=m.month, y=m.late_rate, mode="lines+markers", line=dict(color=LATE, width=2.5),
                             marker=dict(size=7), hovertemplate="%{x|%b %Y}<br>late rate %{y:.1%}<extra></extra>"), 1, 1)
    fig.add_hline(y=overall, line_dash="dash", line_color=MUTED, row=1, col=1)
    fig.add_trace(go.Bar(x=m.month, y=m.orders, marker_color=PRIMARY,
                         hovertemplate="%{x|%b %Y}<br>%{y:,} order<extra></extra>"), 2, 1)
    fig.update_yaxes(tickformat=".0%", row=1, col=1)
    fig.update_annotations(font_size=14, x=0, xanchor="left")
    return _layout(fig, None, 520)


def _interp_color(t: float) -> str:
    """0 -> ungu muda, 0,35 -> ungu, 1 -> oranye (skala sama dengan colorbar)."""
    stops = [(0, (243, 237, 255)), (0.35, (177, 151, 252)), (1, (217, 72, 15))]
    for (t0, c0), (t1, c1) in zip(stops, stops[1:]):
        if t <= t1:
            f = (t - t0) / (t1 - t0) if t1 > t0 else 0
            return "rgb({},{},{})".format(*[round(a + (b - a) * f) for a, b in zip(c0, c1)])
    return "rgb(217,72,15)"


def choropleth(g: pd.DataFrame, geojson: dict, overall: float) -> go.Figure:
    """Peta negara bagian digambar dari GeoJSON lokal (tanpa unduhan peta dari CDN)."""
    zmax = max(0.2, float(g.late_rate.max()))
    rate = dict(zip(g.customer_state, g.late_rate))
    n = dict(zip(g.customer_state, g.orders))
    fig = go.Figure()
    for feat in geojson["features"]:
        uf = feat["properties"]["sigla"]
        geom = feat["geometry"]
        polys = geom["coordinates"] if geom["type"] == "MultiPolygon" else [geom["coordinates"]]
        r = rate.get(uf)
        color = _interp_color(min(r / zmax, 1)) if r is not None else "#F1F3F5"
        hover = f"{uf}<br>late rate {r:.1%}<br>{n.get(uf, 0):,} order".replace(",", ".") if r is not None else f"{uf}<br>tidak ada data"
        for poly in polys:
            ring = poly[0]
            fig.add_trace(go.Scatter(x=[c[0] for c in ring], y=[c[1] for c in ring], fill="toself", mode="lines",
                                     line=dict(color="white", width=0.8), fillcolor=color, hoverinfo="text",
                                     text=hover, hoveron="fills", showlegend=False))
    # titik bantu untuk colorbar
    fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", showlegend=False, hoverinfo="skip",
                             marker=dict(colorscale=[[0, "#F3EDFF"], [0.35, "#B197FC"], [1, LATE]], cmin=0, cmax=zmax,
                                         color=[0], showscale=True, colorbar=dict(title="late rate", tickformat=".0%", thickness=12))))
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False, scaleanchor="x", scaleratio=1)
    return _layout(fig, f"Late rate per negara bagian pelanggan (rata-rata {_p(overall)})", 520)


def outcome_bar(on_time: int, late: int) -> go.Figure:
    tot = on_time + late
    fig = go.Figure(go.Bar(x=[on_time, late], y=["Tepat waktu", "Terlambat"], orientation="h",
                           marker_color=[ONTIME, LATE], text=[f"{on_time:,} ({_p(on_time / tot)})".replace(",", ".", 1), f"{late:,} ({_p(late / tot)})".replace(",", ".", 1)],
                           textposition="auto", hovertemplate="%{y}: %{x:,}<extra></extra>"))
    return _layout(fig, "Status pengiriman", 220)
