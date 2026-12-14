"""Komponen tampilan bersama: gaya, header halaman, filter, dan kotak catatan."""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

# template grafik bersama: gaya putih + format angka Indonesia (koma desimal, titik ribuan)
pio.templates["olist"] = go.layout.Template(pio.templates["plotly_white"])
pio.templates["olist"].layout.separators = ",."
pio.templates["olist"].layout.font = dict(family="sans-serif", size=12, color="#16113A")
pio.templates.default = "olist"

PRIMARY = "#6D28D9"
LATE = "#D9480F"
ONTIME = "#2B8A3E"
MUTED = "#868E96"

CSS = """
<style>
.block-container {padding-top: 2rem; max-width: 1250px;}
h1 {font-size: 1.9rem !important; margin-bottom: .2rem !important;}
.subtitle {color:#5C5F7A; margin-top:-.3rem; margin-bottom:1.2rem; font-size:1rem;}
[data-testid="stMetric"] {background:#fff; border:1px solid #E9E3FF; border-radius:12px; padding:.75rem 1rem;}
[data-testid="stMetricLabel"] p {font-size:.85rem; color:#5C5F7A;}
.note {background:#F6F3FF; border-left:4px solid #6D28D9; padding:.7rem 1rem; border-radius:6px; font-size:.92rem; margin:.4rem 0 1rem;}
.warnbox {background:#FFF4E6; border-left:4px solid #D9480F; padding:.7rem 1rem; border-radius:6px; font-size:.92rem; margin:.4rem 0 1rem;}
.badge {display:inline-block; padding:.45rem 1.1rem; border-radius:999px; font-weight:700; font-size:1.15rem;}
.badge-high {background:#FFE8D9; color:#A63C06;}
.badge-low {background:#E6F4EA; color:#1E6B34;}
.insight {background:#fff; border:1px solid #E9E3FF; border-radius:12px; padding:.9rem 1.1rem; margin-bottom:.8rem;}
.insight b {color:#16113A;}
</style>
"""


def setup() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def header(title: str, subtitle: str) -> None:
    st.title(title)
    st.markdown(f'<div class="subtitle">{subtitle}</div>', unsafe_allow_html=True)


def note(text: str, kind: str = "note") -> None:
    st.markdown(f'<div class="{ "warnbox" if kind == "warn" else "note"}">{text}</div>', unsafe_allow_html=True)


def pct(x: float, d: int = 1) -> str:
    return f"{x * 100:.{d}f}%".replace(".", ",")


def num(x: float) -> str:
    return f"{x:,.0f}".replace(",", ".")


def order_filters(df: pd.DataFrame, key: str) -> pd.DataFrame:
    """Filter di sidebar: rentang bulan, region pelanggan, kategori produk."""
    with st.sidebar:
        st.markdown("**Filter data**")
        months = sorted(df["month"].unique())
        start, end = st.select_slider("Periode pembelian", options=months, value=(months[0], months[-1]),
                                      format_func=lambda m: pd.Timestamp(m).strftime("%b %Y"), key=f"{key}_period")
        regions = sorted(df["customer_region"].dropna().unique())
        sel_r = st.multiselect("Region pelanggan", regions, default=[], placeholder="Semua region", key=f"{key}_region")
        cats = sorted(df["product_category"].dropna().unique())
        sel_c = st.multiselect("Kategori produk", cats, default=[], placeholder="Semua kategori", key=f"{key}_cat")
    out = df[(df["month"] >= start) & (df["month"] <= end)]
    if sel_r:
        out = out[out["customer_region"].isin(sel_r)]
    if sel_c:
        out = out[out["product_category"].isin(sel_c)]
    with st.sidebar:
        st.caption(f"{num(len(out))} dari {num(len(df))} order terpilih")
    return out
