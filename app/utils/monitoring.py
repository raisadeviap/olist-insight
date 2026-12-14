"""Perhitungan monitoring: Population Stability Index (PSI) dan pemicu review model.

PSI = sum((p_now - p_ref) * ln(p_now / p_ref)) atas bin desil data acuan (train).
Ambang yang umum dipakai: < 0,10 stabil · 0,10–0,25 perlu diperhatikan · > 0,25 bergeser signifikan.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

PSI_WARN, PSI_ALERT = 0.10, 0.25
MIN_ROWS = 100  # di bawah ini PSI terlalu bising untuk ditafsirkan

# pemicu review model (dipakai halaman Monitoring dan dokumen monitoring plan)
TRIGGERS = {
    "psi_alert": f"PSI fitur penting > {PSI_ALERT}",
    "flag_rate": "Proporsi order ditandai berisiko berbeda > 2× dari acuan validation",
    "invalid_rate": "Input ditolak > 5% dari permintaan",
    "unseen_category": "Kategori/negara bagian baru > 2% dari order",
    "latency": "Waktu respons p95 > 2.000 ms",
    "recall_drop": "Saat label aktual tersedia: recall kelas terlambat turun > 20% relatif terhadap test, atau PR-AUC lift < 1,5×",
}


def psi_numeric(values: pd.Series, ref: dict) -> float | None:
    v = pd.to_numeric(values, errors="coerce").dropna()
    if len(v) < MIN_ROWS:
        return None
    bins = np.r_[-np.inf, ref["edges"], np.inf]
    now = np.histogram(v, bins=bins)[0] / len(v)
    return _psi(now, np.array(ref["props"]))


def psi_categorical(values: pd.Series, ref: dict) -> float | None:
    v = values.dropna().astype(str)
    if len(v) < MIN_ROWS:
        return None
    cats = list(ref)
    now = v.value_counts(normalize=True)
    p_now = np.array([now.get(c, 0.0) for c in cats] + [1 - now.reindex(cats).fillna(0).sum()])
    p_ref = np.array([ref[c] for c in cats] + [0.0])
    return _psi(p_now, p_ref)


def psi_scores(scores: pd.Series, ref: dict) -> float | None:
    s = pd.to_numeric(scores, errors="coerce").dropna()
    if len(s) < MIN_ROWS:
        return None
    now = np.histogram(s.clip(0, 1), bins=ref["edges"])[0] / len(s)
    return _psi(now, np.array(ref["props"]))


def _psi(p_now: np.ndarray, p_ref: np.ndarray, eps: float = 1e-4) -> float:
    a, b = np.clip(p_now, eps, None), np.clip(p_ref, eps, None)
    return float(np.sum((a - b) * np.log(a / b)))


def status(psi: float | None) -> str:
    if psi is None:
        return "data belum cukup"
    return "stabil" if psi < PSI_WARN else ("perlu diperhatikan" if psi < PSI_ALERT else "bergeser signifikan")
