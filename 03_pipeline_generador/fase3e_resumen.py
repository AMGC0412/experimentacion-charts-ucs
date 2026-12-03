#!/usr/bin/env python3 -I
"""Fase 3e: resumen estadístico de la comparación A/B/C/D/E + BASE.

Criterio de mejora (pregunta clave): B debe superar a A y a C en la mayoría de
canciones y semillas, con diferencias pareadas por canción (bootstrap IC 95 %).
"""
import json
from pathlib import Path

import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]  # raíz del repositorio
fm.fontManager.addfont('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf')
plt.rcParams.update({'font.sans-serif': ['DejaVu Sans'], 'axes.unicode_minus': False,
                     'figure.dpi': 200, 'savefig.dpi': 200, 'savefig.bbox': 'tight',
                     'axes.spines.top': False, 'axes.spines.right': False})

BASE = Path(str(RAIZ / "work/piu_2026_12_03"))
EV = BASE / "eval"
FIGS = BASE / "figuras"
FIGS.mkdir(exist_ok=True)
CONDS = ["BASE", "A", "B", "C", "D", "E"]
NOMBRES = {"BASE": "Línea base\n(umbral onset)", "A": "A\nsolo audio", "B": "B\naudio+pose",
           "C": "C\naudio+pose ajena", "D": "D\nsolo pose", "E": "E\npose-dropout\n(genera sin pose)"}
COL = {"BASE": "#9CA3AF", "A": "#3B82F6", "B": "#009988", "C": "#EE7733", "D": "#AA3377", "E": "#66CCEE"}

df = pd.read_csv(EV / "resultados_por_chart.csv")
df = df[(df["timing"] == "original") & (df["dec"] == "presupuesto")]
d25 = df[df["tol_ms"] == 25]
d20 = df[df["tol_ms"] == 20]

def tabla_f1(d):
    g = d.groupby("cond")["f1"].agg(["mean", "std", "count"])
    return g

def pareada(d, c1, c2):
    """Diferencia F1(c2)-F1(c1) por (song, seed); IC bootstrap y signo."""
    p1 = d[d["cond"] == c1].groupby(["song", "seed"])["f1"].mean()
    p2 = d[d["cond"] == c2].groupby(["song", "seed"])["f1"].mean()
    un = p1.index.union(p2.index)
    p1 = p1.reindex(un); p2 = p2.reindex(un)
    dif = (p2 - p1).dropna()
    if len(dif) == 0:
        return {"n": 0}
    rng = np.random.default_rng(7)
    boots = [float(rng.choice(dif.values, len(dif), True).mean()) for _ in range(10000)]
    return {"n": int(len(dif)), "delta_media": float(dif.mean()),
            "ic95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
            "wins": int((dif > 0).sum()), "ties": int((dif == 0).sum()),
            "losses": int((dif < 0).sum())}

res = {"f1_25ms": {c: {"media": float(d25[d25.cond == c]["f1"].mean()),
                       "std": float(d25[d25.cond == c]["f1"].std()),
                       "n": int(len(d25[d25.cond == c]))} for c in CONDS if (d25.cond == c).any()},
       "f1_20ms": {c: {"media": float(d20[d20.cond == c]["f1"].mean()),
                       "std": float(d20[d20.cond == c]["f1"].std())} for c in CONDS if (d20.cond == c).any()},
       "paneles_25": {c: float(d25[d25.cond == c]["panel_exact"].mean()) for c in CONDS if (d25.cond == c).any()},
       "tipo_25": {c: float(d25[d25.cond == c]["tipo_ok"].mean()) for c in CONDS if (d25.cond == c).any()},
       "densidad_ratio_25": {c: float((d25[d25.cond == c]["n_pred"] / d25[d25.cond == c]["n_gt"].clip(lower=1)).mean())
                             for c in CONDS if (d25.cond == c).any()},
       "pareadas_25": {"B-A": pareada(d25, "A", "B"), "B-C": pareada(d25, "C", "B"),
                       "E-A": pareada(d25, "A", "E"), "B-D": pareada(d25, "D", "B")},
       "timing_estimado_25": {},
       "por_dificultad": {}}

dt = df[df["tol_ms"] == 25]
for c in ["A", "B", "C", "D", "E"]:
    m = dt[dt.cond == c].groupby("dif")["f1"].mean().round(3).to_dict()
    res["por_dificultad"][c] = m
# timing estimado vs original (25 ms)
dte = df[(df["tol_ms"] == 25) & (df["timing"] == "estimado")]
for c in ["A", "B", "C", "D", "E"]:
    if (dte.cond == c).any() and (dt.cond == c).any():
        res["timing_estimado_25"][c] = {
            "original": float(dt[dt.cond == c]["f1"].mean()),
            "estimado": float(dte[dte.cond == c]["f1"].mean())}

(EV / "resumen_experimentos.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")

# ── figuras ──
fig, ax = plt.subplots(figsize=(10.5, 5.2), constrained_layout=True)
xs = np.arange(len([c for c in CONDS if (d25.cond == c).any()]))
for i, c in enumerate([c for c in CONDS if (d25.cond == c).any()]):
    v = d25[d25.cond == c]
    medias_cancion = v.groupby("song")["f1"].mean()
    ax.bar(i, v["f1"].mean(), width=0.62, color=COL[c], edgecolor="white", zorder=3)
    ax.errorbar(i, v["f1"].mean(), yerr=v["f1"].std(), color="#374151", capsize=3, zorder=4)
    ax.scatter(np.full(len(medias_cancion), i) + np.linspace(-0.18, 0.18, len(medias_cancion)),
               medias_cancion, s=22, color="white", edgecolor="#374151", lw=0.8, zorder=5)
ax.set_xticks(xs)
ax.set_xticklabels([NOMBRES[c] for c in CONDS if (d25.cond == c).any()], fontsize=9)
ax.set_ylabel("F1 de onsets a ±25 ms (test)")
ax.set_title("Colocación por condición (media ± desviación; puntos = media por canción)", loc="left")
ax.yaxis.grid(True, alpha=0.1); ax.set_axisbelow(True)
fig.savefig(FIGS / "fig_f1_condiciones.png", facecolor="white")
plt.close(fig)

fig, ax = plt.subplots(figsize=(10.5, 4.6), constrained_layout=True)
etiquetas = ["B − A", "B − C", "E − A", "B − D"]
valores = [res["pareadas_25"]["B-A"]["delta_media"], res["pareadas_25"]["B-C"]["delta_media"],
           res["pareadas_25"]["E-A"]["delta_media"], res["pareadas_25"]["B-D"]["delta_media"]]
ics = [res["pareadas_25"][k]["ic95"] for k in ["B-A", "B-C", "E-A", "B-D"]]
cols = [COL["B"], COL["C"], COL["E"], COL["D"]]
ax.bar(np.arange(4), valores, width=0.56, color=cols, edgecolor="white", zorder=3,
       yerr=[[v - lo for v, (lo, hi) in zip(valores, ics)], [hi - v for v, (lo, hi) in zip(valores, ics)]],
       error_kw=dict(ecolor="#374151", capsize=3))
ax.axhline(0, color="#374151", lw=1.2)
ax.set_xticks(np.arange(4)); ax.set_xticklabels(etiquetas, fontsize=10)
ax.set_ylabel("ΔF1 ±25 ms (media pareada por canción×semilla)")
ax.set_title("Diferencias pareadas con IC 95 % (bootstrap)", loc="left")
ax.yaxis.grid(True, alpha=0.1); ax.set_axisbelow(True)
fig.savefig(FIGS / "fig_pareadas.png", facecolor="white")
plt.close(fig)

print(json.dumps(res, indent=1, ensure_ascii=False)[:3000])
