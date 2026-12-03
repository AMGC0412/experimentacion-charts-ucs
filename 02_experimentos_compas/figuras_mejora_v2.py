#!/usr/bin/env python3 -I
"""Figuras de la mejora del modelo con features v2 (arsenal técnico)."""
import json
from pathlib import Path

import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

RAIZ = Path(__file__).resolve().parents[1]  # raíz del repositorio
fm.fontManager.addfont('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf')
plt.rcParams.update({
    'font.sans-serif': ['DejaVu Sans'], 'axes.unicode_minus': False,
    'figure.facecolor': '#FFFFFF', 'axes.facecolor': '#FFFFFF',
    'axes.edgecolor': '#E5E7EB', 'axes.linewidth': 0.8,
    'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': False,
    'xtick.major.size': 0, 'ytick.major.size': 0, 'xtick.labelsize': 9, 'ytick.labelsize': 9,
    'axes.labelsize': 10, 'axes.titlesize': 13, 'axes.titleweight': 'bold', 'axes.titlepad': 14,
    'legend.frameon': False, 'legend.fontsize': 9,
    'figure.dpi': 200, 'savefig.dpi': 200, 'savefig.bbox': 'tight',
    'savefig.facecolor': '#FFFFFF', 'savefig.pad_inches': 0.3,
})

C_BLUE = '#3B82F6'
G700, G500, G400, G300, G200 = '#374151', '#6B7280', '#9CA3AF', '#D1D5DB', '#E5E7EB'
VERDE = '#009988'
NARANJA = '#EE7733'

BASE = Path(str(RAIZ / "work/dataset2_2026-12-03"))
FIGS = BASE / "figuras"
FIGS.mkdir(exist_ok=True)

res = json.loads((BASE / "resultados_mejora_v2.json").read_text(encoding="utf-8"))
pred = pd.read_parquet(BASE / "predicciones_mejora_v2.parquet")

OBJ = ["dens_z", "rep_score", "espejo_score"]
NOMBRES = {"dens_z": "Densidad (z)", "rep_score": "Repetición", "espejo_score": "Espejo"}
CONDS = ["Base_A", "V2_A", "BaseV2"]
NOMBRES_COND = {"Base_A": "Base (audio v1)", "V2_A": "Arsenal v2", "BaseV2": "Base + v2"}
COLORES = {"Base_A": G400, "V2_A": VERDE, "BaseV2": C_BLUE}

def save(fig, path):
    fig.savefig(path, dpi=200, facecolor='white', bbox_inches='tight')
    plt.close(fig)
    print(f"OK {path} ({path.stat().st_size/1024:.0f} KB)")

# ── Figura v2-1: rho por objetivo, condición y modelo (dos paneles) ──
fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.4), constrained_layout=True)
for ax, modelo, titulo in zip(axes, ["ridge", "hgb"], ["Ridge (lineal)", "Gradient boosting"]):
    x = np.arange(len(OBJ))
    ancho = 0.26
    for j, cond in enumerate(CONDS):
        vals = [res["objetivos"][o][modelo][cond]["rho_pooled"] for o in OBJ]
        ax.bar(x + (j - 1) * ancho, vals, width=ancho * 0.92, color=COLORES[cond],
               label=NOMBRES_COND[cond], edgecolor='white', linewidth=0.4, zorder=3)
    ax.set_xticks(x)
    ax.set_xticklabels([NOMBRES[o] for o in OBJ], fontsize=10)
    ax.set_ylabel('ρ de Spearman fuera de muestra')
    ax.set_title(titulo, loc='left', fontsize=12)
    ax.legend(loc='upper right')
    ax.yaxis.grid(True, alpha=0.08, color=G300)
    ax.set_axisbelow(True)
save(fig, FIGS / "figv2_1_rho_por_condicion.png")

# ── Figura v2-2: mejora por canción (Base+V2 − Base) con IC, por objetivo y modelo ──
fig, ax = plt.subplots(figsize=(12.0, 5.4))
rng = np.random.default_rng(7)
grupos, etiquetas, colores = [], [], []
for o in OBJ:
    for modelo, color in [("ridge", C_BLUE), ("hgb", VERDE)]:
        pr = res["objetivos"][o][modelo]["prueba_mejora"]
        grupos.append((pr["delta_media"], pr["ic95"][0], pr["ic95"][1]))
        etiquetas.append(f"{NOMBRES[o]}\n{'ridge' if modelo == 'ridge' else 'boosting'}")
        colores.append(color)
x = np.arange(len(grupos))
medias = [g[0] for g in grupos]
err_low = [g[0] - g[1] for g in grupos]
err_hi = [g[2] - g[0] for g in grupos]
ax.bar(x, medias, width=0.62, color=colores, edgecolor='white', linewidth=0.4, zorder=3,
       yerr=[err_low, err_hi], error_kw=dict(ecolor=G500, lw=1.2, capsize=3, zorder=4))
ax.axhline(0, color=G700, lw=1.2, zorder=2)
ax.set_xticks(x)
ax.set_xticklabels(etiquetas, fontsize=9)
ax.set_ylabel('Δρ por canción (media, IC 95 % bootstrap)')
ax.set_title('Mejora del arsenal v2 sobre la base de audio (por canción, LOO)', loc='left')
ax.yaxis.grid(True, alpha=0.08, color=G300)
ax.set_axisbelow(True)
save(fig, FIGS / "figv2_2_mejora_por_cancion.png")

# ── Figura v2-3: predicho vs real, densidad: base vs base+v2 (ridge) ──
sub = pred[(pred["objetivo"] == "dens_z") & (pred["modelo"] == "ridge")]
fig = plt.figure(figsize=(12.5, 5.6), constrained_layout=True)
gs = fig.add_gridspec(1, 2, wspace=0.18)
for k, cond in enumerate(["Base_A", "BaseV2"]):
    ax = fig.add_subplot(gs[0, k])
    d = sub[sub["condicion"] == cond]
    ax.scatter(d["real"], d["pred"], s=14, alpha=0.25,
               color=COLORES[cond], edgecolors='none', zorder=3)
    lims = [min(d["real"].min(), d["pred"].min()) - 0.2, max(d["real"].max(), d["pred"].max()) + 0.2]
    ax.plot(lims, lims, color=G400, lw=1.2, ls='--', zorder=2)
    rho = res["objetivos"]["dens_z"]["ridge"][cond]["rho_pooled"]
    ax.set_title(f"{NOMBRES_COND[cond]}: ρ = {rho:.3f}", loc='left', fontsize=12)
    ax.set_xlabel('Densidad real del compás (z del chart)')
    if k == 0:
        ax.set_ylabel('Densidad predicha (fuera de muestra)')
    ax.set_xlim(lims); ax.set_ylim(lims)
    ax.yaxis.grid(True, alpha=0.08, color=G300)
    ax.set_axisbelow(True)
save(fig, FIGS / "figv2_3_densidad_base_vs_v2.png")

# ── Figura v2-4: presupuesto global NPS ──
if "presupuesto_global" in res:
    pg = res["presupuesto_global"]
    fig, ax = plt.subplots(figsize=(6.8, 4.6), constrained_layout=True)
    etiqueta = (f"ρ = {pg['rho_pooled']:.3f}\nR² = {pg['r2_pooled']:.3f}\n"
                f"MAE = {pg['mae_nps']:.2f} notas/s\n({pg['n_charts']} charts)")
    ax.text(0.5, 0.5, etiqueta, ha='center', va='center', fontsize=13, color=G700)
    ax.set_title('Presupuesto global por chart (notas/s) desde rasgos de canción', loc='left', fontsize=11)
    ax.axis('off')
    save(fig, FIGS / "figv2_4_presupuesto_global.png")

print("Figuras v2 generadas en", FIGS)
