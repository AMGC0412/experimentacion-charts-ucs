#!/usr/bin/env python3 -I
"""Figuras del informe HE0 (resultados ridge; incluye HGB si ya terminó)."""
import json
from pathlib import Path

import matplotlib
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]  # raíz del repositorio
fm.fontManager.addfont('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf')
plt.rcParams.update({
    'font.sans-serif': ['DejaVu Sans'],
    'axes.unicode_minus': False,
    'figure.facecolor': '#FFFFFF', 'axes.facecolor': '#FFFFFF',
    'axes.edgecolor': '#E5E7EB', 'axes.linewidth': 0.8,
    'axes.spines.top': False, 'axes.spines.right': False,
    'axes.grid': False,
    'xtick.major.size': 0, 'ytick.major.size': 0,
    'xtick.labelsize': 9, 'ytick.labelsize': 9,
    'axes.labelsize': 10, 'axes.titlesize': 13, 'axes.titleweight': 'bold', 'axes.titlepad': 14,
    'legend.frameon': False, 'legend.fontsize': 9,
    'figure.dpi': 200, 'savefig.dpi': 200, 'savefig.bbox': 'tight',
    'savefig.facecolor': '#FFFFFF', 'savefig.pad_inches': 0.3,
})

C_BLUE = '#3B82F6'
G900, G700, G500, G400, G300, G200 = '#111827', '#374151', '#6B7280', '#9CA3AF', '#D1D5DB', '#E5E7EB'
NARANJA = '#EE7733'  # Paul Tol, daltónico-seguro

BASE = Path(str(RAIZ / "work/dataset2_2026-12-03"))
FIGS = BASE / "figuras"
FIGS.mkdir(exist_ok=True)

res = json.loads((BASE / "resultados_he0.json").read_text(encoding="utf-8"))
pred = pd.read_parquet(BASE / "predicciones_oof.parquet")
hgb_path = BASE / "resultados_he0_hgb.json"
hgb = json.loads(hgb_path.read_text(encoding="utf-8")) if hgb_path.exists() else None

NOMBRES_OBJ = {
    "dens_z": "Densidad (z)",
    "rep_score": "Repetición",
    "espejo_score": "Espejo",
    "balance_izq_der": "Balance I-D",
    "entropia_carriles": "Entropía carriles",
}
CONDICIONES = ["A", "D2", "D3", "A+D2", "A+D3", "A+D2+D3", "A+D2ajena"]
NOMBRES_COND = {"A": "Audio", "D2": "Danza 2D", "D3": "Danza 3D", "A+D2": "Audio+D2",
                "A+D3": "Audio+D3", "A+D2+D3": "A+D2+D3", "A+D2ajena": "Audio+danza ajena"}
OBJETIVOS = ["dens_z", "rep_score", "espejo_score", "balance_izq_der", "entropia_carriles"]

def clean_axis(ax, grid=True):
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    if grid:
        ax.yaxis.grid(True, alpha=0.08, color=G300)
        ax.set_axisbelow(True)

def save(fig, path):
    fig.savefig(path, dpi=200, facecolor='white', bbox_inches='tight')
    plt.close(fig)
    print(f"OK {path} ({path.stat().st_size/1024:.0f} KB)")

# ─── Figura 1: mapa de calor rho por objetivo x condición ───
matriz = np.array([[res["objetivos"][o][c]["rho_pooled"] for c in CONDICIONES] for o in OBJETIVOS])
fig, ax = plt.subplots(figsize=(11.5, 5.2))
from matplotlib.colors import LinearSegmentedColormap
cmap = LinearSegmentedColormap.from_list('bc', ['#FFFFFF', C_BLUE])
im = ax.imshow(matriz, cmap=cmap, aspect='auto', vmin=0, vmax=matriz.max())
for i in range(len(OBJETIVOS)):
    for j in range(len(CONDICIONES)):
        v = matriz[i, j]
        color = 'white' if v > matriz.max() * 0.6 else G700
        ax.text(j, i, f'{v:+.2f}', ha='center', va='center', fontsize=10.5, color=color,
                fontweight='bold' if CONDICIONES[j] in ("A", "A+D2") else 'normal')
ax.set_xticks(range(len(CONDICIONES)))
ax.set_xticklabels([NOMBRES_COND[c] for c in CONDICIONES], fontsize=10)
ax.set_yticks(range(len(OBJETIVOS)))
ax.set_yticklabels([NOMBRES_OBJ[o] for o in OBJETIVOS], fontsize=10.5)
ax.set_title('Correlación fuera de muestra (Spearman ρ) por objetivo y condición — LOO por canción', loc='left')
cbar = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.06, shrink=0.85)
cbar.outline.set_visible(False)
cbar.ax.tick_params(labelsize=8)
for spine in ax.spines.values():
    spine.set_visible(True)
    spine.set_color(G200)
save(fig, FIGS / "fig1_rho_objetivo_condicion.png")

# ─── Figura 2: deltas por canción (propia vs ajena) con IC bootstrap ───
rng = np.random.default_rng(7)
def delta_ci(obj, cond_base, cond_alt, n_boot=5000):
    base = res["objetivos"][obj][cond_base]["rho_por_cancion"]
    alt = res["objetivos"][obj][cond_alt]["rho_por_cancion"]
    d = np.array([alt.get(s, np.nan) - base.get(s, np.nan) for s in base])
    d = d[~np.isnan(d)]
    medias = [np.mean(rng.choice(d, len(d), replace=True)) for _ in range(n_boot)]
    return np.mean(d), np.percentile(medias, 2.5), np.percentile(medias, 97.5)

series = [("Danza propia (2D)", "A", "A+D2", C_BLUE)]
if hgb:
    series.append(("Danza propia (2D, boosting)", None, None, '#009988'))
x = np.arange(len(OBJETIVOS))
ancho = 0.35 if len(series) > 1 else 0.5
fig, ax = plt.subplots(figsize=(11.5, 5.6))
# serie ridge propia
vals = [delta_ci(o, "A", "A+D2") for o in OBJETIVOS]
b1 = ax.bar(x - ancho / 2, [v[0] for v in vals], width=ancho * 0.92, color=C_BLUE, zorder=3,
            label='Δ danza propia (ridge)', edgecolor='white', linewidth=0.4,
            yerr=[[v[0] - v[1] for v in vals], [v[2] - v[0] for v in vals]],
            error_kw=dict(ecolor=G500, lw=1.2, capsize=3, zorder=4))
# serie ridge ajena
vals_aj = [delta_ci(o, "A", "A+D2ajena") for o in OBJETIVOS]
b2 = ax.bar(x + ancho / 2, [v[0] for v in vals_aj], width=ancho * 0.92, color=G300, zorder=3,
            label='Δ danza ajena (control)', edgecolor='white', linewidth=0.4,
            yerr=[[v[0] - v[1] for v in vals_aj], [v[2] - v[0] for v in vals_aj]],
            error_kw=dict(ecolor=G500, lw=1.2, capsize=3, zorder=4))
ax.axhline(0, color=G700, lw=1.2, zorder=2)
ax.set_xticks(x)
ax.set_xticklabels([NOMBRES_OBJ[o] for o in OBJETIVOS], fontsize=10)
ax.set_ylabel('Δρ por canción (media, IC 95 % bootstrap)')
ax.set_title('Incremento de ρ al añadir la danza al modelo de audio: propio vs. ajeno', loc='left')
ax.legend(loc='upper left', bbox_to_anchor=(0.0, 1.0))
lim = max(abs(np.array([v[0] for v in vals + vals_aj]).max()),
          abs(np.array([v[2] for v in vals + vals_aj]).max()))
ax.set_ylim(-lim * 1.35, lim * 1.35)
clean_axis(ax)
save(fig, FIGS / "fig2_delta_propia_vs_ajena.png")

# ─── Figura 3: predicho vs real (densidad), audio vs audio+danza ───
sub = pred[pred["objetivo"] == "dens_z"]
fig = plt.figure(figsize=(12.5, 5.8), constrained_layout=True)
gs = fig.add_gridspec(1, 2, wspace=0.18)
for k, cond in enumerate(["A", "A+D2"]):
    ax = fig.add_subplot(gs[0, k])
    d = sub[sub["condicion"] == cond]
    ax.scatter(d["real"], d["pred"], s=14, alpha=0.25, color=C_BLUE, edgecolors='none', zorder=3)
    lims = [min(d["real"].min(), d["pred"].min()) - 0.2, max(d["real"].max(), d["pred"].max()) + 0.2]
    ax.plot(lims, lims, color=G400, lw=1.2, ls='--', zorder=2)
    rho = res["objetivos"]["dens_z"][cond]["rho_pooled"]
    ax.set_title(f"{NOMBRES_COND[cond]}: ρ = {rho:.3f}", loc='left', fontsize=12)
    ax.set_xlabel('Densidad real del compás (z del chart)')
    if k == 0:
        ax.set_ylabel('Densidad predicha (fuera de muestra)')
    ax.set_xlim(lims); ax.set_ylim(lims)
    clean_axis(ax)
save(fig, FIGS / "fig3_densidad_predicho_real.png")

# ─── Figura 4: distribución por canción del Δ propio (densidad y repetición) ───
fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2), constrained_layout=True)
for ax, obj in zip(axes, ["dens_z", "rep_score"]):
    base = res["objetivos"][obj]["A"]["rho_por_cancion"]
    alt = res["objetivos"][obj]["A+D2"]["rho_por_cancion"]
    d = np.array([alt.get(s, np.nan) - base.get(s, np.nan) for s in base])
    d = d[~np.isnan(d)]
    ax.hist(d, bins=14, color=C_BLUE, alpha=0.85, edgecolor='white', zorder=3)
    ax.axvline(0, color=G700, lw=1.4, zorder=4)
    ax.axvline(np.median(d), color=NARANJA, lw=2.0, ls='--', zorder=5,
               label=f'mediana = {np.median(d):+.3f}')
    ax.set_title(NOMBRES_OBJ[obj], loc='left', fontsize=12)
    ax.set_xlabel('Δρ por canción (A+D2 − A)')
    ax.legend(loc='upper left')
    clean_axis(ax)
axes[0].set_ylabel('Canciones')
save(fig, FIGS / "fig4_distribucion_delta.png")

print("Figuras generadas en", FIGS)
