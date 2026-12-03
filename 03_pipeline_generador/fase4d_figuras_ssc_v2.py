#!/usr/bin/env python3 -I
"""Fase 4d: figuras v2 (F1 por condición con referencia v1, pareadas) y .ssc con el mejor modelo v2."""
import importlib.util
import json
import sys
from pathlib import Path

import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

RAIZ = Path(__file__).resolve().parents[1]  # raíz del repositorio
fm.fontManager.addfont('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf')
plt.rcParams.update({'font.sans-serif': ['DejaVu Sans'], 'axes.unicode_minus': False,
                     'figure.dpi': 200, 'savefig.dpi': 200, 'savefig.bbox': 'tight',
                     'axes.spines.top': False, 'axes.spines.right': False})

BASE = Path(str(RAIZ / "work/piu_2026_12_03"))
SAL = BASE / "eval_v2"
FIGS = BASE / "figuras"
FIGS.mkdir(exist_ok=True)
SSC_OUT = BASE / "ssc_generados"

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fase3b_train import cargar_canciones, WIN  # noqa: E402
from fase4c_infer_eval_v2 import cargar_ckpt_v2, inferir_v2  # noqa: E402
from fase3c_infer_eval import decodificar  # noqa: E402
from fase3d_gen_ssc import generar_ssc  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "ssc_parser", str(Path(__file__).resolve().parent / "ssc_parser.py"))
ssc_parser = importlib.util.module_from_spec(_spec)
sys.modules["ssc_parser"] = ssc_parser
_spec.loader.exec_module(ssc_parser)
parse_ssc = ssc_parser.parse_ssc

RAW = Path(str(RAIZ / "work/piu_2026_12_03/raw"))
COL = {"A": "#3B82F6", "B": "#009988", "C": "#EE7733", "D": "#AA3377", "E": "#66CCEE"}
NOMB = {"A": "A\nsolo audio", "B": "B\naudio+pose", "C": "C\npose ajena",
        "D": "D\nsolo pose", "E": "E\npose-dropout\n(genera sin pose)"}

df = pd.read_csv(SAL / "resultados_por_chart.csv")
d25 = df[(df.tol_ms == 25) & (df.timing == "original")]
v1 = pd.read_csv(BASE / "eval/resultados_por_chart.csv")
v1 = v1[(v1.tol_ms == 25) & (v1.timing == "original") & (v1.dec == "presupuesto")]

fig, ax = plt.subplots(figsize=(10.5, 5.2), constrained_layout=True)
xs = np.arange(5)
for i, c in enumerate(["A", "B", "C", "D", "E"]):
    v = d25[d25.cond == c]
    medias = v.groupby("song")["f1"].mean()
    ax.bar(i - 0.19, v["f1"].mean(), width=0.34, color=COL[c], edgecolor="white", zorder=3,
           yerr=v["f1"].std(), error_kw=dict(ecolor="#374151", capsize=3))
    ax.scatter(np.full(len(medias), i - 0.19) + np.linspace(-0.12, 0.12, len(medias)),
               medias, s=20, color="white", edgecolor="#374151", lw=0.8, zorder=5)
    if (v1.cond == c).any():
        ax.bar(i + 0.19, v1[v1.cond == c]["f1"].mean(), width=0.34,
               color=COL[c], alpha=0.35, edgecolor="#374151", hatch="//", zorder=3)
ax.set_xticks(xs); ax.set_xticklabels([NOMB[c] for c in ["A", "B", "C", "D", "E"]], fontsize=9)
ax.set_ylabel("F1 de onsets ±25 ms (test)")
ax.set_title("v2 (sólido, presupuesto fijo 10 épocas + correcciones) vs v1 (rayado)", loc="left")
ax.yaxis.grid(True, alpha=0.1); ax.set_axisbelow(True)
fig.savefig(FIGS / "fig_f1_v2.png", facecolor="white")
plt.close(fig)

res = json.loads((SAL / "resumen_v2.json").read_text(encoding="utf-8"))
fig, ax = plt.subplots(figsize=(10.5, 4.6), constrained_layout=True)
et = ["B − A", "B − C", "E − A", "B − D"]
vals = [res["pareadas_25"][k]["delta_media"] for k in ["B-A", "B-C", "E-A", "B-D"]]
ics = [res["pareadas_25"][k]["ic95"] for k in ["B-A", "B-C", "E-A", "B-D"]]
cols = [COL["B"], COL["C"], COL["E"], COL["D"]]
ax.bar(np.arange(4), vals, width=0.56, color=cols, edgecolor="white", zorder=3,
       yerr=[[v - lo for v, (lo, hi) in zip(vals, ics)], [hi - v for v, (lo, hi) in zip(vals, ics)]],
       error_kw=dict(ecolor="#374151", capsize=3))
ax.axhline(0, color="#374151", lw=1.2)
ax.set_xticks(np.arange(4)); ax.set_xticklabels(et, fontsize=10)
ax.set_ylabel("ΔF1 ±25 ms (pareada por canción×semilla)")
ax.set_title("Diferencias pareadas v2 con IC 95 % (bootstrap)", loc="left")
ax.yaxis.grid(True, alpha=0.1); ax.set_axisbelow(True)
fig.savefig(FIGS / "fig_pareadas_v2.png", facecolor="white")
plt.close(fig)
print("figuras v2 listas")

# ── .ssc con el mejor modelo v2 (por F1 medio en test) ──
mejores = d25.groupby(["cond", "seed"])["f1"].mean().sort_values(ascending=False)
cond, seed = mejores.index[0]
print("mejor modelo v2:", cond, seed, round(float(mejores.iloc[0]), 3))
red, ck = cargar_ckpt_v2(f"final_{cond}_{seed}_v2.pt")
canciones = cargar_canciones()
test = [(s, chs) for s, sp, chs in canciones if sp == "test"]
hechos = []
for song, chs in test[:2]:
    for cid, c in list(chs.items())[:2]:
        xp = c["f_pose"] if cond in ("B", "C", "D") else np.zeros_like(c["f_pose"])
        P = inferir_v2(red, ck, c, xp)
        # presupuesto N* del nivel (mediana de train, igual que la evaluación)
        bucket = int(min(4, c["nivel"] // 5))
        train = [(s2, chs2) for s2, sp2, chs2 in canciones if sp2 == "train"]
        dn = {}
        for s2, chs2 in train:
            for c2 in chs2.values():
                dn.setdefault(int(min(4, c2["nivel"] // 5)), []).append(c2["tap"].sum() + c2["hold"].sum())
        presup = {k: int(round(float(np.median(v)))) for k, v in dn.items()}
        pred = decodificar(P, c, ck["med_hold"], presupuesto=presup[bucket])
        if not pred:
            continue
        gb, gt_ = c["grid_beats"], c["grid_t"]
        ev_beats = [(float(np.interp(t, gt_, gb)), p, h, l) for t, p, h, l in pred]
        sp_fuente = sorted((RAW / song / "ssc/fuente").glob("*.ssc"))[0]
        ssc_f = parse_ssc(sp_fuente)
        ch_f = next((c3 for c3 in ssc_f.charts if c3.stepstype == "pump-single"
                     and c3.difficulty == c["dif"] and (c3.meter or -1) == c["nivel"]), None)
        destino = SSC_OUT / f"{song}__{cid.split('_')[-1]}__IA_v2.ssc"
        generar_ssc(song, cid, c["nivel"], ev_beats, sp_fuente, destino,
                    dificultad=f"IAv2-{cond}{seed}-{c['dif']}", b_min=float(gb[0]),
                    timing=ch_f.timing if ch_f else None)
        ssc_v = parse_ssc(destino)
        notas = [n for n in ssc_v.charts[0].notes() if n["type"] in ("tap", "hold", "roll")]
        v = {"archivo": destino.name, "notas_reparseadas": len(notas), "predichas": len(pred)}
        hechos.append(v)
        print(v)
(SSC_OUT / "verificacion_v2.json").write_text(json.dumps(hechos, indent=1), encoding="utf-8")
