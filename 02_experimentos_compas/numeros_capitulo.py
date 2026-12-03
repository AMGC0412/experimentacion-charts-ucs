#!/usr/bin/env python3 -I
"""Números exactos para el capítulo de experimentación (HE0 compás) + análisis de potencia."""
import json
import numpy as np
from scipy import stats

RAIZ = Path(__file__).resolve().parents[1]  # raíz del repositorio
BASE = str(RAIZ / "work/dataset2_2026-12-03/")
res = json.loads(open(BASE + "resultados_he0.json", encoding="utf-8").read())
todos = json.loads(open(BASE + "resultados_he0_todos.json", encoding="utf-8").read())
hgb = json.loads(open(BASE + "resultados_he0_hgb.json", encoding="utf-8").read())

OBJ = ["dens_z", "rep_score", "espejo_score", "balance_izq_der", "entropia_carriles"]

print("=== BANDA 9-20 (ridge) ===")
print(f"n_filas={res['n_filas']} n_charts={res['n_charts']} n_canciones={res['n_canciones']}")
for o in OBJ:
    d = res["objetivos"][o]
    print(f"{o:18s} A={d['A']['rho_pooled']:+.3f} D2={d['D2']['rho_pooled']:+.3f} D3={d['D3']['rho_pooled']:+.3f} "
          f"A+D2={d['A+D2']['rho_pooled']:+.3f} A+D3={d['A+D3']['rho_pooled']:+.3f} "
          f"A+D2+D3={d['A+D2+D3']['rho_pooled']:+.3f} A+D2aj={d['A+D2ajena']['rho_pooled']:+.3f}")
    pr = d["pruebas"]
    print(f"  propia2D: Δmed={pr['propia_2d']['delta_mediana']:+.4f} p={pr['propia_2d']['p_perm']:.4f} holm={pr['propia_2d']['p_holm']:.4f} | "
          f"propia3D: Δmed={pr['propia_3d']['delta_mediana']:+.4f} p={pr['propia_3d']['p_perm']:.4f} | "
          f"ajena: Δmed={pr['ajena_2d']['delta_mediana']:+.4f} p={pr['ajena_2d']['p_perm']:.4f} | "
          f"propia>ajena: Δmed={pr['propia_mayor_que_ajena']['delta_mediana']:+.4f} p={pr['propia_mayor_que_ajena']['p_perm']:.4f}")

print("\n=== HGB (banda) ===")
for o in OBJ:
    d = hgb[o]
    pr = d["prueba_A_mas_D2"]
    print(f"{o:18s} A={d['A']['rho_pooled']:+.3f} A+D2={d['A+D2']['rho_pooled']:+.3f} A+D3={d['A+D3']['rho_pooled']:+.3f} "
          f"A+D2aj={d['A+D2ajena']['rho_pooled']:+.3f} Δ={pr['delta_mediana']:+.4f} p={pr['p_perm']:.4f}")

print("\n=== TODOS pump-single (ridge) ===")
print(f"n_filas={todos['n_filas']} n_charts={todos['n_charts']}")
for o in OBJ:
    d = todos["objetivos"][o]
    pr = d["pruebas"]
    print(f"{o:18s} A={d['A']['rho_pooled']:+.3f} A+D2={d['A+D2']['rho_pooled']:+.3f} A+D2aj={d['A+D2ajena']['rho_pooled']:+.3f} "
          f"Δmed={pr['propia_2d']['delta_mediana']:+.4f} p={pr['propia_2d']['p_perm']:.4f}")

print("\n=== ANÁLISIS DE POTENCIA (contraste pareado por canción, α=0.05 unilateral, potencia 0.80) ===")
for o in OBJ:
    base = res["objetivos"][o]["A"]["rho_por_cancion"]
    alt = res["objetivos"][o]["A+D2"]["rho_por_cancion"]
    d = np.array([alt.get(s, np.nan) - base.get(s, np.nan) for s in base])
    d = d[~np.isnan(d)]
    sd = np.std(d, ddof=1)
    n = len(d)
    # MDE unilateral: (z_{1-alpha} + z_{1-beta}) * sd / sqrt(n)  (t aproximado)
    from scipy.stats import norm, t as tdist
    tcrit = tdist.ppf(0.95, n - 1)
    mde35 = (tcrit + tdist.ppf(0.80, n - 1)) * sd / np.sqrt(n)
    mde75 = (tcrit + tdist.ppf(0.80, n - 1)) * sd / np.sqrt(75)
    print(f"{o:18s} n={n} DE(Δ)={sd:.4f} media(Δ)={np.mean(d):+.4f} MDE(n=35)={mde35:.4f} MDE(n=75)={mde75:.4f}")

print("\n=== corpus DATASET2 (para tabla) ===")
ctrl = json.loads(open(BASE + "control/ucs_training_state.json", encoding="utf-8").read())
from collections import Counter
print("estados:", dict(Counter(s.get("status") for s in ctrl["songs"].values())))
print("canciones inventario:", len(ctrl["songs"]), "| charts en estado:", len(ctrl["charts"]))
