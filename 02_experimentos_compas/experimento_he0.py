#!/usr/bin/env python3 -I
"""Experimento HE0 / diagnóstico PE1 a escala de compás.

Pregunta (HE0 del plan): ¿la danza propia mejora la predicción de la
estructura de los charts más allá del audio y de la danza ajena?
Indicador: mejora LOO (leave-one-song-out). Criterio: Δ > 0 y Δ > control negativo.

Diseño:
  - Filas: compases de charts pump-single con nivel 9-20 (banda del plan), sin NaN.
  - Objetivos (estructura del chart): dens_z, rep_score, espejo_score,
    balance_izq_der, entropia_carriles.
  - Condiciones: A (audio), D2, D3, A+D2, A+D3, A+D2+D3, A+D2ajena (control).
  - Modelo: Ridge estandarizado, alpha por RidgeCV interno de cada fold.
  - Métrica: Spearman rho fuera de muestra (pooled y por canción).
  - Pruebas: pareadas por canción (permutación de signos + Wilcoxon), Holm por familia.
"""
import json
import sys
import warnings
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler

RAIZ = Path(__file__).resolve().parents[1]  # raíz del repositorio
warnings.filterwarnings("ignore")
BASE = Path(str(RAIZ / "work/dataset2_2026-12-03"))
# variante: "banda" (niveles 9-20, primario) o "todos" (todos los pump-single, robustez)
VARIANTE = sys.argv[1] if len(sys.argv) > 1 else "banda"
SALIDA_RES = BASE / ("resultados_he0.json" if VARIANTE == "banda" else "resultados_he0_todos.json")
SALIDA_PRED = BASE / ("predicciones_oof.parquet" if VARIANTE == "banda" else "predicciones_oof_todos.parquet")

OBJETIVOS = ["dens_z", "rep_score", "espejo_score", "balance_izq_der", "entropia_carriles"]
COVARIATAS = ["pos_relativa"]

def spearman_por_cancion(pred, real, songs):
    out = {}
    for s in np.unique(songs):
        mask = songs == s
        if mask.sum() >= 5 and np.std(real[mask]) > 0 and np.std(pred[mask]) > 0:
            out[s] = float(stats.spearmanr(pred[mask], real[mask])[0])
    return out

def perm_pareada(d, n=20000, semilla=7):
    """p unilateral para H0: mediana(d) <= 0 vs H1: mediana(d) > 0 (permutación de signos)."""
    d = np.asarray(d, dtype=float)
    d = d[~np.isnan(d)]
    if len(d) == 0:
        return float("nan")
    obs = np.median(d)
    rng = np.random.default_rng(semilla)
    signs = rng.choice([-1.0, 1.0], size=(n, len(d)))
    null = np.median(signs * d, axis=1)
    return float(np.mean(null >= obs))

def wilcoxon_unilateral(d):
    d = np.asarray(d, dtype=float)
    d = d[~np.isnan(d)]
    if len(d) < 5:
        return float("nan")
    try:
        return float(stats.wilcoxon(d, alternative="greater")[1])
    except ValueError:
        return float("nan")

def main():
    df = pd.read_parquet(BASE / "dataset_compas.parquet")
    if VARIANTE == "banda":
        banda = df[(df["nivel"] >= 9) & (df["nivel"] <= 20)].copy()
    else:
        banda = df.copy()

    cols_a = COVARIATAS + [c for c in banda.columns if c.startswith("a_")]
    cols_d2 = COVARIATAS + [c for c in banda.columns if c.startswith("d2_")]
    cols_d3 = COVARIATAS + [c for c in banda.columns if c.startswith("d3_")]
    usadas = sorted(set(cols_a) | set(cols_d2) | set(cols_d3))
    banda = banda.dropna(subset=[c for c in usadas if c not in COVARIATAS] + OBJETIVOS).reset_index(drop=True)
    print(f"Filas usables (banda 9-20, sin NaN): {len(banda)}; canciones: {banda['song_id'].nunique()}; "
          f"charts: {banda['chart_id'].nunique()}")

    # --- control negativo: danza ajena por posición relativa dentro de la canción ---
    rangos = banda.groupby("song_id")["medida"].agg(["min", "max"])
    banda["pos_song"] = banda.apply(
        lambda r: (r["medida"] - rangos.loc[r["song_id"], "min"])
        / max(1, rangos.loc[r["song_id"], "max"] - rangos.loc[r["song_id"], "min"]), axis=1)

    # tabla donante: pos_song -> rasgos d2 medios de cada canción
    donantes = {}
    for sid, g in banda.groupby("song_id"):
        donantes[sid] = g.groupby("pos_song")[[c for c in cols_d2 if c not in COVARIATAS]].mean()

    canciones = sorted(banda["song_id"].unique())
    mapa_donante = {s: canciones[(i + 1) % len(canciones)] for i, s in enumerate(canciones)}

    def d2_ajena(fila):
        don = donantes[mapa_donante[fila["song_id"]]]
        idx = don.index.get_indexer([fila["pos_song"]], method="nearest")
        return don.iloc[idx[0]].values

    ajena = np.vstack([d2_ajena(r) for _, r in banda.iterrows()])
    cols_ajena = [f"aj_{c}" for c in cols_d2 if c not in COVARIATAS]
    for j, c in enumerate(cols_ajena):
        banda[c] = ajena[:, j]

    # --- condiciones ---
    CA = [c for c in cols_a if c not in COVARIATAS]
    CD2 = [c for c in cols_d2 if c not in COVARIATAS]
    CD3 = [c for c in cols_d3 if c not in COVARIATAS]
    CONDICIONES = {
        "A": COVARIATAS + CA,
        "D2": COVARIATAS + CD2,
        "D3": COVARIATAS + CD3,
        "A+D2": COVARIATAS + CA + CD2,
        "A+D3": COVARIATAS + CA + CD3,
        "A+D2+D3": COVARIATAS + CA + CD2 + CD3,
        "A+D2ajena": COVARIATAS + CA + cols_ajena,
    }
    Xs = {k: banda[v].to_numpy(dtype=float) for k, v in CONDICIONES.items()}
    canciones_arr = banda["song_id"].to_numpy()

    alphas = [0.1, 1.0, 10.0, 100.0, 1000.0]
    resultados = {"variante": VARIANTE,
                  "filtro": "pump-single, niveles 9-20" if VARIANTE == "banda" else "todos los pump-single",
                  "n_filas": int(len(banda)), "n_canciones": int(banda["song_id"].nunique()),
                  "n_charts": int(banda["chart_id"].nunique()),
                  "objetivos": {}, "condiciones": {k: len(v) for k, v in CONDICIONES.items()},
                  "donantes": mapa_donante}

    pred_frames = []
    for obj in OBJETIVOS:
        y = banda[obj].to_numpy(dtype=float)
        resultados["objetivos"][obj] = {}
        for cond, X in Xs.items():
            oof = np.full(len(banda), np.nan)
            for s in np.unique(canciones_arr):
                tr, te = canciones_arr != s, canciones_arr == s
                sc = StandardScaler().fit(X[tr])
                modelo = RidgeCV(alphas=alphas).fit(sc.transform(X[tr]), y[tr])
                oof[te] = modelo.predict(sc.transform(X[te]))
            rho_pool = float(stats.spearmanr(oof, y)[0])
            r2_pool = float(1 - np.sum((y - oof) ** 2) / np.sum((y - y.mean()) ** 2))
            rho_s = spearman_por_cancion(oof, y, canciones_arr)
            resultados["objetivos"][obj][cond] = {
                "rho_pooled": rho_pool, "r2_pooled": r2_pool,
                "rho_por_cancion_media": float(np.nanmean(list(rho_s.values()))),
                "rho_por_cancion": rho_s,
                "n_canciones_metrica": len(rho_s),
            }
            pred_frames.append(pd.DataFrame({"song_id": canciones_arr, "objetivo": obj,
                                            "condicion": cond, "real": y, "pred": oof}))
            print(f"  {obj:18s} {cond:10s} rho={rho_pool:+.3f}  rho_cancion={np.nanmean(list(rho_s.values())):+.3f}")

        # pruebas pareadas HE0 (por canción)
        base = resultados["objetivos"][obj]["A"]["rho_por_cancion"]
        pruebas = {}
        for cond, nombre in (("A+D2", "propia_2d"), ("A+D3", "propia_3d"),
                              ("A+D2+D3", "propia_2d3d"), ("A+D2ajena", "ajena_2d")):
            alt = resultados["objetivos"][obj][cond]["rho_por_cancion"]
            delta = {s: alt.get(s, np.nan) - base.get(s, np.nan) for s in base}
            d = np.array(list(delta.values()))
            pruebas[nombre] = {
                "delta_mediana": float(np.nanmedian(d)),
                "delta_media": float(np.nanmean(d)),
                "n": int(np.sum(~np.isnan(d))),
                "p_perm": perm_pareada(d),
                "p_wilcoxon": wilcoxon_unilateral(d),
            }
        # propia > ajena (pareada directa)
        prop = np.array([resultados["objetivos"][obj]["A+D2"]["rho_por_cancion"].get(s, np.nan) for s in base])
        ajen = np.array([resultados["objetivos"][obj]["A+D2ajena"]["rho_por_cancion"].get(s, np.nan) for s in base])
        dif = prop - ajen
        pruebas["propia_mayor_que_ajena"] = {
            "delta_mediana": float(np.nanmedian(dif)), "delta_media": float(np.nanmean(dif)),
            "n": int(np.sum(~np.isnan(dif))),
            "p_perm": perm_pareada(dif), "p_wilcoxon": wilcoxon_unilateral(dif),
        }
        resultados["objetivos"][obj]["pruebas"] = pruebas

    # Holm por familia: 5 objetivos por prueba
    for prueba in ["propia_2d", "propia_3d", "propia_2d3d", "ajena_2d", "propia_mayor_que_ajena"]:
        ps = [(o, resultados["objetivos"][o]["pruebas"][prueba]["p_perm"]) for o in OBJETIVOS]
        ps = [(o, p) for o, p in ps if not np.isnan(p)]
        ps.sort(key=lambda t: t[1])
        m = len(ps)
        for i, (o, p) in enumerate(ps):
            resultados["objetivos"][o]["pruebas"][prueba]["p_holm"] = min(1.0, (m - i) * p)

    SALIDA_RES.write_text(json.dumps(resultados, ensure_ascii=False, indent=1), encoding="utf-8")
    pd.concat(pred_frames).to_parquet(SALIDA_PRED, index=False)
    print(f"\nGuardado: {SALIDA_RES}")
    print(f"Guardado: {SALIDA_PRED}")

    # resumen legible
    print("\n=== HE0: Δrho por canción (A+D2 − A) ===")
    for o in OBJETIVOS:
        pr = resultados["objetivos"][o]["pruebas"]["propia_2d"]
        print(f"  {o:18s} Δmed={pr['delta_mediana']:+.4f}  p_perm={pr['p_perm']:.4f}  p_holm={pr.get('p_holm', float('nan')):.4f}")

if __name__ == "__main__":
    main()
