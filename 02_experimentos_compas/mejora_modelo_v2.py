#!/usr/bin/env python3 -I
"""Mejora del modelo con el arsenal técnico (features v2) sobre la base existente.

Comparación (LOO por canción, banda 9-20):
  - Base_A:  rasgos de audio v1 (17)          [rho conocido: 0.420 ridge / 0.427 HGB]
  - V2_A:    rasgos v2 (39: bandas, onsets, beats, SSM, secciones, contexto)
  - BaseV2:  v1 + v2 (56)
Modelos: ridge (RidgeCV interno) y gradient boosting. Pruebas pareadas por canción.
Además: presupuesto global por chart (notas por segundo) desde rasgos de canción
(estrategia smlab/Franks: estimar la dificultad objetivo desde el audio).
"""
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler

RAIZ = Path(__file__).resolve().parents[1]  # raíz del repositorio
warnings.filterwarnings("ignore")
BASE = Path(str(RAIZ / "work/dataset2_2026-12-03"))
SALIDA = BASE / "resultados_mejora_v2.json"

OBJETIVOS = ["dens_z", "rep_score", "espejo_score"]

def spearman_por_cancion(pred, real, songs):
    out = {}
    for s in np.unique(songs):
        m = songs == s
        if m.sum() >= 5 and np.std(real[m]) > 0 and np.std(pred[m]) > 0:
            out[s] = float(stats.spearmanr(pred[m], real[m])[0])
    return out

def perm_pareada(d, n=20000, semilla=7):
    d = np.asarray(d, float)
    d = d[~np.isnan(d)]
    if len(d) == 0:
        return float("nan")
    obs = np.median(d)
    rng = np.random.default_rng(semilla)
    null = np.median(rng.choice([-1.0, 1.0], size=(n, len(d))) * d, axis=1)
    return float(np.mean(null >= obs))

def loo_metricas(X, y, songs, modelo="ridge"):
    oof = np.full(len(y), np.nan)
    for s in np.unique(songs):
        tr, te = songs != s, songs == s
        sc = StandardScaler().fit(X[tr])
        Xt = sc.transform(X[tr])
        if modelo == "ridge":
            m = RidgeCV(alphas=[0.1, 1.0, 10.0, 100.0, 1000.0]).fit(Xt, y[tr])
        else:
            m = HistGradientBoostingRegressor(max_iter=250, learning_rate=0.08,
                                               min_samples_leaf=25, l2_regularization=1.0,
                                               random_state=7).fit(X[tr], y[tr])
        oof[te] = m.predict(sc.transform(X[te]) if modelo == "ridge" else X[te])
    return {
        "rho_pooled": float(stats.spearmanr(oof, y)[0]),
        "r2_pooled": float(1 - np.sum((y - oof) ** 2) / np.sum((y - y.mean()) ** 2)),
        "rho_por_cancion": spearman_por_cancion(oof, y, songs),
        "oof": oof,
    }

def main():
    df = pd.read_parquet(BASE / "dataset_compas_v2.parquet")
    banda = df[(df["nivel"] >= 9) & (df["nivel"] <= 20)].copy()

    cols_v1 = [c for c in banda.columns if c.startswith("a_")] + ["pos_relativa"]
    cols_v2 = [c for c in banda.columns if c.startswith("v2_")]
    cols_todos = cols_v1 + cols_v2
    banda = banda.dropna(subset=cols_v1 + cols_v2 + OBJETIVOS).reset_index(drop=True)
    songs = banda["song_id"].to_numpy()
    print(f"Filas banda 9-20: {len(banda)}; canciones: {banda['song_id'].nunique()}; charts: {banda['chart_id'].nunique()}")

    Xs = {
        "Base_A": banda[cols_v1].to_numpy(float),
        "V2_A": banda[cols_v2].to_numpy(float),
        "BaseV2": banda[cols_todos].to_numpy(float),
    }

    resultados = {"n_filas": int(len(banda)),
                  "n_canciones": int(banda["song_id"].nunique()),
                  "n_charts": int(banda["chart_id"].nunique()),
                  "objetivos": {}}
    pred_filas = []
    for obj in OBJETIVOS:
        y = banda[obj].to_numpy(float)
        resultados["objetivos"][obj] = {}
        for modelo in ["ridge", "hgb"]:
            for cond, X in Xs.items():
                r = loo_metricas(X, y, songs, modelo)
                resultados["objetivos"][obj].setdefault(modelo, {})[cond] = {
                    "rho_pooled": r["rho_pooled"], "r2_pooled": r["r2_pooled"],
                    "rho_por_cancion_media": float(np.nanmean(list(r["rho_por_cancion"].values()))),
                    "rho_por_cancion": r["rho_por_cancion"]}
                pred_filas.append(pd.DataFrame({"objetivo": obj, "modelo": modelo, "condicion": cond,
                                                "song_id": songs, "real": y, "pred": r["oof"]}))
                print(f"  {obj:14s} {modelo:5s} {cond:7s} rho={r['rho_pooled']:+.3f} "
                      f"r2={r['r2_pooled']:+.3f} rho_canc={np.nanmean(list(r['rho_por_cancion'].values())):+.3f}",
                      flush=True)
        # prueba pareada: BaseV2 vs Base_A (por canción, ridge)
        for modelo in ["ridge", "hgb"]:
            base = resultados["objetivos"][obj][modelo]["Base_A"]["rho_por_cancion"]
            nuevo = resultados["objetivos"][obj][modelo]["BaseV2"]["rho_por_cancion"]
            d = np.array([nuevo.get(s, np.nan) - base.get(s, np.nan) for s in base])
            rng = np.random.default_rng(7)
            medias = [np.mean(rng.choice(d[~np.isnan(d)], len(d), True)) for _ in range(5000)]
            resultados["objetivos"][obj][modelo]["prueba_mejora"] = {
                "delta_media": float(np.nanmean(d)), "delta_mediana": float(np.nanmedian(d)),
                "ic95": [float(np.percentile(medias, 2.5)), float(np.percentile(medias, 97.5))],
                "p_perm": perm_pareada(d), "n": int(np.sum(~np.isnan(d)))}

    # ── presupuesto global por chart: notas por segundo desde rasgos de canción ──
    # (estrategia smlab/Franks: la dificultad objetivo se estima desde el audio)
    charts = []
    for (sid, cid), g in banda.groupby(["song_id", "chart_id"]):
        charts.append({
            "song_id": sid, "chart_id": cid, "nivel": g["nivel"].iloc[0],
            "nps": g["dens_raw"].sum() / max(1e-9, g["v2_dur_compas_s"].sum()),
            **{f"m_{c}": g[c].mean() for c in cols_v2},
            "sd_onset": g["v2_onset_media"].std(),
        })
    ch = pd.DataFrame(charts).dropna()
    feat_cols = [c for c in ch.columns if c.startswith(("m_v2_", "sd_onset"))]
    Xn = ch[feat_cols].to_numpy(float)
    yn = ch["nps"].to_numpy(float)
    sn = ch["song_id"].to_numpy()
    print(f"\nPresupuesto global: {len(ch)} charts de {ch['song_id'].nunique()} canciones; rasgos de canción: {len(feat_cols)}")
    r_nps = loo_metricas(Xn, yn, sn, "ridge")
    resultados["presupuesto_global"] = {
        "n_charts": int(len(ch)), "n_canciones": int(ch['song_id'].nunique()),
        "rho_pooled": r_nps["rho_pooled"], "r2_pooled": r_nps["r2_pooled"],
        "mae_nps": float(np.mean(np.abs(r_nps["oof"] - yn))),
        "rho_con_nivel": float(stats.spearmanr(ch["nivel"], ch["nps"])[0]),
    }
    print(f"  NPS desde audio: rho={r_nps['rho_pooled']:+.3f} r2={r_nps['r2_pooled']:+.3f} "
          f"MAE={resultados['presupuesto_global']['mae_nps']:.3f} notas/s "
          f"(rho nivel vs NPS real: {resultados['presupuesto_global']['rho_con_nivel']:+.3f})")

    SALIDA.write_text(json.dumps(resultados, ensure_ascii=False, indent=1), encoding="utf-8")
    pd.concat(pred_filas).to_parquet(BASE / "predicciones_mejora_v2.parquet", index=False)
    print(f"\nGuardado: {SALIDA}")

    # resumen de mejora
    print("\n=== MEJORA (BaseV2 - Base_A) ===")
    for obj in OBJETIVOS:
        for modelo in ["ridge", "hgb"]:
            pr = resultados["objetivos"][obj][modelo]["prueba_mejora"]
            print(f"  {obj:14s} {modelo:5s} Δmedia={pr['delta_media']:+.4f} "
                  f"IC95=[{pr['ic95'][0]:+.4f},{pr['ic95'][1]:+.4f}] p={pr['p_perm']:.4f}")

if __name__ == "__main__":
    main()
