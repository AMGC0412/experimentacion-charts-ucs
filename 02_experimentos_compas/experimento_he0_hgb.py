#!/usr/bin/env python3 -I
"""Verificación no lineal de HE0: gradient boosting (HistGradientBoosting) con LOO por canción.

Condiciones clave: A, A+D2, A+D3, A+D2ajena. Si el aporte de la danza fuese no lineal
y el ridge no lo captase, aquí debería aparecer un Δ > 0.
"""
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import HistGradientBoostingRegressor

RAIZ = Path(__file__).resolve().parents[1]  # raíz del repositorio
warnings.filterwarnings("ignore")
BASE = Path(str(RAIZ / "work/dataset2_2026-12-03"))
SALIDA_RES = BASE / "resultados_he0_hgb.json"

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
    d = np.asarray(d, float)
    d = d[~np.isnan(d)]
    if len(d) == 0:
        return float("nan")
    obs = np.median(d)
    rng = np.random.default_rng(semilla)
    null = np.median(rng.choice([-1.0, 1.0], size=(n, len(d))) * d, axis=1)
    return float(np.mean(null >= obs))

def main():
    df = pd.read_parquet(BASE / "dataset_compas.parquet")
    banda = df[(df["nivel"] >= 9) & (df["nivel"] <= 20)].copy()

    CA = [c for c in banda.columns if c.startswith("a_")]
    CD2 = [c for c in banda.columns if c.startswith("d2_")]
    CD3 = [c for c in banda.columns if c.startswith("d3_")]
    CJA = [c for c in banda.columns if c.startswith("aj_")]
    usadas = sorted(set(CA) | set(CD2) | set(CD3) | set(CJA))
    banda = banda.dropna(subset=usadas + OBJETIVOS).reset_index(drop=True)
    print(f"Filas: {len(banda)}; canciones: {banda['song_id'].nunique()}")

    # reconstruir rasgos de danza ajena si no existen aún en la tabla (se regeneran igual que en HE0)
    if not CJA:
        rangos = banda.groupby("song_id")["medida"].agg(["min", "max"])
        banda["pos_song"] = banda.apply(
            lambda r: (r["medida"] - rangos.loc[r["song_id"], "min"])
            / max(1, rangos.loc[r["song_id"], "max"] - rangos.loc[r["song_id"], "min"]), axis=1)
        donantes = {sid: g.groupby("pos_song")[CD2].mean() for sid, g in banda.groupby("song_id")}
        canciones = sorted(banda["song_id"].unique())
        mapa = {s: canciones[(i + 1) % len(canciones)] for i, s in enumerate(canciones)}
        def d2a(r):
            don = donantes[mapa[r["song_id"]]]
            return don.iloc[don.index.get_indexer([r["pos_song"]], method="nearest")[0]].values
        ajena = np.vstack([d2a(r) for _, r in banda.iterrows()])
        for j, c in enumerate(CD2):
            banda["aj_" + c] = ajena[:, j]
        CJA = ["aj_" + c for c in CD2]

    CONDICIONES = {
        "A": COVARIATAS + CA,
        "A+D2": COVARIATAS + CA + CD2,
        "A+D3": COVARIATAS + CA + CD3,
        "A+D2ajena": COVARIATAS + CA + CJA,
    }
    Xs = {k: banda[v].to_numpy(dtype=float) for k, v in CONDICIONES.items()}
    canciones_arr = banda["song_id"].to_numpy()

    resultados = {"modelo": "hist_gradient_boosting", "n_filas": int(len(banda))}
    for obj in OBJETIVOS:
        y = banda[obj].to_numpy(dtype=float)
        resultados[obj] = {}
        for cond, X in Xs.items():
            oof = np.full(len(banda), np.nan)
            for s in np.unique(canciones_arr):
                tr, te = canciones_arr != s, canciones_arr == s
                m = HistGradientBoostingRegressor(
                    max_iter=250, learning_rate=0.08, max_depth=None,
                    min_samples_leaf=25, l2_regularization=1.0, random_state=7)
                m.fit(X[tr], y[tr])
                oof[te] = m.predict(X[te])
            rho_pool = float(stats.spearmanr(oof, y)[0])
            rho_s = spearman_por_cancion(oof, y, canciones_arr)
            resultados[obj][cond] = {"rho_pooled": rho_pool,
                                    "rho_por_cancion_media": float(np.nanmean(list(rho_s.values()))),
                                    "rho_por_cancion": rho_s}
            print(f"  {obj:18s} {cond:10s} rho={rho_pool:+.3f}", flush=True)
        # prueba principal: A+D2 vs A
        base = resultados[obj]["A"]["rho_por_cancion"]
        alt = resultados[obj]["A+D2"]["rho_por_cancion"]
        d = np.array([alt.get(s, np.nan) - base.get(s, np.nan) for s in base])
        resultados[obj]["prueba_A_mas_D2"] = {
            "delta_mediana": float(np.nanmedian(d)), "p_perm": perm_pareada(d),
            "n": int(np.sum(~np.isnan(d)))}
        print(f"    -> Δ(A+D2-A) mediana={np.nanmedian(d):+.4f} p={perm_pareada(d):.4f}", flush=True)

    SALIDA_RES.write_text(json.dumps(resultados, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\nGuardado: {SALIDA_RES}")

if __name__ == "__main__":
    main()
