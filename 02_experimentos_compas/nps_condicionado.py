#!/usr/bin/env python3 -I
"""Presupuesto global condicionado: NPS por chart dados el nivel y los rasgos de canción.
El nivel es ENTRADA del compositor (como en DDC), no objetivo de predicción."""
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

df = pd.read_parquet(BASE / "dataset_compas_v2.parquet")
banda = df[(df["nivel"] >= 9) & (df["nivel"] <= 20)].copy()

charts = []
for (sid, cid), g in banda.groupby(["song_id", "chart_id"]):
    charts.append({
        "song_id": sid, "chart_id": cid, "nivel": g["nivel"].iloc[0],
        "nps": g["dens_raw"].sum() / max(1e-9, g["v2_dur_compas_s"].sum()),
        **{f"m_{c}": g[c].mean() for c in banda.columns if c.startswith("v2_")},
    })
ch = pd.DataFrame(charts).dropna()
feat_song = [c for c in ch.columns if c.startswith("m_v2_")]

def loo(X, y, songs, modelo):
    oof = np.full(len(y), np.nan)
    for s in np.unique(songs):
        tr, te = songs != s, songs == s
        if modelo == "ridge":
            sc = StandardScaler().fit(X[tr])
            m = RidgeCV(alphas=[0.1, 1, 10, 100, 1000]).fit(sc.transform(X[tr]), y[tr])
            oof[te] = m.predict(sc.transform(X[te]))
        else:
            m = HistGradientBoostingRegressor(max_iter=250, learning_rate=0.08,
                                               min_samples_leaf=15, l2_regularization=1.0,
                                               random_state=7).fit(X[tr], y[tr])
            oof[te] = m.predict(X[te])
    return oof

out = {"n_charts": int(len(ch)), "n_canciones": int(ch["song_id"].nunique())}
y = ch["nps"].to_numpy(float)
s = ch["song_id"].to_numpy()

for nombre, cols, modelo in [
    ("solo_nivel_ridge", ["nivel"], "ridge"),
    ("solo_audio_hgb", feat_song, "hgb"),
    ("nivel_audio_ridge", ["nivel"] + feat_song, "ridge"),
    ("nivel_audio_hgb", ["nivel"] + feat_song, "hgb"),
]:
    X = ch[cols].to_numpy(float)
    oof = loo(X, y, s, modelo)
    mae = float(np.mean(np.abs(oof - y)))
    r2 = float(1 - np.sum((y - oof) ** 2) / np.sum((y - y.mean()) ** 2))
    rho = float(stats.spearmanr(oof, y)[0])
    out[nombre] = {"rho": rho, "r2": r2, "mae": mae}
    print(f"{nombre:18s} rho={rho:+.3f} r2={r2:+.3f} MAE={mae:.3f} notas/s")

# correlación parcial: nivel controlado
out["rho_nivel_nps"] = float(stats.spearmanr(ch["nivel"], ch["nps"])[0])
(BASE / "resultados_nps_condicionado.json").write_text(json.dumps(out, ensure_ascii=False, indent=1),
                                                        encoding="utf-8")
print("guardado: resultados_nps_condicionado.json")
