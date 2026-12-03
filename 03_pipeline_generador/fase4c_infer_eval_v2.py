#!/usr/bin/env python3 -I
"""Fase 4c: evaluación v2 en test + comparación v1↔v2 + pareadas.

Mismo protocolo de inferencia/decodificación que v1 (presupuesto N* por nivel,
NMS ±1, umbral 0.5 para paneles), con tres añadidos del diagnóstico:
  - exactitud de panel contra la línea base por mayoría de train
  - tasa de acordes (filas con >=2 paneles) GT vs predicha, bien calculada
  - correlación de Spearman de la densidad por bloques de 4 beats
"""
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import sys
RAIZ = Path(__file__).resolve().parents[1]  # raíz del repositorio
sys.path.insert(0, str(Path(__file__).resolve().parent))
from fase3b_train import cargar_canciones, WIN, D_POSE  # noqa: E402
from fase3b_train import ESPEJO_PANEL  # noqa: E402  (no usado; se mantiene el protocolo v1)
from fase4b_train_v2 import Red2, val_interna  # noqa: E402
from fase3c_infer_eval import decodificar, gt_eventos, metricas, snapear_audio, TOL_MS  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

BASE = Path(str(RAIZ / "work/piu_2026_12_03"))
RUNS = BASE / "runs"
FEAT = BASE / "features"
SAL = BASE / "eval_v2"
SAL.mkdir(parents=True, exist_ok=True)
STRIDE_INF = 96
BLOQUE = 96

def cargar_ckpt_v2(nombre):
    ck = torch.load(RUNS / nombre, map_location="cpu", weights_only=False)
    red = Red2(ck["con_pose"])
    red.load_state_dict(ck["estado"])
    red.eval()
    return red, ck

def inferir_v2(red, ck, c, xp=None):
    """Probabilidades (sigmoid sobre logits) promediadas por ventanas."""
    n = c["f_audio"].shape[0]
    P = np.zeros((n, 11))
    Cnt = np.zeros(n)
    for ini in range(0, n, STRIDE_INF):
        fin = min(ini + WIN, n)
        if fin - ini < 16:
            break
        L = fin - ini
        xa = (torch.tensor(c["f_audio"][ini:fin][None]) - torch.tensor(ck["mu_a"])) / torch.tensor(ck["sd_a"])
        if xp is not None:
            xseg = np.asarray(xp[ini:fin])
            if len(xseg) < L:
                xseg = np.concatenate([xseg, np.zeros((L - len(xseg), xseg.shape[1]), dtype=xseg.dtype)], axis=0)
            xpi = torch.tensor(xseg[None])
        else:
            xpi = torch.zeros((1, L, D_POSE))
        xpi = (xpi - torch.tensor(ck["mu_p"])) / torch.tensor(ck["sd_p"])
        nv = torch.tensor([c["nivel"]])
        with torch.no_grad():
            lc, lp, lh = red(xa, xpi, nv, True)
        P[ini:fin, 0] += torch.sigmoid(lc[0]).numpy()
        P[ini:fin, 1:6] += torch.sigmoid(lp[0]).T.numpy()
        P[ini:fin, 6:11] += torch.sigmoid(lh[0]).T.numpy()
        Cnt[ini:fin] += 1
    Cnt[Cnt == 0] = 1
    return P / Cnt[:, None]

def pareada(d, c1, c2):
    p1 = d[d["cond"] == c1].groupby(["song", "seed"])["f1"].mean()
    p2 = d[d["cond"] == c2].groupby(["song", "seed"])["f1"].mean()
    un = p1.index.union(p2.index)
    dif = (p2.reindex(un) - p1.reindex(un)).dropna()
    if len(dif) == 0:
        return {"n": 0}
    rng = np.random.default_rng(7)
    boots = [float(rng.choice(dif.values, len(dif), True).mean()) for _ in range(10000)]
    return {"n": int(len(dif)), "delta_media": float(dif.mean()),
            "ic95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
            "wins": int((dif > 0).sum()), "ties": int((dif == 0).sum()),
            "losses": int((dif < 0).sum())}

def main():
    canciones = cargar_canciones()
    train = [(s, chs) for s, sp, chs in canciones if sp == "train"]
    test = [(s, chs) for s, sp, chs in canciones if sp == "test"]
    test_songs = [s for s, _ in test]
    dens_nivel = {}
    for s, chs in train:
        for cid, c in chs.items():
            bucket = int(min(4, c["nivel"] // 5))
            dens_nivel.setdefault(bucket, []).append(c["tap"].sum() + c["hold"].sum())
    dens_nivel = {k: int(round(float(np.median(v)))) for k, v in dens_nivel.items()}
    # línea base de panel por mayoría (train) y tasa de acordes GT
    cuentas = np.zeros(5)
    filas_nota = 0
    filas_acorde = 0
    for s, chs in train:
        for c in chs.values():
            cuentas += c["tap"].sum(0) + c["hold"].sum(0)
            tp = (c["tap"] + c["hold"]).sum(1)
            filas_nota += int((tp >= 1).sum())
            filas_acorde += int((tp >= 2).sum())
    dist = cuentas / cuentas.sum()
    acorde_rate_train = filas_acorde / max(1, filas_nota)

    resultados = []
    dens_corr = defaultdict(list)
    for cond in ["A", "B", "C", "D", "E"]:
        for seed in [0, 1, 2]:
            try:
                red, ck = cargar_ckpt_v2(f"final_{cond}_{seed}_v2.pt")
            except FileNotFoundError:
                print(f"sin checkpoint v2 {cond} {seed}; se omite")
                continue
            for si, (song, chs) in enumerate(test):
                z = np.load(FEAT / f"{song}_audio100.npz")
                beats = np.asarray(z["beats"], dtype=float)
                for cid, c in chs.items():
                    if cond == "D":
                        c2 = dict(c); c2["f_audio"] = np.zeros_like(c["f_audio"]); c = c2
                    if cond == "E":
                        xp = np.zeros_like(c["f_pose"])
                    elif cond == "C":
                        otra = test[(si + 1) % len(test)][1]
                        xp = otra[cid] if cid in otra else list(otra.values())[0]
                        xp = xp["f_pose"]
                    else:
                        xp = c["f_pose"]
                    P = inferir_v2(red, ck, c, xp)
                    gt = gt_eventos(c)
                    bucket = int(min(4, c["nivel"] // 5))
                    presupuesto = dens_nivel[bucket]
                    pred = decodificar(P, c, ck["med_hold"], presupuesto=presupuesto)
                    # acordes: filas con >=2 paneles (GT y predicha)
                    tp_f = (c["tap"] + c["hold"]).sum(1)
                    acorde_gt = float((tp_f >= 2).sum() / max(1, (tp_f >= 1).sum()))
                    ct = Counter(round(t, 3) for t, p, h, l in pred)
                    acorde_pred = sum(1 for v in ct.values() if v >= 2) / max(1, len(ct))
                    for tol in TOL_MS:
                        m = metricas(pred, gt, tol / 1000.0)
                        resultados.append({"cond": cond, "seed": seed, "song": song, "chart": cid,
                                           "dif": c["dif"], "nivel": c["nivel"], "tol_ms": tol,
                                           "timing": "original", "dec": "presupuesto",
                                           "acorde_gt": acorde_gt, "acorde_pred": acorde_pred, **m})
                    # densidad por bloque (Spearman)
                    n_pos = len(c["tap"])
                    gt_por_pos = (c["tap"] + c["hold"]).sum(1)
                    pred_por_pos = np.zeros(n_pos)
                    for t, p, h, l in pred:
                        pos = int(np.searchsorted(c["grid_t"], t))
                        if 0 <= pos < n_pos:
                            pred_por_pos[pos] += 1
                    nb = int(np.ceil(n_pos / BLOQUE))
                    g, q = [], []
                    for b in range(nb):
                        if c["dentro"][b * BLOQUE:min((b + 1) * BLOQUE, n_pos)].mean() < 0.9:
                            continue
                        g.append(gt_por_pos[b * BLOQUE:(b + 1) * BLOQUE].sum())
                        q.append(pred_por_pos[b * BLOQUE:(b + 1) * BLOQUE].sum())
                    if len(g) >= 5:
                        rho = spearmanr(g, q).statistic
                        dens_corr[f"{cond}"].append(0.0 if np.isnan(rho) else float(rho))
                    # variante timing estimado
                    if len(beats) > 4:
                        pred_sn = [(snapear_audio(t, beats, 4), p, h, l) for t, p, h, l in pred]
                        m = metricas(pred_sn, gt, 0.025)
                        resultados.append({"cond": cond, "seed": seed, "song": song, "chart": cid,
                                           "dif": c["dif"], "nivel": c["nivel"], "tol_ms": 25,
                                           "timing": "estimado", "dec": "presupuesto", **m})
    df = pd.DataFrame(resultados)
    df.to_csv(SAL / "resultados_por_chart.csv", index=False)

    d25 = df[(df.tol_ms == 25) & (df.timing == "original")]
    # v1 para comparar
    v1 = pd.read_csv(BASE / "eval/resultados_por_chart.csv")
    v1 = v1[(v1.tol_ms == 25) & (v1.timing == "original") & (v1.dec == "presupuesto")]
    comp = {"v1": {c: round(float(v1[v1.cond == c]["f1"].mean()), 3) for c in ["A", "B", "C", "D", "E", "BASE"]},
            "v2": {c: round(float(d25[d25.cond == c]["f1"].mean()), 3) for c in ["A", "B", "C", "D", "E"]}}
    panel_v2 = {c: round(float(d25[d25.cond == c]["panel_exact"].mean()), 3) for c in ["A", "B", "C", "D", "E"]}
    acorde_v2 = {c: round(float(d25.groupby("cond")["acorde_pred"].mean()[c]), 3) for c in ["A", "B", "C", "D", "E"]}
    res = {"f1_25": comp, "f1_20": {c: round(float(df[(df.tol_ms == 20) & (df.timing == "original") & (df.cond == c)]["f1"].mean()), 3)
                                     for c in ["A", "B", "C", "D", "E"]},
           "panel_exact": panel_v2, "panel_mayoria_esperada_test": None,
           "acorde_rate_train": round(float(acorde_rate_train), 3), "acorde_pred_v2": acorde_v2,
           "densidad_bloque_spearman": {k: round(float(np.mean(v)), 3) for k, v in dens_corr.items()},
           "pareadas_25": {"B-A": pareada(d25, "A", "B"), "B-C": pareada(d25, "C", "B"),
                           "E-A": pareada(d25, "A", "E"), "B-D": pareada(d25, "D", "B")},
           "timing_estimado_25": {c: round(float(df[(df.tol_ms == 25) & (df.timing == "estimado") & (df.cond == c)]["f1"].mean()), 3)
                                   for c in ["A", "B", "C", "D", "E"]},
           "por_dificultad": {c: {str(k): round(v, 3) for k, v in
                                   d25[d25.cond == c].groupby("dif")["f1"].mean().items()}
                               for c in ["A", "B", "C", "D", "E"]}}
    # acierto esperado de la mayoría en test
    aciertos = []
    for song, chs in test:
        for c in chs.values():
            n = c["tap"].sum() + c["hold"].sum()
            aciertos.append(float(dist @ (c["tap"].sum(0) + c["hold"].sum(0)) / max(1, n)))
    res["panel_mayoria_esperada_test"] = round(float(np.mean(aciertos)), 3)
    (SAL / "resumen_v2.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(res, indent=1, ensure_ascii=False))

if __name__ == "__main__":
    main()
