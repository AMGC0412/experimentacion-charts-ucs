#!/usr/bin/env python3 -I
"""Fase 3c: inferencia en test + decodificación + evaluación A/B/C/D/E + línea base.

Métricas por chart: F1 de onsets a ±20 y ±25 ms (emparejamiento temporal voraz),
exactitud de conjuntos de paneles entre onsets emparejados, exactitud de tipo
(tap/hold) y MAE de longitud de holds, densidad (notas/s) contra la real.
Además: variante con timing estimado desde el audio (snapeo a la rejilla de beats
de music_analysis) y línea base simple (umbral de envolvente + densidad por nivel).
"""
import json
from pathlib import Path

import numpy as np
import torch

import sys
RAIZ = Path(__file__).resolve().parents[1]  # raíz del repositorio
sys.path.insert(0, str(Path(__file__).resolve().parent))
from fase3b_train import Red, cargar_canciones, WIN, D_POSE  # noqa: E402

BASE = Path(str(RAIZ / "work/piu_2026_12_03"))
RUNS = BASE / "runs"
FEAT = BASE / "features"
SAL = BASE / "eval"
SAL.mkdir(parents=True, exist_ok=True)
STRIDE_INF = 96
TOL_MS = [20, 25]
PANELES = ["UL", "UR", "C", "DL", "DR"]

def cargar_ckpt(cond, seed):
    ck = torch.load(RUNS / f"mejor_{cond}_{seed}.pt", map_location="cpu", weights_only=False)
    red = Red(ck["con_pose"])
    red.load_state_dict(ck["estado"])
    red.eval()
    return red, ck

def inferir(red, ck, c, xp=None):
    """Probabilidades promediadas sobre toda la canción (stride 96, promedio)."""
    n = c["f_audio"].shape[0]
    P = np.zeros((n, 11), dtype=np.float64)  # colocación + 5 paneles + 5 holds
    C = np.zeros(n)
    for ini in range(0, n, STRIDE_INF):
        fin = min(ini + WIN, n)
        if fin - ini < 16:
            break
        xa = (torch.tensor(c["f_audio"][ini:fin][None]) - torch.tensor(ck["mu_a"])) / torch.tensor(ck["sd_a"])
        L = fin - ini
        if xp is not None:
            xseg = np.asarray(xp[ini:fin])
            if len(xseg) < L:  # pose ajena más corta (control C): relleno con ceros
                xseg = np.concatenate([xseg, np.zeros((L - len(xseg), xseg.shape[1]), dtype=xseg.dtype)], axis=0)
            xpi = torch.tensor(xseg[None])
        else:
            xpi = torch.zeros((1, L, D_POSE))
        xpi = (xpi - torch.tensor(ck["mu_p"])) / torch.tensor(ck["sd_p"])
        nv = torch.tensor([c["nivel"]])
        with torch.no_grad():
            pc, pp, ph = red(xa, xpi, nv, True)
        L = fin - ini
        P[ini:fin, 0] += pc[0].numpy()
        P[ini:fin, 1:6] += pp[0].T.numpy()
        P[ini:fin, 6:11] += ph[0].T.numpy()
        C[ini:fin] += 1
    C[C == 0] = 1
    return P / C[:, None]

def decodificar(P, c, med_hold, presupuesto=None):
    """Eventos [(t, panel, es_hold, len_pos)].

    presupuesto: N* objetivo de notas (mediana de train para el nivel). Si es None,
    umbral fijo 0.5. Con presupuesto se eligen las N* posiciones de mayor
    probabilidad (mismo criterio de orden para todas las condiciones).
    """
    n = len(P)
    p_col = P[:, 0].copy()
    dentro = c["dentro"]
    elegidos = []
    if presupuesto is not None:
        cand = [int(i) for i in np.argsort(-p_col) if dentro[i]]
        for pos in cand:
            if len(elegidos) >= presupuesto:
                break
            if any(abs(pos - q) <= 1 for q, *_ in elegidos):
                continue
            pan = P[pos, 1:6]
            activos = np.where(pan >= 0.5)[0]
            if len(activos) == 0:
                activos = [int(np.argmax(pan))]
            bucket = int(min(4, c["nivel"] // 5))
            for a in activos:
                es_hold = bool(P[pos, 6 + a] >= 0.5)
                largo = med_hold.get(bucket, 24) if es_hold else 0
                elegidos.append((pos, int(a), es_hold, largo))
    else:
        for pos in np.argsort(-p_col):
            if p_col[pos] < 0.5 or not dentro[pos]:
                continue
            if any(abs(pos - q) <= 1 for q, *_ in elegidos):
                continue
            pan = P[pos, 1:6]
            activos = np.where(pan >= 0.5)[0]
            if len(activos) == 0:
                activos = [int(np.argmax(pan))]
            bucket = int(min(4, c["nivel"] // 5))
            for a in activos:
                es_hold = bool(P[pos, 6 + a] >= 0.5)
                largo = med_hold.get(bucket, 24) if es_hold else 0
                elegidos.append((pos, int(a), es_hold, largo))
    elegidos.sort()
    return [(float(c["grid_t"][pos]), panel, es_hold, largo)
            for pos, panel, es_hold, largo in elegidos]

def gt_eventos(c):
    ev = []
    tap, hold = c["tap"], c["hold"]
    for pos in range(len(tap)):
        if not c["dentro"][pos]:
            continue
        for p in range(5):
            if tap[pos, p]:
                ev.append((float(c["grid_t"][pos]), p, False, 0))
            elif hold[pos, p]:
                ev.append((float(c["grid_t"][pos]), p, True, int(c["hold_fin"][pos, p])))
    return ev

def emparejar(pred, gt, tol_s):
    """Voraz por tiempo; devuelve pares (índice_pred, índice_gt)."""
    p_t = np.array([e[0] for e in pred]) if pred else np.array([])
    g_t = np.array([e[0] for e in gt]) if gt else np.array([])
    usados = set()
    pares = []
    for j in np.argsort(g_t):
        if len(p_t) == 0:
            break
        d = np.abs(p_t - g_t[j])
        d[[k for k in usados]] = np.inf
        i = int(np.argmin(d))
        if d[i] <= tol_s:
            pares.append((i, j))
            usados.add(i)
    return pares

def metricas(pred, gt, tol_s):
    pares = emparejar(pred, gt, tol_s)
    tp = len(pares)
    prec = tp / max(1, len(pred))
    rec = tp / max(1, len(gt))
    f1 = 2 * prec * rec / max(1e-9, prec + rec)
    # paneles: coincidencia exacta del conjunto entre onsets emparejados
    exactos, jac, tipos_ok, hold_largo_err = 0, [], 0, []
    for i, j in pares:
        sp = {p for t, p, h, l in [pred[i]]}
        sg = {p for t, p, h, l in [gt[j]]}
        exactos += sp == sg
        jac.append(len(sp & sg) / len(sp | sg))
        tipos_ok += (pred[i][2] == gt[j][2])
        if gt[j][2] and pred[i][2]:
            hold_largo_err.append(abs(pred[i][3] - gt[j][3]))
    return {"f1": f1, "prec": prec, "rec": rec,
            "panel_exact": exactos / max(1, len(pares)),
            "panel_jacc": float(np.mean(jac)) if jac else np.nan,
            "tipo_ok": tipos_ok / max(1, len(pares)),
            "hold_mae_pos": float(np.mean(hold_largo_err)) if hold_largo_err else np.nan,
            "n_pred": len(pred), "n_gt": len(gt), "tp": tp}

def densidad(pred, gt, dur):
    return (len(pred) / dur if dur > 0 else 0), (len(gt) / dur if dur > 0 else 0)

def snapear_audio(t, beats, sub=4):
    if len(beats) < 2:
        return t
    i = np.searchsorted(beats, t)
    i = max(1, min(i, len(beats) - 1))
    b0, b1 = beats[i - 1], beats[i]
    paso = (b1 - b0) / sub
    return b0 + round((t - b0) / paso) * paso

def main():
    canciones = cargar_canciones()
    test = [(s, chs) for s, sp, chs in canciones if sp == "test"]
    test_songs = [s for s, _ in test]
    print("test:", test_songs)
    # línea base: densidad objetivo por nivel desde TRAIN
    train = [(s, chs) for s, sp, chs in canciones if sp == "train"]
    dens_nivel = {}
    for s, chs in train:
        for cid, c in chs.items():
            bucket = int(min(4, c["nivel"] // 5))
            dens_nivel.setdefault(bucket, []).append(c["tap"].sum() + c["hold"].sum())
    dens_nivel = {k: float(np.mean(v)) for k, v in dens_nivel.items()}
    hold_frac = float(np.mean([c["hold"].sum() / max(1, c["tap"].sum() + c["hold"].sum())
                               for s, chs in train for c in chs.values()]))
    resultados = []
    for cond, seeds in [("A", [0, 1, 2]), ("B", [0, 1, 2]), ("C", [0, 1, 2]),
                       ("D", [0, 1, 2]), ("E", [0, 1, 2])]:
        for seed in seeds:
            try:
                red, ck = cargar_ckpt(cond, seed)
            except FileNotFoundError:
                print(f"sin checkpoint {cond} {seed}; se omite")
                continue
            for si, (song, chs) in enumerate(test):
                z = np.load(FEAT / f"{song}_audio100.npz")
                beats = np.asarray(z["beats"], dtype=float)
                for cid, c in chs.items():
                    if cond == "D":
                        c_base = dict(c); c_base["f_audio"] = np.zeros_like(c["f_audio"]); c = c_base
                    if cond == "E":
                        xp = np.zeros_like(c["f_pose"])
                    elif cond == "C":
                        otra = test[(si + 1) % len(test)][1][cid] if cid in test[(si + 1) % len(test)][1] \
                            else list(test[(si + 1) % len(test)][1].values())[0]
                        xp = otra["f_pose"]
                    else:
                        xp = c["f_pose"]
                    P = inferir(red, ck, c, xp)
                    gt = gt_eventos(c)
                    bucket = int(min(4, c["nivel"] // 5))
                    presupuesto = int(dens_nivel.get(bucket, 400))
                    for dec in ["umbral", "presupuesto"]:
                        pred = decodificar(P, c, ck["med_hold"],
                                           presupuesto=(presupuesto if dec == "presupuesto" else None))
                        for tol in TOL_MS:
                            m = metricas(pred, gt, tol / 1000.0)
                            resultados.append({"cond": cond, "seed": seed, "song": song, "chart": cid,
                                               "dif": c["dif"], "nivel": c["nivel"], "tol_ms": tol,
                                               "timing": "original", "dec": dec, **m})
                    # variante: timing estimado desde el audio (snapeo a 1/16 de la rejilla)
                    if len(beats) > 4:
                        pred_sn = [(snapear_audio(t, beats, 4), p, h, l) for t, p, h, l in
                                   decodificar(P, c, ck["med_hold"], presupuesto=presupuesto)]
                        m = metricas(pred_sn, gt, 0.025)
                        resultados.append({"cond": cond, "seed": seed, "song": song, "chart": cid,
                                           "dif": c["dif"], "nivel": c["nivel"], "tol_ms": 25,
                                           "timing": "estimado", "dec": "presupuesto", **m})
    # línea base simple (sin red): picos de onset con densidad objetivo por nivel
    for song, chs in test:
        z = np.load(FEAT / f"{song}_audio100.npz")
        env, fps, dur = z["onset"], float(z["fps"]), float(z["dur"])
        beats = z["beats"] if len(z["beats"]) > 4 else None
        for cid, c in chs.items():
            bucket = int(min(4, c["nivel"] // 5))
            objetivo = dens_nivel.get(bucket, 400)
            # umbral adaptativo: percentil que deja tantos picos como objetivo
            orden = np.argsort(-env)
            picos = []
            usados = np.zeros(len(env), bool)
            for i in orden:
                if len(picos) >= objetivo:
                    break
                if usados[max(0, i - 3):i + 4].any():
                    continue
                picos.append(i); usados[i] = True
            t_pic = np.sort(np.array(picos) / fps)
            pred = []
            for k, t in enumerate(t_pic):
                if t > c["grid_t"][np.where(c["dentro"])[0]].max():
                    continue
                es_hold = (k % max(1, int(round(1 / max(0.02, hold_frac))))) == 0
                pred.append((float(t), k % 5, es_hold, 24))
            gt = gt_eventos(c)
            for tol in TOL_MS:
                m = metricas(pred, gt, tol / 1000.0)
                resultados.append({"cond": "BASE", "seed": -1, "song": song, "chart": cid,
                                   "dif": c["dif"], "nivel": c["nivel"], "tol_ms": tol,
                                   "timing": "original", "dec": "presupuesto", **m})
    import pandas as pd
    df = pd.DataFrame(resultados)
    df.to_csv(SAL / "resultados_por_chart.csv", index=False)
    print(df[df.dec == "presupuesto"].groupby(["cond", "tol_ms"])["f1"].agg(["mean", "std", "count"]).round(3))
    (SAL / "resumen.json").write_text(json.dumps(
        {"n_test_songs": len(test_songs), "n_filas": len(df)}, indent=1), encoding="utf-8")

if __name__ == "__main__":
    main()
