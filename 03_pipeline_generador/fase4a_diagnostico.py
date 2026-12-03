#!/usr/bin/env python3 -I
"""Fase 4a: diagnóstico cuantitativo de por dónde se pierde el F1 (v1, checkpoints existentes).

Descompone el error de colocación con oráculos de presupuesto:
  (a) presupuesto global N* por nivel (decodificador v1 actual)
  (b) presupuesto oráculo por canción (N = |GT|)  → aísla el error de presupuesto global
  (c) presupuesto oráculo por bloque de 4 beats (conteos GT por bloque) → aísla densidad local
Además: línea base de panel por mayoría (train), tasa de acordes GT vs predicha,
y resumen de paradas tempranas (infradestrenamiento).
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

import sys
RAIZ = Path(__file__).resolve().parents[1]  # raíz del repositorio
sys.path.insert(0, str(Path(__file__).resolve().parent))
from fase3b_train import cargar_canciones  # noqa: E402
from fase3c_infer_eval import cargar_ckpt, inferir, decodificar, gt_eventos, metricas  # noqa: E402

BASE = Path(str(RAIZ / "work/piu_2026_12_03"))
SAL = BASE / "eval"
BLOQUE = 96  # 4 beats * 24 pos

def decodificar_bloques(P, c, med_hold, presupuestos):
    """Presupuesto por bloque: en cada bloque de BLOQUE posiciones se toman los
    k_i de mayor probabilidad (k_i = presupuestos[i]), con NMS ±1."""
    n = len(P)
    dentro = c["dentro"]
    elegidos = []
    for b0 in range(0, n, BLOQUE):
        k = presupuestos[b0 // BLOQUE]
        if k <= 0:
            continue
        fin = min(b0 + BLOQUE, n)
        cand = [i for i in range(b0, fin) if dentro[i]]
        cand.sort(key=lambda i: -P[i, 0])
        puestos = 0
        for pos in cand:
            if puestos >= k:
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
                puestos += 1
    elegidos.sort()
    return [(float(c["grid_t"][pos]), panel, es_hold, largo)
            for pos, panel, es_hold, largo in elegidos]

def main():
    canciones = cargar_canciones()
    train = [(s, chs) for s, sp, chs in canciones if sp == "train"]
    test = [(s, chs) for s, sp, chs in canciones if sp == "test"]
    # presupuesto N* por nivel (igual que fase3c)
    dens_nivel = {}
    for s, chs in train:
        for cid, c in chs.items():
            bucket = int(min(4, c["nivel"] // 5))
            dens_nivel.setdefault(bucket, []).append(c["tap"].sum() + c["hold"].sum())
    dens_nivel = {k: int(round(float(np.median(v)))) for k, v in dens_nivel.items()}
    # línea base de panel por mayoría (distribución marginal de train)
    cuentas = np.zeros(5)
    for s, chs in train:
        for c in chs.values():
            cuentas += c["tap"].sum(0) + c["hold"].sum(0)
    mayoria = int(np.argmax(cuentas))
    dist = cuentas / cuentas.sum()
    acierto_mayoria_global = float(dist[mayoria])
    filas = []
    acordes_gt, acordes_pred, n_filas_gt, n_filas_pred = 0, 0, 0, 0
    for cond in ["A"]:
        for seed in [0, 1, 2]:
            red, ck = cargar_ckpt(cond, seed)
            for song, chs in test:
                for cid, c in chs.items():
                    P = inferir(red, ck, c, c["f_pose"])
                    gt = gt_eventos(c)
                    bucket = int(min(4, c["nivel"] // 5))
                    # GT por bloque (eventos, no filas)
                    gt_por_pos = (c["tap"] + c["hold"]).sum(1)
                    presup = [int(gt_por_pos[b0:min(b0 + BLOQUE, len(gt_por_pos))].sum())
                              for b0 in range(0, len(gt_por_pos), BLOQUE)]
                    variantes = {
                        "a_global_N*": decodificar(P, c, ck["med_hold"], presupuesto=dens_nivel[bucket]),
                        "b_oraculo_cancion": decodificar(P, c, ck["med_hold"], presupuesto=len(gt)),
                        "c_oraculo_bloques": decodificar_bloques(P, c, ck["med_hold"], presup),
                    }
                    for nombre, pred in variantes.items():
                        m = metricas(pred, gt, 0.025)
                        filas.append({"cond": cond, "seed": seed, "song": song, "chart": cid,
                                      "variante": nombre, **m})
                    # acordes (filas con >=2 paneles)
                    tp = c["tap"] + c["hold"]
                    n_filas_gt += int((tp.sum(1) >= 2).sum())
                    acordes_gt += int((tp.sum(1) >= 2).sum())
                    for t, p, h, l in variantes["a_global_N*"]:
                        pass
                    # acordes predichos: agrupar pred por tiempo
                    from collections import Counter
                    ct = Counter(round(t, 3) for t, p, h, l in variantes["a_global_N*"])
                    n_filas_pred += len(ct)
                    acordes_pred += sum(1 for v in ct.values() if v >= 2)
    df = pd.DataFrame(filas)
    df.to_csv(SAL / "diagnostico_oraculos.csv", index=False)
    resumen = df.groupby("variante")[["f1", "prec", "rec"]].mean().round(3)
    print("=== Oráculos de presupuesto (A, 3 semillas, ±25 ms) ===")
    print(resumen)
    print("\n=== Panel ===")
    # acierto de la mayoría sobre los eventos GT de test
    aciertos_gt = []
    for song, chs in test:
        for c in chs.values():
            aciertos_gt.append(dist @ (c["tap"].sum(0) + c["hold"].sum(0)) / max(1, (c["tap"].sum() + c["hold"].sum())))
    print(f"panel mayoritario de train: {['UL','UR','C','DL','DR'][mayoria]} "
          f"(p={dist[mayoria]:.3f}); acierto esperado por mayoría en test: {np.mean(aciertos_gt):.3f}")
    print(f"cabeza de paneles v1 (por onsets emparejados): ~0.22-0.24 (de resultados_por_chart.csv)")
    print("\n=== Acordes (filas con >=2 paneles) ===")
    print(f"GT: {acordes_gt}/{n_filas_gt} filas ({acordes_gt/max(1,n_filas_gt):.1%}) | "
          f"pred: {acordes_pred}/{n_filas_pred} ({acordes_pred/max(1,n_filas_pred):.1%})")
    print("\n=== Paradas tempranas (registro) ===")
    reg = pd.read_csv(BASE / "registro_experimentos.csv", header=None,
                      names=["cond", "seed", "params", "mejor_val", "mejor_ep", "epocas", "segundos"])
    print(reg.groupby("cond")["mejor_ep"].agg(["min", "max", "mean"]).round(1))
    reg.to_csv(BASE / "registro_experimentos.csv", index=False, header=True)  # reescribir con cabecera
    (SAL / "diagnostico_resumen.json").write_text(json.dumps({
        "oraculos": json.loads(resumen.reset_index().to_json(orient="records")),
        "panel_mayoria": {"panel": ["UL", "UR", "C", "DL", "DR"][mayoria],
                          "p": float(dist[mayoria]), "acierto_esperado_test": float(np.mean(aciertos_gt))},
        "acordes": {"gt_frac": acordes_gt / max(1, n_filas_gt), "pred_frac": acordes_pred / max(1, n_filas_pred)},
    }, indent=1), encoding="utf-8")

if __name__ == "__main__":
    main()
