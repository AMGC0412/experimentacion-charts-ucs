#!/usr/bin/env python3 -I
"""Fase 5d: entrenador v3 = v2 (misma arquitectura y correcciones) con TODOS los
datos del Drive nuevo (75 canciones). Cambios operativos: sufijo _v3 (no pisa v2),
TAM 4000 ventanas/época (más canciones), mismo protocolo: piloto con validación
interna de 5 canciones agrupadas -> E* fijo para las 15 corridas finales."""
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

RAIZ = Path(__file__).resolve().parents[1]  # raíz del repositorio
sys.path.insert(0, str(Path(__file__).resolve().parent))
from fase3b_train import cargar_canciones, espejo_pose, ESPEJO_PANEL, WIN, STRIDE_TRAIN, D_POSE  # noqa: E402
from fase4b_train_v2 import Red2, lote_v2, perdida_v2, val_interna  # noqa: E402

BASE = Path(str(RAIZ / "work/piu_2026_12_03"))
RUNS = BASE / "runs"
RUNS.mkdir(parents=True, exist_ok=True)
torch.set_num_threads(2)
TAM = 4000

def preparar_v3(seed, excluir_val_int=False):
    """Igual que fase4b.preparar pero con el dataset v3 (75 canciones)."""
    torch.manual_seed(seed); np.random.seed(seed)
    canciones = cargar_canciones()
    vint = val_interna(canciones) if excluir_val_int else set()
    tr, va = [], []
    mapa = {}
    for song, sp, chs in canciones:
        for cid, c in chs.items():
            mapa[(song, cid)] = c
            n = c["f_audio"].shape[0]
            if n < WIN:
                continue
            destino = None
            if sp == "train" and song not in vint:
                destino = tr
            elif sp == "train" and excluir_val_int:
                destino = va
            elif sp == "validation" and not excluir_val_int:
                destino = va
            if destino is None:
                continue
            for ini in range(0, n - WIN + 1, STRIDE_TRAIN):
                if c["dentro"][ini:ini + WIN].mean() > 0.9:
                    destino.append((song, cid, ini))
    fuentes_stats = list(tr) + (list(va) if excluir_val_int else [])
    rng = np.random.default_rng(seed)
    muestra = [fuentes_stats[i] for i in rng.choice(len(fuentes_stats), size=min(600, len(fuentes_stats)), replace=False)]
    mu_a = np.concatenate([mapa[(k[0], k[1])]["f_audio"][:WIN] for k in muestra]).mean(0)
    sd_a = np.concatenate([mapa[(k[0], k[1])]["f_audio"][:WIN] for k in muestra]).std(0) + 1e-6
    mu_p = np.concatenate([mapa[(k[0], k[1])]["f_pose"][:WIN] for k in muestra]).mean(0)
    sd_p = np.concatenate([mapa[(k[0], k[1])]["f_pose"][:WIN] for k in muestra]).std(0) + 1e-6
    hold_len = defaultdict(list)
    for song, cid, _ in tr:
        c = mapa[(song, cid)]
        hh = c["hold_fin"] > 0
        if hh.any():
            hold_len[int(min(4, c["nivel"] // 5))].extend(c["hold_fin"][hh].tolist())
    med_hold = {k: float(np.median(v)) for k, v in hold_len.items()}
    return canciones, mapa, tr, va, (mu_a, sd_a, mu_p, sd_p), med_hold

def entrenar_v3(condicion, seed, epocas, modo="final", log=print):
    excluir = modo == "pilot"
    canciones, mapa, tr, va, (mu_a, sd_a, mu_p, sd_p), med_hold = preparar_v3(seed, excluir_val_int=excluir)
    con_pose = condicion in ("B", "C", "D", "E")
    red = Red2(con_pose)
    n_par = sum(p.numel() for p in red.parameters())
    opt = torch.optim.AdamW(red.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epocas)
    rng = np.random.default_rng(seed)
    por_bucket = defaultdict(list)
    for k in tr:
        c = mapa[(k[0], k[1])]
        por_bucket[int(min(4, c["nivel"] // 5))].append(k)
    curva = []
    t0 = time.time()
    for ep in range(1, epocas + 1):
        red.train()
        idxs = []
        for _ in range(TAM):
            b = int(rng.integers(0, 5))
            if por_bucket[b]:
                idxs.append(por_bucket[b][int(rng.integers(0, len(por_bucket[b])))])
        rng.shuffle(idxs)
        for b0 in range(0, len(idxs), 32):
            xa, xp, yc, ypan, yhol, nv = lote_v2(mapa, idxs[b0:b0 + 32])
            xa = (xa - torch.tensor(mu_a)) / torch.tensor(sd_a)
            xp = (xp - torch.tensor(mu_p)) / torch.tensor(sd_p)
            if condicion == "D":
                xa = torch.zeros_like(xa)
            usar_pose = not (condicion == "E" and np.random.rand() < 0.5)
            lc, lp, lh = red(xa, xp, nv, usar_pose)
            perd = perdida_v2(lc, yc, lp, ypan, lh, yhol)
            opt.zero_grad(); perd.backward(); opt.step()
        sched.step()
        if va:
            red.eval()
            with torch.no_grad():
                tot, n_ = 0.0, 0
                for b0 in range(0, len(va), 32):
                    xa, xp, yc, ypan, yhol, nv = lote_v2(mapa, va[b0:b0 + 32], espejo_p=0.0)
                    xa = (xa - torch.tensor(mu_a)) / torch.tensor(sd_a)
                    xp = (xp - torch.tensor(mu_p)) / torch.tensor(sd_p)
                    if condicion == "D":
                        xa = torch.zeros_like(xa)
                    lc, lp, lh = red(xa, xp, nv, True)
                    tot += float(perdida_v2(lc, yc, lp, ypan, lh, yhol)); n_ += 1
                val = tot / max(1, n_)
        else:
            val = None
        curva.append({"epoca": ep, "val": val, "seg": round(time.time() - t0, 1)})
        log(f"  [v3 {condicion} s{seed} {modo}] ep {ep}/{epocas}: "
            f"val={val if val is None else round(val, 4)} ({time.time()-t0:.0f}s)")
    suf = "pilot" if modo == "pilot" else "final"
    torch.save({"estado": red.state_dict(), "mu_a": mu_a, "sd_a": sd_a,
                "mu_p": mu_p, "sd_p": sd_p, "med_hold": med_hold,
                "con_pose": con_pose, "v3": True, "modo": modo, "epocas": epocas},
               RUNS / f"{suf}_{condicion}_{seed}_v3.pt")
    return {"condicion": condicion, "seed": seed, "modo": suf, "epocas": epocas,
            "params": n_par, "val_final": curva[-1]["val"], "segundos": round(time.time() - t0, 1),
            "curva": curva}

if __name__ == "__main__":
    args = sys.argv[1:]
    condicion, seed = (args[0], int(args[1])) if len(args) >= 2 else ("A", 0)
    modo = args[2] if len(args) > 2 else "final"
    epocas = int(args[3]) if len(args) > 3 else 12
    r = entrenar_v3(condicion, seed, epocas, modo)
    (BASE / f"curva_{condicion}_{seed}_{modo}_v3.json").write_text(
        json.dumps(r, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in r.items() if k != "curva"}))
