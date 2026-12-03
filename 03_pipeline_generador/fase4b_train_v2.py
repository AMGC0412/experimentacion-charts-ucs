#!/usr/bin/env python3 -I
"""Fase 4b: entrenador v2 (correcciones basadas en el diagnóstico 4a).

Cambios frente a v1 (todas documentadas en registro_experimentos.md):
  1. BUG v1 corregido: la pérdida aplicaba sigmoid dos veces (BCEWithLogitsLoss
     sobre probabilidades) -> gradientes amortiguados. v2 devuelve logits.
  2. Presupuesto fijo de épocas (E*) en vez de parada temprana sobre 1 canción
     de validación (B/C/E paraban en épocas 1-4: comparación inválida).
  3. Validación interna estable: 5 canciones de train (agrupadas por canción)
     para elegir E* en el piloto.
  4. Tercera conv dilatada (contexto ~6 beats) + embedding de nivel (5 cubos).
  5. Muestreo balanceado por nivel + pérdida balanceada por ventana (la densidad
     de un chart depende del nivel; un pos_weight global de 60 mezclaba niveles).
  6. Canales percusivos HPSS (84 dimensiones de audio).
  7. Paneles/holds con pos_weight 3 (los acordes predichos eran ~0).

Modos:
  pilot: entrena en train menos val_int, curva de val por época (elegir E*)
  final E*: entrena en TODO train+val durante E* épocas fijas
"""
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

RAIZ = Path(__file__).resolve().parents[1]  # raíz del repositorio
sys.path.insert(0, str(Path(__file__).resolve().parent))
from fase3b_train import (cargar_canciones, ventanas, espejo_pose, ESPEJO_PANEL,  # noqa: E402
                          WIN, STRIDE_TRAIN, D_POSE)

BASE = Path(str(RAIZ / "work/piu_2026_12_03"))
DATA = BASE / "dataset"
RUNS = BASE / "runs"
RUNS.mkdir(parents=True, exist_ok=True)
torch.set_num_threads(2)

# validación interna: 5 canciones de train (determinista, agrupada por canción)
def val_interna(canciones):
    trains = sorted(s for s, sp, _ in canciones if sp == "train")
    idx = [3, 9, 16, 23, 29]
    return set(trains[i] for i in idx if i < len(trains))

class Red2(nn.Module):
    def __init__(self, con_pose, dim_audio=84, dim_pose=81):
        super().__init__()
        self.con_pose = con_pose
        self.audio = nn.Sequential(
            nn.Conv1d(dim_audio, 48, 7, padding=3), nn.GELU(),
            nn.Conv1d(48, 48, 7, padding=12, dilation=4), nn.GELU(),
            nn.Conv1d(48, 48, 7, padding=48, dilation=16), nn.GELU())
        self.pose = nn.Sequential(nn.Conv1d(dim_pose, 32, 5, padding=2), nn.GELU()) if con_pose else None
        self.emb = nn.Embedding(5, 8)
        d_in = 48 + (32 if con_pose else 0) + 8
        self.gru = nn.GRU(d_in, 48, batch_first=True, bidirectional=True)
        self.cabeza = nn.Sequential(nn.Conv1d(96, 48, 1), nn.GELU())
        self.colocacion = nn.Conv1d(48, 1, 1)
        self.paneles = nn.Conv1d(48, 5, 1)
        self.holds = nn.Conv1d(48, 5, 1)

    def forward(self, xa, xp, nivel, usar_pose=True):
        # xa (B,T,84) xp (B,T,81) nivel (B,) -> LOGITS (v1 devolvía probs: bug)
        h = self.audio(xa.transpose(1, 2))
        partes = [h]
        if self.con_pose:
            xpi = xp if usar_pose else torch.zeros_like(xp)
            partes.append(self.pose(xpi.transpose(1, 2)))
        bucket = torch.clamp((nivel / 5.0).long(), 0, 4)
        e = self.emb(bucket).view(-1, 8, 1).expand(-1, 8, h.shape[2])  # (B,8,T)
        partes.append(e)
        z = torch.cat(partes, 1)
        g, _ = self.gru(z.transpose(1, 2))
        c = self.cabeza(g.transpose(1, 2))
        return (self.colocacion(c).squeeze(1), self.paneles(c), self.holds(c))

def lote_v2(mapa, idxs, espejo_p=0.5):
    xa, xp, ypan, yhol, niv = [], [], [], [], []
    for k in idxs:
        song, cid, ini = k
        c = mapa[(song, cid)]
        a = c["f_audio"][ini:ini + WIN]
        p = c["f_pose"][ini:ini + WIN]
        t = c["tap"][ini:ini + WIN]
        h = c["hold"][ini:ini + WIN]
        if np.random.rand() < espejo_p:
            p = espejo_pose(p)
            t = t[:, ESPEJO_PANEL]
            h = h[:, ESPEJO_PANEL]
        xa.append(a); xp.append(p); ypan.append(t + h); yhol.append(h)
        niv.append(c["nivel"])
    yc = np.array(ypan).max(-1)  # colocación: cualquier nota
    return (torch.tensor(np.array(xa)), torch.tensor(np.array(xp)),
            torch.tensor(yc, dtype=torch.float32),
            torch.tensor(np.array(ypan), dtype=torch.float32),
            torch.tensor(np.array(yhol), dtype=torch.float32),
            torch.tensor(np.array(niv), dtype=torch.float32))

def perdida_v2(logit_c, yc, logit_p, ypan, logit_h, yhol):
    """Colocación balanceada por ventana; paneles/holds con pos_weight 3."""
    bce_sin_red = F.binary_cross_entropy_with_logits
    B = logit_c.shape[0]
    perd_col = 0.0
    for b in range(B):
        n_pos = float((yc[b] > 0).sum())
        n_neg = float((yc[b] <= 0).sum())
        w_pos = float(np.clip(n_neg / max(1.0, n_pos), 5.0, 200.0))
        w = torch.where(yc[b] > 0, torch.tensor(w_pos), torch.tensor(1.0))
        perd_col = perd_col + (bce_sin_red(logit_c[b], yc[b], reduction="none") * w).mean()
    perd_col = perd_col / B
    sel = yc > 0
    pw = torch.tensor([3.0] * 5)
    perd_pan = bce_sin_red(logit_p.transpose(1, 2)[sel], ypan[sel],
                           pos_weight=pw).mean() if sel.any() else logit_c.sum() * 0
    perd_hol = bce_sin_red(logit_h.transpose(1, 2)[sel], yhol[sel],
                           pos_weight=pw).mean() if sel.any() else logit_c.sum() * 0
    return perd_col + 0.5 * perd_pan + 0.25 * perd_hol

def preparar(condicion, seed, excluir_val_int=False):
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
    # estadísticas SOLO de train (todas las canciones train, incl. val_int si es final)
    fuentes_stats = [k for k in tr] + ([k for k in va] if excluir_val_int else [])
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

def entrenar_v2(condicion, seed, epocas, modo="final", log=print):
    excluir = modo == "pilot"
    canciones, mapa, tr, va, (mu_a, sd_a, mu_p, sd_p), med_hold = preparar(condicion, seed, excluir_val_int=excluir)
    con_pose = condicion in ("B", "C", "D", "E")
    red = Red2(con_pose)
    n_par = sum(p.numel() for p in red.parameters())
    opt = torch.optim.AdamW(red.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epocas)
    rng = np.random.default_rng(seed)
    # muestreo balanceado por nivel
    por_bucket = defaultdict(list)
    for k in tr:
        c = mapa[(k[0], k[1])]
        por_bucket[int(min(4, c["nivel"] // 5))].append(k)
    TAM = 3000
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
        log(f"  [v2 {condicion} s{seed} {modo}] ep {ep}/{epocas}: val={val if val is None else round(val, 4)} ({time.time()-t0:.0f}s)")
    suf = "pilot" if modo == "pilot" else "final"
    torch.save({"estado": red.state_dict(), "mu_a": mu_a, "sd_a": sd_a,
                "mu_p": mu_p, "sd_p": sd_p, "med_hold": med_hold,
                "con_pose": con_pose, "v2": True, "modo": modo, "epocas": epocas},
               RUNS / f"{suf}_{condicion}_{seed}_v2.pt")
    return {"condicion": condicion, "seed": seed, "modo": suf, "epocas": epocas,
            "params": n_par, "val_final": curva[-1]["val"], "segundos": round(time.time() - t0, 1),
            "curva": curva}

if __name__ == "__main__":
    args = sys.argv[1:]
    condicion, seed = (args[0], int(args[1])) if len(args) >= 2 else ("A", 0)
    modo = args[2] if len(args) > 2 else "final"
    epocas = int(args[3]) if len(args) > 3 else 12
    r = entrenar_v2(condicion, seed, epocas, modo)
    (BASE / f"curva_{condicion}_{seed}_{modo}_v2.json").write_text(
        json.dumps(r, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in r.items() if k != "curva"}))
