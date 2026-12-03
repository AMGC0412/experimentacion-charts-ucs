#!/usr/bin/env python3 -I
"""Fase 3b: entrenamiento y comparación A/B/C/D/E + línea base simple.

Condiciones (mismo split, decodificador, presupuesto y semillas):
  A  audio                       B  audio + pose propia
  C  audio + pose AJENA (control) D  solo pose (diagnóstico; audio a cero)
  E  audio + pose con pose-dropout al entrenar; se GENERA sin pose
Línea base simple: umbral de envolvente de onset con densidad ajustada por nivel
(sin aprendizaje de paneles: rotación de paneles).

Modelo: 2×Conv1d audio + Conv1d pose + BiGRU + cabezas (colocación, paneles, holds).
Rejilla 24 pos/beat; ventanas 8 beats (stride 4 al entrenar; 4 con promedio al inferir).
Aumentación de espejo L/R (paneles + pose juntos), p=0.5.
Normalización: estadísticas SOLO de train. Validación: canción oficial (split=validation).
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

RAIZ = Path(__file__).resolve().parents[1]  # raíz del repositorio
BASE = Path(str(RAIZ / "work/piu_2026_12_03"))
DATA = BASE / "dataset"
SAL = BASE / "runs"
SAL.mkdir(parents=True, exist_ok=True)
REG = BASE / "registro_experimentos.csv"

WIN = 192          # 8 beats * 24 pos
STRIDE_TRAIN = 96  # 4 beats
POS_POR_BEAT = 24
D_AUDIO, D_POSE = 82, 81
ESPEJO_JOINTS = [1, 0, 3, 2, 5, 4, 7, 6, 9, 8]     # L<->R (orden del dataset)
# disposicion de f_pose: pos[0:20] vel[20:40] rapidez[40:50] acc[50:70] conf[70:80] det[80]
IDX_X_POS = [2 * j for j in range(10)]
IDX_X_VEL = [20 + 2 * j for j in range(10)]
IDX_X_ACC = [50 + 2 * j for j in range(10)]
ESPEJO_PANEL = [1, 0, 2, 4, 3]  # UL<->UR, C, DL<->DR
torch.set_num_threads(2)

def espejo_pose(f):
    """Espejo L/R: x -> 1-x en posición, -vx/-ax en velocidad/aceleración, juntas L<->R."""
    f = f.copy()
    f[:, IDX_X_POS] = 1.0 - f[:, IDX_X_POS]
    f[:, IDX_X_VEL] = -f[:, IDX_X_VEL]
    f[:, IDX_X_ACC] = -f[:, IDX_X_ACC]
    orden = []
    for base, paso in [(0, 2), (20, 2), (40, 1), (50, 2), (70, 1)]:
        for j in ESPEJO_JOINTS:
            orden.extend(range(base + paso * j, base + paso * j + paso))
    orden.append(80)  # canal de detección (invariante)
    return f[:, orden]

ESPEJO_PANEL = [1, 0, 2, 4, 3]  # UL<->UR, C, DL<->DR

class Red(nn.Module):
    def __init__(self, con_pose: bool, dim_audio=D_AUDIO, dim_pose=D_POSE):
        super().__init__()
        self.con_pose = con_pose
        self.audio = nn.Sequential(
            nn.Conv1d(dim_audio, 48, 7, padding=3), nn.GELU(),
            nn.Conv1d(48, 48, 7, padding=12, dilation=4), nn.GELU())
        self.pose = nn.Sequential(
            nn.Conv1d(dim_pose, 32, 5, padding=2), nn.GELU()) if con_pose else None
        d_in = 48 + (32 if con_pose else 0) + 1
        self.gru = nn.GRU(d_in, 48, batch_first=True, bidirectional=True)
        self.cabeza = nn.Sequential(nn.Conv1d(96, 48, 1), nn.GELU())
        self.colocacion = nn.Conv1d(48, 1, 1)
        self.paneles = nn.Conv1d(48, 5, 1)
        self.holds = nn.Conv1d(48, 5, 1)

    def forward(self, xa, xp, nivel, usar_pose=True):
        # xa (B,T,82) xp (B,T,81) nivel (B,)
        h = self.audio(xa.transpose(1, 2))
        if self.con_pose:
            xpi = xp if usar_pose else torch.zeros_like(xp)
            hp = self.pose(xpi.transpose(1, 2))
            z = torch.cat([h, hp], 1)
        else:
            z = h
        niv = nivel.view(-1, 1, 1).expand(-1, 1, z.shape[2])
        z = torch.cat([z, niv], 1)
        g, _ = self.gru(z.transpose(1, 2))
        c = self.cabeza(g.transpose(1, 2))
        return (torch.sigmoid(self.colocacion(c)).squeeze(1),
                torch.sigmoid(self.paneles(c)),
                torch.sigmoid(self.holds(c)))

def cargar_canciones():
    """[(song, split, charts: dict cid->arrays)]"""
    out = []
    for f in sorted(DATA.glob("*.npz")):
        z = np.load(f, allow_pickle=False)
        song, split = str(z["song_id"]), str(z["split"])
        charts = {}
        for k in z.files:
            if k.endswith("__nivel"):
                pre = k[:-7]
                charts[f"{song}_{pre}"] = {
                    "nivel": float(z[k]), "dif": str(z[f"{pre}__dif"]),
                    "tap": z[f"{pre}__tap"].astype(np.float32),
                    "hold": z[f"{pre}__hold"].astype(np.float32),
                    "hold_fin": z[f"{pre}__hold_fin"].astype(np.float32),
                    "dentro": z[f"{pre}__dentro"],
                    "grid_t": z[f"{pre}__grid_t"],
                    "grid_beats": z[f"{pre}__grid_beats"],
                    "f_audio": z[f"{pre}__f_audio"].astype(np.float32),
                    "f_pose": z[f"{pre}__f_pose"].astype(np.float32)}
        out.append((song, split, charts))
    return out

def ventanas(canciones, split, con_dentro=True):
    """Ventanas de entrenamiento: (song, cid, ini, espejo aplicado después)."""
    ws = []
    for song, sp, charts in canciones:
        if sp != split:
            continue
        for cid, c in charts.items():
            n = c["f_audio"].shape[0]
            if n < WIN:
                continue
            for ini in range(0, n - WIN + 1, STRIDE_TRAIN):
                if (c["dentro"][ini:ini + WIN]).mean() > 0.9:
                    ws.append((song, cid, ini))
    return ws

def lote(canciones, por_song, idxs, espejo_p=0.5):
    mapa = {(s, cid): c for s, _sp, chs in canciones for cid, c in chs.items()}
    xa, xp, y_col, y_pan, y_hol, niv = [], [], [], [], [], []
    for k in idxs:
        song, cid, ini = por_song[k]
        c = mapa[(song, cid)]
        a = c["f_audio"][ini:ini + WIN]
        p = c["f_pose"][ini:ini + WIN]
        t = c["tap"][ini:ini + WIN]
        h = c["hold"][ini:ini + WIN]
        if np.random.rand() < espejo_p:
            p = espejo_pose(p)
            t = t[:, ESPEJO_PANEL]
            h = h[:, ESPEJO_PANEL]
        xa.append(a); xp.append(p); y_pan.append(t + h)
        y_hol.append(h); niv.append(c["nivel"])
    yc = np.array(y_pan).max(-1)  # colocación: cualquier nota (B,T)
    return (torch.tensor(np.array(xa)), torch.tensor(np.array(xp)),
            torch.tensor(yc, dtype=torch.float32),
            torch.tensor(np.array(y_pan), dtype=torch.float32),
            torch.tensor(np.array(y_hol), dtype=torch.float32),
            torch.tensor(np.array(niv), dtype=torch.float32))

def entrenar(condicion, seed, epocas_max=20, paciencia=5, log=print):
    torch.manual_seed(seed); np.random.seed(seed)
    canciones = cargar_canciones()
    tr = ventanas(canciones, "train")
    va = ventanas(canciones, "validation")
    canciones_por_id = {s: chs for s, _sp, chs in canciones}
    # estadísticas de normalización SOLO con train
    mu_a = np.concatenate([canciones_por_id[s][cid]["f_audio"] for s, cid, _ in tr[:400]]).mean(0)
    sd_a = np.concatenate([canciones_por_id[s][cid]["f_audio"] for s, cid, _ in tr[:400]]).std(0) + 1e-6
    mu_p = np.concatenate([canciones_por_id[s][cid]["f_pose"] for s, cid, _ in tr[:400]]).mean(0)
    sd_p = np.concatenate([canciones_por_id[s][cid]["f_pose"] for s, cid, _ in tr[:400]]).std(0) + 1e-6
    # mediana de duración de holds por nivel (para generación)
    hold_len = defaultdict(list)
    for s, cid, _ in tr:
        c = canciones_por_id[s][cid]
        hh = c["hold_fin"] > 0
        if hh.any():
            hold_len[int(min(4, c["nivel"] // 5))].extend(c["hold_fin"][hh].tolist())
    med_hold = {k: float(np.median(v)) for k, v in hold_len.items()}
    # modelo por condición
    con_pose = condicion in ("B", "C", "D", "E")
    red = Red(con_pose)
    n_par = sum(p.numel() for p in red.parameters())
    opt = torch.optim.AdamW(red.parameters(), lr=2e-3, weight_decay=1e-4)
    pos_peso = 60.0
    bce = nn.BCEWithLogitsLoss(reduction="none")
    mejor, pac, mejor_ep = math.inf, 0, 0
    t0 = time.time()
    rng = np.random.default_rng(seed)
    for ep in range(1, epocas_max + 1):
        red.train()
        orden = rng.permutation(len(tr))
        n = min(2400, len(tr))
        for b0 in range(0, n, 32):
            idxs = [int(i) for i in orden[b0:b0 + 32]]
            xa, xp, yc, yp, yh, nv = lote(canciones, tr, idxs)
            xa = (xa - torch.tensor(mu_a)) / torch.tensor(sd_a)
            xp = (xp - torch.tensor(mu_p)) / torch.tensor(sd_p)
            if condicion == "D":
                xa = torch.zeros_like(xa)
            usar_pose = True
            if condicion == "E" and np.random.rand() < 0.5:
                usar_pose = False
            pc, pp, ph = red(xa, xp, nv, usar_pose)
            pp, ph = pp.transpose(1, 2), ph.transpose(1, 2)
            con_nota = (yc > 0).float()
            w = con_nota * (pos_peso - 1) + 1
            perd_col = (bce(pc, yc) * w).mean()
            sel = con_nota > 0
            perd_pan = bce(pp[sel], yp[sel]).mean() if sel.any() else torch.tensor(0.0)
            perd_hol = bce(ph[sel], yh[sel]).mean() if sel.any() else torch.tensor(0.0)
            perdida = perd_col + 0.5 * perd_pan + 0.25 * perd_hol
            opt.zero_grad(); perdida.backward(); opt.step()
        # validación (canción oficial) — sin aumentación
        red.eval()
        with torch.no_grad():
            tot, n_ = 0.0, 0
            for b0 in range(0, len(va), 32):
                idxs = list(range(b0, min(b0 + 32, len(va))))
                xa, xp, yc, yp, yh, nv = lote(canciones, va, idxs, espejo_p=0.0)
                xa = (xa - torch.tensor(mu_a)) / torch.tensor(sd_a)
                xp = (xp - torch.tensor(mu_p)) / torch.tensor(sd_p)
                if condicion == "D":
                    xa = torch.zeros_like(xa)
                pc, pp, ph = red(xa, xp, nv, True)
                w = (yc > 0).float() * (pos_peso - 1) + 1
                tot += float((bce(pc, yc) * w).mean()); n_ += 1
            val = tot / max(1, n_)
        if val < mejor - 1e-4:
            mejor, pac = val, 0
            torch.save({"estado": red.state_dict(), "mu_a": mu_a, "sd_a": sd_a,
                        "mu_p": mu_p, "sd_p": sd_p, "med_hold": med_hold,
                        "con_pose": con_pose}, SAL / f"mejor_{condicion}_{seed}.pt")
            mejor_ep = ep
        else:
            pac += 1
            if pac >= paciencia:
                break
        log(f"  [{condicion} s{seed}] ep {ep}: val={val:.4f} (mejor {mejor:.4f} ep{mejor_ep}) {time.time()-t0:.0f}s")
    return {"condicion": condicion, "seed": seed, "params": n_par, "mejor_val": mejor,
            "mejor_ep": mejor_ep, "epocas": ep, "segundos": round(time.time() - t0)}

if __name__ == "__main__":
    args = sys.argv[1:]
    condicion, seed = (args[0], int(args[1])) if len(args) >= 2 else ("A", 0)
    r = entrenar(condicion, seed)
    print(json.dumps(r))
    with open(REG, "a") as f:
        f.write(",".join(str(r[k]) for k in
                ["condicion", "seed", "params", "mejor_val", "mejor_ep", "epocas", "segundos"]) + "\n")
