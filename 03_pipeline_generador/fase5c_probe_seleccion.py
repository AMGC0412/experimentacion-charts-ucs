#!/usr/bin/env python3 -I
"""Fase 5c: probe dirigido — ¿dónde podría aportar la pose? SELECCIÓN, no timing.

En cada posición de nota GT (fila con >=1 nota), predecir desde una ventana
±12 posiciones (±0.5 beat):
  - paneles activos (multilabel 5)   -> exactitud de conjunto, top-1, acierto por panel
  - ¿acorde? (>=2 paneles)           -> F1 de acorde
  - ¿hold?                            -> exactitud de tipo
Condiciones: POSE (81), AUDIO (84), AMBAS. Entrena en train+validation (agrupado
por canción), evalúa en los mismos 4 songs de test del protocolo principal.
Si la pose predice paneles mejor que el audio => ahí aporta (el pie está sobre
el panel); si no => no hay señal de selección utilizable.
"""
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import pandas as pd

import sys
RAIZ = Path(__file__).resolve().parents[1]  # raíz del repositorio
sys.path.insert(0, str(Path(__file__).resolve().parent))
from fase3b_train import cargar_canciones  # noqa: E402

BASE = Path(str(RAIZ / "work/piu_2026_12_03"))
SAL = BASE / "probe_seleccion"
SAL.mkdir(exist_ok=True)
torch.set_num_threads(2)
W = 12  # ±12 posiciones (±0.5 beat)

def probe(dim_in):
    return nn.Sequential(
        nn.Conv1d(dim_in, 64, 5, padding=2), nn.GELU(),
        nn.Conv1d(64, 64, 5, padding=4, dilation=2), nn.GELU(),
        nn.AdaptiveMaxPool1d(1), nn.Flatten(),
        nn.Linear(64, 128), nn.GELU(), nn.Linear(128, 128), nn.GELU())

class Cabezas(nn.Module):
    def __init__(self, dim_in):
        super().__init__()
        self.tronco = probe(dim_in)
        self.pan = nn.Linear(128, 5)
        self.acorde = nn.Linear(128, 1)
        self.hold = nn.Linear(128, 1)

    def forward(self, x):
        z = self.tronco(x)
        return self.pan(z), self.acorde(z).squeeze(-1), self.hold(z).squeeze(-1)

def main():
    canciones = cargar_canciones()
    ejemplos = []  # (song, cid, pos, cond dims...) — se indexa por posición
    cache = {}
    for song, sp, chs in canciones:
        for cid, c in chs.items():
            fa, fp = c["f_audio"], c["f_pose"]
            tp = c["tap"] + c["hold"]
            filas = np.where(tp.sum(1) >= 1)[0]
            for p in filas:
                if p - W < 0 or p + W + 1 > len(fa) or not c["dentro"][p]:
                    continue
                key = (song, cid, p)
                cache[key] = {
                    "a": fa[p - W:p + W + 1], "p": fp[p - W:p + W + 1],
                    "pan": tp[p], "hold": float(c["hold"][p].max()),
                    "bucket": int(min(4, c["nivel"] // 5)), "nivel": c["nivel"], "dif": c["dif"],
                    "split": sp, "song": song,
                }
    tr = [k for k, v in cache.items() if v["split"] in ("train", "validation")]
    te = [k for k, v in cache.items() if v["split"] == "test"]
    print(f"ejemplos: {len(tr)} train / {len(te)} test")
    # normalización por condición (media/desv de train)
    mu_a = np.mean([cache[k]["a"] for k in tr[:300]], axis=(0, 1))
    sd_a = np.std([cache[k]["a"] for k in tr[:300]], axis=(0, 1)) + 1e-6
    mu_p = np.mean([cache[k]["p"] for k in tr[:300]], axis=(0, 1))
    sd_p = np.std([cache[k]["p"] for k in tr[:300]], axis=(0, 1)) + 1e-6

    def lote(keys, cond, entrenar):
        xa = np.stack([cache[k]["a"] for k in keys])
        xp = np.stack([cache[k]["p"] for k in keys])
        if cond == "POSE":
            x = (xp - mu_p) / sd_p
        elif cond == "AUDIO":
            x = (xa - mu_a) / sd_a
        else:
            x = np.concatenate([(xa - mu_a) / sd_a, (xp - mu_p) / sd_p], axis=2)
        # canal one-hot del nivel
        oh = np.zeros((len(keys), 2 * W + 1, 5), dtype=np.float32)
        for i, k in enumerate(keys):
            oh[i, :, cache[k]["bucket"]] = 1.0
        x = np.concatenate([x, oh], axis=2).astype(np.float32)
        pan = np.stack([cache[k]["pan"] for k in keys]).astype(np.float32)
        acorde = (pan.sum(1) >= 2).astype(np.float32)
        hold = np.array([cache[k]["hold"] for k in keys], dtype=np.float32)
        return (torch.tensor(x.transpose(0, 2, 1)), torch.tensor(pan),
                torch.tensor(acorde), torch.tensor(hold))

    res = []
    for cond, dim in [("POSE", 81 + 5), ("AUDIO", 84 + 5), ("AMBAS", 84 + 81 + 5)]:
        for seed in [0, 1, 2]:
            torch.manual_seed(seed); np.random.seed(seed)
            red = Cabezas(dim)
            opt = torch.optim.AdamW(red.parameters(), lr=2e-3, weight_decay=1e-4)
            n_ep = 12
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_ep)
            rng = np.random.default_rng(seed)
            for ep in range(n_ep):
                red.train()
                idx = rng.permutation(len(tr))
                for b0 in range(0, len(tr), 128):
                    ks = [tr[i] for i in idx[b0:b0 + 128]]
                    x, pan, ac, ho = lote(ks, cond, True)
                    lp, la, lh = red(x)
                    pw = torch.tensor([3.0] * 5)
                    l_pan = F.binary_cross_entropy_with_logits(lp, pan, pos_weight=pw).mean()
                    l_ac = F.binary_cross_entropy_with_logits(la, ac, pos_weight=torch.tensor(3.0))
                    l_ho = F.binary_cross_entropy_with_logits(lh, ho, pos_weight=torch.tensor(2.0))
                    perd = l_pan + 1.0 * l_ac + 0.5 * l_ho
                    opt.zero_grad(); perd.backward(); opt.step()
                sched.step()
            # evaluación en test
            red.eval()
            exactos = top1 = n_pan = aciertos_pan = 0
            ac_tp = ac_fp = ac_fn = 0
            hold_ok = hold_n = 0
            chord_rate = []
            with torch.no_grad():
                for b0 in range(0, len(te), 256):
                    ks = te[b0:b0 + 256]
                    x, pan, ac, ho = lote(ks, cond, False)
                    lp, la, lh = red(x)
                    pr_pan = (torch.sigmoid(lp) >= 0.5).float().numpy()
                    gt_pan = pan.numpy()
                    exactos += int((pr_pan == gt_pan).all(1).sum())
                    for i in range(len(ks)):
                        if pr_pan[i].sum() == 0:
                            pr_pan[i, int(np.argmax(torch.sigmoid(lp)[i].numpy()))] = 1.0
                    top1 += sum(1 for i in range(len(ks))
                                if pr_pan[i, gt_pan[i].astype(bool)].sum() > 0)
                    aciertos_pan += int((pr_pan * gt_pan).sum()); n_pan += int(gt_pan.sum())
                    pr_ac = (torch.sigmoid(la) >= 0.5).float().numpy()
                    gt_ac = ac.numpy()
                    ac_tp += int((pr_ac * gt_ac).sum()); ac_fp += int((pr_ac * (1 - gt_ac)).sum())
                    ac_fn += int(((1 - pr_ac) * gt_ac).sum())
                    chord_rate.append(pr_ac.mean())
                    pr_ho = (torch.sigmoid(lh) >= 0.5).float().numpy()
                    gt_ho = ho.numpy()
                    hold_ok += int((pr_ho == gt_ho).sum()); hold_n += len(ks)
            prec = ac_tp / max(1, ac_tp + ac_fp); rec = ac_tp / max(1, ac_tp + ac_fn)
            res.append({"cond": cond, "seed": seed,
                        "panel_exacto": exactos / len(te), "panel_top1": top1 / len(te),
                        "panel_por_evento": aciertos_pan / max(1, n_pan),
                        "acorde_f1": 2 * prec * rec / max(1e-9, prec + rec),
                        "acorde_rate_pred": float(np.mean(chord_rate)),
                        "hold_acc": hold_ok / hold_n})
            print(res[-1])
    df = pd.DataFrame(res)
    df.to_csv(SAL / "probe_seleccion.csv", index=False)
    agg = df.groupby("cond")[["panel_exacto", "panel_top1", "panel_por_evento",
                             "acorde_f1", "acorde_rate_pred", "hold_acc"]].mean().round(3)
    gt_chord = float(np.mean([(cache[k]["pan"].sum() >= 2) for k in te]))
    gt_hold = float(np.mean([cache[k]["hold"] > 0 for k in te]))
    # mayoría de panel (línea base)
    from collections import Counter
    cnt = Counter()
    for k in tr:
        for i in range(5):
            if cache[k]["pan"][i] > 0:
                cnt[i] += 1
    tot = sum(cnt.values())
    may = cnt.most_common(1)[0]
    print("\n=== PROBE DE SELECCIÓN (test, 3 semillas) ===")
    print(agg)
    print(f"GT: acordes {gt_chord:.3f} | hold {gt_hold:.3f} | panel mayoría {may[1]/tot:.3f}")
    (SAL / "resumen_probe.json").write_text(json.dumps({
        "resultados": json.loads(agg.reset_index().to_json(orient="records")),
        "gt": {"acordes": gt_chord, "hold": gt_hold,
               "panel_mayoria_p": may[1] / tot}}, indent=1), encoding="utf-8")

if __name__ == "__main__":
    main()
