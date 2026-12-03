#!/usr/bin/env python3 -I
"""Fase 3a: construye el dataset de entrenamiento (rejilla de 24 posiciones por beat).

Por canción (37 con pose; UCS_000037/46/48 excluidas y documentadas en la auditoría):
  - audio: log-mel 80 + onset + rms @100 fps → remuestreado a la rejilla del chart
  - pose: cinemática 2D de pies/tobillos/talones/caderas/muñecas (posición,
    velocidad, rapidez, aceleración, confianza) @30 fps → remuestreada a la rejilla
  - por chart pump-single: etiquetas en la rejilla (tap/hold por panel + cola de
    hold), mapa beat→tiempo ADJUDICADO por audio (jsonl vs parser), nivel (meter)
Salida: work/piu_2026_12_03/dataset/<song>.npz (un archivo por canción)
"""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]  # raíz del repositorio
_spec = importlib.util.spec_from_file_location(
    "ssc_parser", str(Path(__file__).resolve().parent / "ssc_parser.py"))
ssc_parser = importlib.util.module_from_spec(_spec)
sys.modules["ssc_parser"] = ssc_parser
_spec.loader.exec_module(ssc_parser)
parse_ssc = ssc_parser.parse_ssc

RAW = Path(str(RAIZ / "work/piu_2026_12_03/raw"))
VIEJO = Path(str(RAIZ / "work/dataset2_2026-12-03/dataset"))
FEAT = Path(str(RAIZ / "work/piu_2026_12_03/features"))
SAL = Path(str(RAIZ / "work/piu_2026_12_03/dataset"))
SAL.mkdir(parents=True, exist_ok=True)
ADJ = pd.read_csv(Path(str(RAIZ / "work/piu_2026_12_03/auditoria/audit_timing_audio.csv")))

POS_POR_BEAT = 24  # 24 cubre exactamente 4/8/12/16/24avos; el resto cuantiza con <=10 ms
JUNTAS = [27, 28, 29, 30, 31, 32, 23, 24, 15, 16]  # tobillos, talones, pies, caderas, muñecas

def eventos_chart(song):
    out = {}
    for base in [RAW / song / "ssc/events", VIEJO / song / "eventos"]:
        if base.exists():
            for f in sorted(base.glob("*.jsonl")):
                if f.stem not in out:
                    out[f.stem] = [json.loads(l) for l in f.read_text(encoding="utf-8").splitlines() if l.strip()]
    return out

def manifest(song):
    for p in [RAW / song / "ssc/chart_manifest.json", VIEJO / song / "metadatos/chart_manifest.json"]:
        if p.exists():
            return json.loads(p.read_text(encoding="utf-8"))
    return {"charts": []}

def fuente_adjudicada(song, cid):
    """Qué mapa beat→tiempo gana por audio (veredicto de fase 1b)."""
    f = ADJ[(ADJ["song_id"] == song) & (ADJ["chart_id"] == cid)]
    if len(f) == 1:
        r = f.iloc[0]
        aj, ap = r["align_jsonl"], r["align_parser"]
        if pd.notna(aj) and (pd.isna(ap) or aj >= ap):
            return "jsonl"
        if pd.notna(ap):
            return "parser"
    return "jsonl"

def eventos(song, cid, fuente):
    """[(beat, tiempo, panel, tipo, beat_fin_hold)] — cabezas de nota solo."""
    if fuente == "parser":
        sp = sorted((RAW / song / "ssc/fuente").glob("*.ssc"))[0]
        ssc = parse_ssc(sp)
        cm = manifest(song)
        meta = next((c for c in cm.get("charts", []) if c["chart_id"] == cid), {})
        ch = next((c for c in ssc.charts if c.stepstype == "pump-single"
                   and c.difficulty == meta.get("difficulty")
                   and (c.meter or -1) == (meta.get("meter") or -1)), None)
        if ch is None:
            return []
        out = []
        for n in ch.notes():
            if n["type"] == "tap":
                out.append((n["beat"], n["second"], ssc_parser.PANELS_SINGLE.index(n["panel"]), "tap", None))
            elif n["type"] in ("hold", "roll"):
                out.append((n["beat"], n["second"], ssc_parser.PANELS_SINGLE.index(n["panel"]), "hold", None))
        return out
    ev = [e for e in eventos_chart(song).get(cid, [])
          if e["note_type"] in ("tap", "hold_start") and e.get("time_s") is not None]
    return [(e["beat"], e["time_s"], int(e["lane_index"]),
             "hold" if e["note_type"] == "hold_start" else "tap", e.get("hold_end_beat"))
            for e in ev]

def main():
    songs = sorted(d.name for d in RAW.iterdir() if d.name.startswith("UCS"))
    resumen = []
    for song in songs:
        npz_p = RAW / song / "coreo/aligned_training.npz"
        if not npz_p.exists():
            npz_p = VIEJO / song / "movimiento/aligned_training.npz"
        sm_p = RAW / song / "coreo/song_manifest.json"
        if not sm_p.exists():
            sm_p = VIEJO / song / "metadatos/song_manifest.json"
        if not npz_p.exists() or not sm_p.exists():
            resumen.append((song, "EXCLUIDA: sin pose o sin song_manifest (auditoría)"))
            continue
        sm = json.loads(sm_p.read_text(encoding="utf-8"))
        z = np.load(npz_p, allow_pickle=False)
        zf = np.load(FEAT / f"{song}_audio100.npz")
        dur = float(zf["dur"])
        # pose 2D y cinemática (NaN -> 0: articulaciones no detectadas; máscara aparte)
        p2d = np.nan_to_num(z["pose_2d_raw"], nan=0.0, posinf=0.0, neginf=0.0)
        conf = np.nan_to_num(z["confidence"], nan=0.0)
        mask = z["pose2d_valid_mask"]
        ts_pose = z["timestamps"].astype(np.float64)
        dt = np.gradient(ts_pose)
        vel = np.gradient(p2d, axis=0) / np.maximum(dt[:, None, None], 1e-6)
        acc = np.gradient(vel, axis=0) / np.maximum(dt[:, None, None], 1e-6)
        rapidez = np.linalg.norm(vel, axis=2)
        logmel, onset_a, rms_a = zf["logmel"], zf["onset"], zf["rms"]
        perc_on, perc_rm = zf["perc_onset"], zf["perc_rms"]
        fps_a = float(zf["fps"])
        cm = manifest(song)
        arrs = {"split": sm.get("split", ""), "split_group": sm.get("split_group", ""),
                "song_id": song, "fps_audio": np.float32(fps_a), "dur": np.float32(dur)}
        n_charts = 0
        for meta in cm.get("charts", []):
            cid = meta["chart_id"]
            if meta.get("stepstype") != "pump-single":
                continue
            fuente = fuente_adjudicada(song, cid)
            ev = eventos(song, cid, fuente)
            if not ev:
                continue
            beats = np.array([e[0] for e in ev])
            tiempos = np.array([e[1] for e in ev])
            b_min = float(np.floor(beats.min()))
            b_max = float(np.floor(beats.max())) + 1.0
            n_pos = int(round((b_max - b_min) * POS_POR_BEAT))
            grid_beats = b_min + np.arange(n_pos) / POS_POR_BEAT
            orden = np.argsort(beats)
            grid_t = np.interp(grid_beats, beats[orden], tiempos[orden]).astype(np.float32)
            dentro = grid_t <= (dur - 0.05)
            tap = np.zeros((n_pos, 5), dtype=np.float32)
            hold = np.zeros((n_pos, 5), dtype=np.float32)
            hold_fin = np.zeros((n_pos, 5), dtype=np.float32)
            for b, _t, lane, tipo, b_fin in ev:
                pos = int(round((b - b_min) * POS_POR_BEAT))
                if not (0 <= pos < n_pos) or not dentro[pos]:
                    continue
                (hold if tipo == "hold" else tap)[pos, lane] = 1.0
                if tipo == "hold" and b_fin:
                    pos_fin = int(round((float(b_fin) - b_min) * POS_POR_BEAT))
                    if 0 <= pos_fin < n_pos:
                        hold_fin[pos, lane] = pos_fin - pos  # duración en posiciones
            idx_a = np.clip(np.round(grid_t * fps_a).astype(int), 0, len(logmel) - 1)
            idx_p = np.clip(np.searchsorted(ts_pose, grid_t), 0, len(ts_pose) - 1)
            f_audio = np.concatenate([logmel[idx_a], onset_a[idx_a][:, None],
                                      rms_a[idx_a][:, None], perc_on[idx_a][:, None],
                                      perc_rm[idx_a][:, None]], axis=1).astype(np.float32)
            jj = np.array(JUNTAS)
            f_pose = np.nan_to_num(np.concatenate([
                p2d[idx_p][:, jj, :].reshape(len(idx_p), -1),
                vel[idx_p][:, jj, :].reshape(len(idx_p), -1),
                rapidez[idx_p][:, jj],
                acc[idx_p][:, jj, :].reshape(len(idx_p), -1),
                conf[idx_p][:, jj],
                mask[idx_p][:, None].astype(np.float32)], axis=1).astype(np.float32), nan=0.0)
            pre = "_".join(cid.split("_")[2:])  # S01_C001 → 01_C001
            arrs[f"{pre}__tap"] = tap
            arrs[f"{pre}__hold"] = hold
            arrs[f"{pre}__hold_fin"] = hold_fin
            arrs[f"{pre}__dentro"] = dentro
            arrs[f"{pre}__grid_beats"] = grid_beats.astype(np.float32)
            arrs[f"{pre}__grid_t"] = grid_t
            arrs[f"{pre}__f_audio"] = f_audio
            arrs[f"{pre}__f_pose"] = f_pose
            arrs[f"{pre}__nivel"] = np.float32(meta.get("meter") or 0)
            arrs[f"{pre}__fuente"] = fuente
            arrs[f"{pre}__dif"] = meta.get("difficulty", "")
            n_charts += 1
        if n_charts == 0:
            resumen.append((song, "EXCLUIDA: sin charts pump-single utilizables"))
            continue
        np.savez_compressed(SAL / f"{song}.npz", **arrs)
        resumen.append((song, f"ok: {n_charts} charts, split={sm.get('split')}"))
    for s, r in resumen:
        print(f"{s}: {r}")
    print(f"\nArchivos: {sum(1 for _, r in resumen if r.startswith('ok'))} / {len(resumen)}")

if __name__ == "__main__":
    main()
