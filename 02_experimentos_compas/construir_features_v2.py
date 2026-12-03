#!/usr/bin/env python3 -I
"""Features v2 para el presupuesto de densidad y estructura, aplicando el arsenal técnico:

  - bandas pseudo-stems (estrategia Demucs/smlab: separar graves/medios/agudos del log-mel 80)
  - estadísticas de onset y de picos (librosa/madmom)
  - alineación a beats y downbeats (BeatNet/madmom: energía on-beat vs off-beat, énfasis de downbeat)
  - autosemejanza estructural SSM (Paulus et al.: similitud por retardos, novedad, repetitividad)
  - secciones estructurales del análisis musical (librosa aglomerativo) y contexto temporal (DDC/smlab)

Salida: dataset_compas_v2.parquet (filas = chart x compás, unidas a la tabla v1 por
song_id + chart_id + medida).
"""
import json
import numpy as np
import pandas as pd
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]  # raíz del repositorio
BASE = Path(str(RAIZ / "work/dataset2_2026-12-03"))
DATOS = BASE / "dataset"
V1 = BASE / "dataset_compas.parquet"
SALIDA = BASE / "dataset_compas_v2.parquet"

# 6 bandas del log-mel 80: bajo (~0-250 Hz), graves, medios (voz), medios-altos, agudos (percusión), brillo
BANDAS = [(0, 8), (8, 16), (16, 40), (40, 56), (56, 72), (72, 80)]
NOMBRES_BANDAS = ["bajo", "graves", "medios", "mediosaltos", "agudos", "brillo"]

def ventana(ts, t0, t1):
    return (ts >= t0) & (ts < t1)

def cos(u, v):
    nu, nv = np.linalg.norm(u), np.linalg.norm(v)
    return float(np.dot(u, v) / (nu * nv)) if nu > 0 and nv > 0 else 0.0

def procesar_cancion(song_dir: Path):
    sid = song_dir.name
    cman = json.loads((song_dir / "metadatos/chart_manifest.json").read_text(encoding="utf-8"))
    ma = json.loads((song_dir / "audio/music_analysis.json").read_text(encoding="utf-8"))
    npz = np.load(song_dir / "movimiento/aligned_training.npz", allow_pickle=False)
    ts = npz["timestamps"].astype(np.float64)
    logmel = npz["audio_logmel"].astype(np.float64)
    onset = npz["audio_onset_strength"].astype(np.float64)
    rms = npz["audio_rms"].astype(np.float64)
    beats = np.array(ma.get("beats_seconds", []), dtype=float)
    downbeats = np.array(ma.get("downbeats_seconds", []), dtype=float)
    secciones = ma.get("sections", []) or []
    tempo = float(ma.get("tempo_bpm", 0.0) or 0.0)

    # intervalo de cada sección (s) y confianza
    sec_intervalos = [(s.get("start_s"), s.get("end_s"), s.get("confidence", 0.0), s.get("label", ""))
                      for s in secciones if s.get("end_s", 0) > s.get("start_s", 0)]

    filas = []
    for c in cman["charts"]:
        cid = c["chart_id"]
        if c.get("stepstype") != "pump-single":
            continue
        ev = [json.loads(l) for l in (song_dir / f"eventos/{cid}.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        ev = [e for e in ev if e.get("within_audio", True)]
        if len(ev) < 20:
            continue
        beats_chart = np.array([e["beat"] for e in ev])
        tiempos = np.array([e["time_s"] for e in ev])
        m_min = int(np.floor(beats_chart.min() / 4))
        m_max = int(np.floor(beats_chart.max() / 4))

        # descriptores base por compás
        descs = {}
        for m in range(m_min, m_max + 1):
            t0 = float(np.interp(4 * m, beats_chart, tiempos))
            t1 = float(np.interp(4 * (m + 1), beats_chart, tiempos))
            if t1 - t0 < 0.05:
                t1 = t0 + 0.05
            w = ventana(ts, t0, t1)
            if w.sum() < 3:
                descs[m] = None
                continue
            lm = logmel[w]
            on = onset[w]
            rm = rms[w]
            d = {}
            # bandas pseudo-stems
            bandas = [float(np.mean(lm[:, a:b])) for a, b in BANDAS]
            for i, nb in enumerate(NOMBRES_BANDAS):
                d[f"v2_banda_{nb}"] = bandas[i]
            d["v2_percusivo"] = np.mean([bandas[0], bandas[4], bandas[5]]) - np.mean([bandas[2], bandas[3]])
            # onsets y rms
            d["v2_onset_media"] = float(np.mean(on))
            d["v2_onset_max"] = float(np.max(on))
            d["v2_onset_std"] = float(np.std(on))
            d["v2_onset_p90"] = float(np.percentile(on, 90))
            umbral = np.mean(on) + 2 * (np.std(on) + 1e-9)
            dur = max(1e-9, t1 - t0)
            d["v2_onset_picos_s"] = float(np.sum(on > umbral) / dur)
            d["v2_rms_media"] = float(np.mean(rm))
            d["v2_rms_max"] = float(np.max(rm))
            # alineación a beats (ventana +-2 frames ~ 67 ms)
            beb = [b for b in beats if t0 <= b < t1]
            dib = [b for b in downbeats if t0 <= b < t1]
            d["v2_n_beats"] = float(len(beb))
            d["v2_n_downbeats"] = float(len(dib))
            cerca_beat = np.zeros_like(on, dtype=bool)
            for b in beb:
                cerca_beat |= np.abs(ts[w] - b) <= (2 / 30.0)
            e_beat = float(np.mean(on[cerca_beat])) if cerca_beat.any() else 0.0
            e_total = float(np.mean(on)) + 1e-9
            d["v2_onbeat_ratio"] = e_beat / e_total
            cerca_down = np.zeros_like(on, dtype=bool)
            for b in dib:
                cerca_down |= np.abs(ts[w] - b) <= (2 / 30.0)
            d["v2_downbeat_enfasis"] = (float(np.mean(on[cerca_down])) / e_total) if cerca_down.any() else 0.0
            # sección estructural (midpoint del compás)
            tm = 0.5 * (t0 + t1)
            idx = None
            for i, (s0, s1, conf, _lbl) in enumerate(sec_intervalos):
                if s0 <= tm < s1:
                    idx = i
                    d["v2_seccion_conf"] = conf
                    d["v2_pos_en_seccion"] = (tm - s0) / max(1e-9, s1 - s0)
                    break
            if idx is None:
                d["v2_seccion_conf"] = 0.0
                d["v2_pos_en_seccion"] = 0.5
                idx = len(sec_intervalos) - 1 if sec_intervalos else 0
            d["v2_seccion_idx"] = idx / max(1, len(sec_intervalos) - 1) if sec_intervalos else 0.0
            d["v2_seccion_cambio"] = 1.0 if idx > 0 and (idx != getattr(procesar_cancion, "_prev_sec", -1)) else 0.0
            # duración del compás y covariadas
            d["v2_dur_compas_s"] = dur
            d["v2_bpm"] = tempo
            d["v2_pos_song"] = (m - m_min) / max(1, m_max - m_min)
            descs[m] = d

        # rasgos que dependen de la historia y del contexto (SSM, deltas, secciones, vecinos)
        prev_sec = -1
        for m in range(m_min, m_max + 1):
            d = descs[m]
            if d is None:
                continue
            vec_fn = lambda dd: (np.array([dd[f"v2_banda_{nb}"] for nb in NOMBRES_BANDAS] +
                                          [dd["v2_onset_media"], dd["v2_rms_media"]]))
            # SSM (Paulus): similitudes por retardo, novedad, repetitividad
            previas = [m - k for k in (1, 2, 4, 8) if m - k >= m_min and descs.get(m - k)]
            for k, lag in ((1, "m1"), (2, "m2"), (4, "m4"), (8, "m8")):
                if m - k >= m_min and descs.get(m - k):
                    d[f"v2_ssm_{lag}"] = cos(vec_fn(d), vec_fn(descs[m - k]))
                else:
                    d[f"v2_ssm_{lag}"] = 0.0
            sim4 = [cos(vec_fn(d), vec_fn(descs[q])) for q in range(max(m_min, m - 4), m) if descs.get(q)]
            todas = [cos(vec_fn(d), vec_fn(descs[q])) for q in range(m_min, m) if descs.get(q)]
            d["v2_ssm_novedad"] = 1.0 - (max(sim4) if sim4 else 0.0)
            d["v2_ssm_repetitividad"] = float(np.mean(todas)) if todas else 0.0
            d["v2_ssm_recencia"] = float(np.mean(sim4)) if sim4 else 0.0
            # deltas y contexto (DDC/smlab)
            if descs.get(m - 1):
                a = descs[m - 1]
                d["v2_onset_delta"] = d["v2_onset_media"] - a["v2_onset_media"]
                d["v2_rms_delta"] = d["v2_rms_media"] - a["v2_rms_media"]
                d["v2_percusivo_delta"] = d["v2_percusivo"] - a["v2_percusivo"]
                d["v2_prev_onset"] = a["v2_onset_media"]
                d["v2_prev_rms"] = a["v2_rms_media"]
            else:
                for k in ["v2_onset_delta", "v2_rms_delta", "v2_percusivo_delta", "v2_prev_onset", "v2_prev_rms"]:
                    d[k] = 0.0
            nxt = descs.get(m + 1)
            if nxt:
                d["v2_next_onset"] = nxt["v2_onset_media"]
                d["v2_next_rms"] = nxt["v2_rms_media"]
            else:
                d["v2_next_onset"] = d["v2_onset_media"]
                d["v2_next_rms"] = d["v2_rms_media"]
            # cambio de sección correcto por fila
            d["v2_seccion_cambio"] = 1.0 if (d["v2_seccion_idx"] != prev_sec / max(1, len(sec_intervalos) - 1) and m > m_min) else 0.0
            prev_sec = d["v2_seccion_idx"] * max(1, len(sec_intervalos) - 1)
            d["medida"] = m
            d["song_id"] = sid
            d["chart_id"] = cid
            d["nivel"] = float(c.get("meter", 0))
            filas.append(d)
    return filas

def main():
    todas = []
    for sd in sorted(DATOS.iterdir()):
        if (sd / "metadatos/chart_manifest.json").exists():
            todas.extend(procesar_cancion(sd))
    df2 = pd.DataFrame(todas)
    v1 = pd.read_parquet(V1)
    cols_v2 = [c for c in df2.columns if c.startswith("v2_")]
    claves = ["song_id", "chart_id", "medida"]
    merged = v1.merge(df2[claves + cols_v2], on=claves, how="inner")
    merged.to_parquet(SALIDA, index=False)
    print(f"v2: {len(df2)} filas; unidas: {len(merged)} (v1 tenia {len(v1)})")
    print(f"columnas v2: {len(cols_v2)}")
    faltan = merged[cols_v2].isna().sum().sum()
    print(f"NaN en v2: {faltan}")

if __name__ == "__main__":
    main()
