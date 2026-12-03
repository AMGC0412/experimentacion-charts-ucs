#!/usr/bin/env python3 -I
"""Extrae características de audio a 10 ms desde los mp3 fuente (para el modelo y la
verificación de sincronía). Una pasada por canción; caché en features/<song>_audio100.npz.

Resolución: sr 22050 mono, n_fft 1024 (~46 ms), hop 220 (~9.98 ms => ~100 fps),
más gruesa que la de evaluación ±20-25 ms pero suficiente para la red; la
evaluación usa los tiempos de los eventos, no la rejilla.
"""
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parents[1]  # raíz del repositorio
RAW = Path(str(RAIZ / "work/piu_2026_12_03/raw"))
SAL = Path(str(RAIZ / "work/piu_2026_12_03/features"))
SAL.mkdir(parents=True, exist_ok=True)
SR = 22050
HOP = 220  # 9.977 ms

def una_cancion(song: str):
    destino = SAL / f"{song}_audio100.npz"
    if destino.exists():
        return (song, "ya")
    mp3 = sorted((RAW / song / "audio").glob("*.mp3"))[0]
    # decodificar a wav mono 22050 en tmp
    wav_tmp = SAL / f"{song}_tmp.wav"
    r = subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(mp3), "-ac", "1",
                        "-ar", str(SR), str(wav_tmp)], capture_output=True, text=True)
    if r.returncode != 0:
        return (song, f"ffmpeg: {r.stderr[-100:]}")
    import librosa
    y, sr = librosa.load(wav_tmp, sr=SR, mono=True)
    wav_tmp.unlink(missing_ok=True)
    import librosa.feature as F
    mel = F.melspectrogram(y=y, sr=sr, n_fft=1024, hop_length=HOP, n_mels=80)
    logmel = librosa.power_to_db(mel, ref=np.max).astype(np.float32).T  # (T, 80)
    onset = librosa.onset.onset_strength(y=y, sr=sr, n_fft=1024, hop_length=HOP).astype(np.float32)
    rms = F.rms(y=y, frame_length=1024, hop_length=HOP)[0].astype(np.float32)
    # v2: componente percusivo (HPSS) — la batería dirige el charteo (diagnóstico 4a)
    S = np.abs(librosa.stft(y, n_fft=1024, hop_length=HOP)) ** 2
    _H, P = librosa.decompose.hpss(S, kernel_size=31)
    perc_onset = librosa.onset.onset_strength(S=P, sr=sr, hop_length=HOP).astype(np.float32)
    perc_rms = np.sqrt(P.mean(axis=0)).astype(np.float32)
    # NOTA: librosa.beat.beat_track SEGFAULT en este entorno (numba/llvmlite); la rejilla
    # de beats y el tempo se toman de music_analysis.json (toolchain, todas las canciones).
    ma_p = RAW / song / "audio/music_analysis.json"
    if not ma_p.exists():
        ma_p = Path(str(RAIZ / "work/dataset2_2026-12-03/dataset")) / song / "audio/music_analysis.json"
    if ma_p.exists():
        ma = json.loads(ma_p.read_text(encoding="utf-8"))
        beats_t = np.asarray(ma["beats_seconds"], dtype=np.float32)
        tempo = float(ma.get("tempo_bpm", 0.0) or 0.0)
    else:
        beats_t = np.zeros(0, dtype=np.float32)
        tempo = 0.0  # canciones sin music_analysis (37/46/48): sin rejilla de beats
    dur = float(len(y) / sr)
    np.savez_compressed(destino, logmel=logmel, onset=onset, rms=rms,
                        perc_onset=perc_onset, perc_rms=perc_rms,
                        beats=beats_t, tempo=np.float32(tempo), dur=np.float32(dur),
                        fps=np.float32(sr / HOP), sr=np.int32(sr), hop=np.int32(HOP))
    return (song, f"ok {logmel.shape[0]} frames, {dur:.1f}s, tempo {tempo:.1f}")

if __name__ == "__main__":
    songs = sorted(d.name for d in RAW.iterdir() if d.name.startswith("UCS"))
    solo = sys.argv[1:] or songs
    t0 = time.time()
    ok = fallo = 0
    for s in songs:
        if s not in solo:
            continue
        try:
            song, estado = una_cancion(s)
        except Exception as ex:
            song, estado = s, f"excepción: {ex}"
        ok += estado.startswith(("ok", "ya"))
        fallo += not estado.startswith(("ok", "ya"))
        print(f"{song}: {estado} ({time.time()-t0:.0f}s)", flush=True)
    print(f"LISTO ok={ok} fallos={fallo}")
