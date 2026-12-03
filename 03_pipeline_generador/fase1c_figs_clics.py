#!/usr/bin/env python3 -I
"""Fase 1c: figuras de sincronía (onset vs taps jsonl/parser) y pistas de clic."""
import importlib.util
import json
import sys
from pathlib import Path

import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import numpy as np

RAIZ = Path(__file__).resolve().parents[1]  # raíz del repositorio
fm.fontManager.addfont('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf')
plt.rcParams.update({'font.sans-serif': ['DejaVu Sans'], 'axes.unicode_minus': False,
                     'figure.dpi': 200, 'savefig.dpi': 200, 'savefig.bbox': 'tight'})

_spec = importlib.util.spec_from_file_location(
    "ssc_parser", str(Path(__file__).resolve().parent / "ssc_parser.py"))
ssc_parser = importlib.util.module_from_spec(_spec)
sys.modules["ssc_parser"] = ssc_parser
_spec.loader.exec_module(ssc_parser)
parse_ssc = ssc_parser.parse_ssc

RAW = Path(str(RAIZ / "work/piu_2026_12_03/raw"))
VIEJO = Path(str(RAIZ / "work/dataset2_2026-12-03/dataset"))
FEAT = Path(str(RAIZ / "work/piu_2026_12_03/features"))
SAL = Path(str(RAIZ / "work/piu_2026_12_03/auditoria"))
GRAIS = "#9CA3AF"

def taps(song, chart_dif):
    sp = sorted((RAW / song / "ssc/fuente").glob("*.ssc"))[0]
    ssc = parse_ssc(sp)
    ch = next(c for c in ssc.charts if c.stepstype == "pump-single" and c.difficulty == chart_dif)
    notas = [n for n in ch.notes() if n["type"] in ("tap", "hold", "roll")]
    return [n["second"] for n in notas], [n["beat"] for n in notas]

def jsonl_taps(song, cid):
    base = RAW / song / "ssc/events" / f"{cid}.jsonl"
    if not base.exists():
        base = VIEJO / song / "eventos" / f"{cid}.jsonl"
    evs = [json.loads(l) for l in base.read_text(encoding="utf-8").splitlines() if l.strip()]
    return [e["time_s"] for e in evs if e["note_type"] in ("tap", "hold_start") and e.get("time_s") is not None]

CASOS = [
    ("UCS_000001", "UCS_000001_S01_C003", "Medium", "coinciden (stop pequeño: 240 ms)"),
    ("UCS_000003", "UCS_000003_S01_C004", "Hard", "divergencia 9,7 s (compás de 192 filas)"),
    ("UCS_000015", "UCS_000015_S01_C004", "Challenge", "divergencia 103 s (el parser alinea mejor)"),
]
for song, cid, dif, nota in CASOS:
    z = np.load(FEAT / f"{song}_audio100.npz")
    env, fps, dur = z["onset"], float(z["fps"]), float(z["dur"])
    t_parser, beats = taps(song, dif)
    t_jsonl = jsonl_taps(song, cid)
    # ventana: 24 s centrada en la zona densa (60% de la canción)
    c = min(0.6 * dur, dur - 26)
    t0, t1 = c, c + 24
    fig, ax = plt.subplots(figsize=(12.5, 4.4), constrained_layout=True)
    tt = np.arange(len(env)) / fps
    m = (tt >= t0) & (tt < t1)
    ax.fill_between(tt[m], env[m], color="#3B82F6", alpha=0.45, lw=0)
    for t in t_jsonl:
        if t0 <= t < t1:
            ax.axvline(t, color="#009988", lw=1.1, alpha=0.85)
    for t in t_parser:
        if t0 <= t < t1:
            ax.axvline(t, color="#EE7733", lw=1.0, alpha=0.55, ls="--")
    ax.set_xlim(t0, t1)
    ax.set_xlabel(f"tiempo (s) — ventana {t0:.0f}–{t1:.0f} de {dur:.0f} s")
    ax.set_ylabel("envolvente de onset (10 ms)")
    ax.set_yticks([])
    ax.set_title(f"{song} · {dif} ({nota})", loc="left", fontsize=11)
    ax.legend(handles=[plt.Line2D([], [], color="#009988", label="taps jsonl (toolchain)"),
                       plt.Line2D([], [], color="#EE7733", ls="--", label="taps parser (StepMania)")],
              loc="upper right", frameon=False, fontsize=9)
    for k in ("top", "right"):
        ax.spines[k].set_visible(False)
    out = SAL / f"fig_sincronia_{song}.png"
    fig.savefig(out, dpi=200, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print("figura:", out.name)

# pistas de clic: 26 s de audio + clics en los taps del jsonl (adjudicado) y del parser
import soundfile as sf
for song, cid, dif, _ in CASOS[:2]:
    z = np.load(FEAT / f"{song}_audio100.npz")
    fps, dur = float(z["fps"]), float(z["dur"])
    t0 = min(0.6 * dur, dur - 26)
    t1 = t0 + 26
    # audio del mp3 decodificado a 22050 mono
    mp3 = sorted((RAW / song / "audio").glob("*.mp3"))[0]
    import subprocess, tempfile
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=True) as tf:
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(mp3), "-ac", "1", "-ar", "22050",
                        "-ss", str(t0), "-t", "26", tf.name], check=True)
        y, sr = sf.read(tf.name)
    clic = np.zeros_like(y)
    for tt_ in [t for t in jsonl_taps(song, cid) if t0 <= t < t1]:
        i = int((tt_ - t0) * sr)
        n = int(0.02 * sr)
        if 0 <= i and i + n <= len(clic):
            w = np.hanning(n) * 0.9
            clic[i:i + n] += w * np.sin(2 * np.pi * 1200 * np.arange(n) / sr)
    for tt_ in [t for t in taps(song, dif)[0] if t0 <= t < t1]:
        i = int((tt_ - t0) * sr)
        n = int(0.02 * sr)
        if 0 <= i and i + n <= len(clic):
            w = np.hanning(n) * 0.6
            clic[i:i + n] += w * np.sin(2 * np.pi * 700 * np.arange(n) / sr)
    mezcla = 0.65 * y / (np.abs(y).max() + 1e-9) + clic
    out = SAL / f"clic_{song}.wav"
    sf.write(out, (mezcla * 0.9).astype(np.float32), sr)
    print("clic:", out.name, f"{len(mezcla)/sr:.1f}s")
