#!/usr/bin/env python3 -I
"""Inspección de esquemas de los artefactos por canción de DATASET2 (no confiables)."""
import json
import numpy as np
import zipfile
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]  # raíz del repositorio
base = Path(str(RAIZ / "work/dataset2_2026-12-03/muestra/UCS_000001"))

def dump_json(p, limit=1200):
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
        s = json.dumps(d, ensure_ascii=False, indent=1)
        print(f"--- {p.name} ---")
        print(s[:limit])
        if len(s) > limit:
            print(f"... [{len(s)} chars totales]")
    except Exception as e:
        print(f"--- {p.name}: ERROR {e}")

def dump_npz(p, max_shape=3):
    print(f"--- {p.name} ---")
    z = np.load(p, allow_pickle=False)
    for k in z.files:
        arr = z[k]
        print(f"  {k}: shape={arr.shape} dtype={arr.dtype}")
        if arr.size and arr.dtype.kind in "iufb":
            flat = arr.ravel()[:6]
            print(f"     inicio: {np.array2string(np.asarray(flat, dtype=float), precision=3)}")
        elif arr.size and arr.dtype.kind in "US":
            print(f"     valor: {str(arr)[:120]}")

print("========== METADATA ==========")
dump_json(base / "coreografia3d/metadata/skeleton_schema.json", 900)
dump_json(base / "coreografia3d/metadata/song_manifest.json", 1600)
dump_json(base / "coreografia3d/metadata/media_audit.json", 600)

print("\n========== AUDIO ==========")
dump_npz(base / "audios/processed/audio_features.npz")
dump_json(base / "audios/processed/music_analysis.json", 1500)

print("\n========== MOVIMIENTO ==========")
dump_npz(base / "coreografia3d/movement/training/UCS_000001__aligned_training.npz")
dump_json(base / "coreografia3d/movement/raw/pose_raw.meta.json", 700)

print("\n========== FRAME FEATURES (parquet) ==========")
import pandas as pd
df = pd.read_parquet(base / "coreografia3d/movement/training/UCS_000001__frame_features.parquet")
print(f"  filas: {len(df)}, columnas: {len(df.columns)}")
print("  columnas:", list(df.columns))
print(df.head(3).to_string())

print("\n========== EVENTS jsonl (chart C003 medium) ==========")
ev = (base / "ssc/events/UCS_000001_S01_C003.jsonl").read_text(encoding="utf-8").splitlines()
print(f"  {len(ev)} líneas; primeras 4:")
for line in ev[:4]:
    print("  ", line[:220])
dump_json(base / "ssc/chart_manifest.json", 1400)
