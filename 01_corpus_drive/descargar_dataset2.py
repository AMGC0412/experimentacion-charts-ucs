#!/usr/bin/env python3 -I
"""Descarga selectiva de artefactos por canción (mapa: descarga_map.json)."""
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]  # raíz del repositorio
base = Path(str(RAIZ / "work/dataset2_2026-12-03"))
mapa = json.loads((base / "descarga_map.json").read_text(encoding="utf-8"))
destino = base / "dataset"
destino.mkdir(exist_ok=True)

tareas = []  # (file_id, ruta_destino)

for song, d in sorted(mapa.items()):
    sd = destino / song
    (sd / "movimiento").mkdir(parents=True, exist_ok=True)
    (sd / "audio").mkdir(parents=True, exist_ok=True)
    (sd / "eventos").mkdir(parents=True, exist_ok=True)
    (sd / "metadatos").mkdir(parents=True, exist_ok=True)
    tareas.append((d["aligned_npz_id"], sd / "movimiento/aligned_training.npz"))
    tareas.append((d["audio_features_id"], sd / "audio/audio_features.npz"))
    tareas.append((d["music_analysis_id"], sd / "audio/music_analysis.json"))
    tareas.append((d["song_manifest_id"], sd / "metadatos/song_manifest.json"))
    if "chart_manifest_id" in d:
        tareas.append((d["chart_manifest_id"], sd / "metadatos/chart_manifest.json"))
    for fname, fid in d.get("events_ids", {}).items():
        tareas.append((fid, sd / f"eventos/{fname}"))

print(f"Total de archivos a descargar: {len(tareas)}")

def bajar(item):
    fid, ruta = item
    if ruta.exists() and ruta.stat().st_size > 0:
        return (fid, ruta, "ya_existe")
    for intento in range(3):
        r = subprocess.run(
            ["gdown", "--no-cookies", "-q", f"https://drive.google.com/uc?id={fid}", "-O", str(ruta)],
            capture_output=True, text=True)
        if ruta.exists() and ruta.stat().st_size > 0:
            return (fid, ruta, "ok")
    return (fid, ruta, f"ERROR {r.returncode}: {r.stderr[-120:]}")

fallos = []
with ThreadPoolExecutor(max_workers=6) as ex:
    for i, res in enumerate(ex.map(bajar, tareas), 1):
        fid, ruta, estado = res
        if estado not in ("ok", "ya_existe"):
            fallos.append((ruta.name, estado))
        if i % 20 == 0 or i == len(tareas):
            print(f"  {i}/{len(tareas)} procesados; fallos: {len(fallos)}")

print(f"\nDescarga terminada. Fallos: {len(fallos)}")
for f in fallos[:15]:
    print("  ", f)
sys.exit(1 if fallos else 0)
