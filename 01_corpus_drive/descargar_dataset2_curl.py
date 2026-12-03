#!/usr/bin/env python3 -I
"""Descarga robusta con curl: validación de contenido, reintentos y paralelismo moderado."""
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]  # raíz del repositorio
base = Path(str(RAIZ / "work/dataset2_2026-12-03"))
mapa = json.loads((base / "descarga_map.json").read_text(encoding="utf-8"))
destino = base / "dataset"

tareas = []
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

def valida(ruta: Path) -> bool:
    """Valida el contenido según la extensión (detecta páginas HTML de error)."""
    if not ruta.exists() or ruta.stat().st_size == 0:
        return False
    try:
        with open(ruta, "rb") as f:
            cabeza = f.read(4)
    except OSError:
        return False
    nom = ruta.name
    if nom.endswith(".npz"):
        return cabeza[:2] == b"PK"
    if nom.endswith(".json"):
        return cabeza.lstrip()[:1] == b"{"
    if nom.endswith(".jsonl"):
        return cabeza.lstrip()[:1] == b"{"
    return True

def bajar(item):
    fid, ruta = item
    if valida(ruta):
        return (ruta, "ya_ok")
    for intento in range(4):
        ruta.unlink(missing_ok=True)
        r = subprocess.run(
            ["curl", "-sL", "--fail", "--max-time", "150",
             f"https://drive.google.com/uc?export=download&id={fid}",
             "-o", str(ruta)],
            capture_output=True, text=True)
        if valida(ruta):
            return (ruta, "ok")
    return (ruta, "FALLO")

print(f"Archivos por descargar/validar: {len(tareas)}")
fallos = []
with ThreadPoolExecutor(max_workers=8) as ex:
    for i, (ruta, estado) in enumerate(ex.map(bajar, tareas), 1):
        if estado == "FALLO":
            fallos.append(str(ruta))
        if i % 25 == 0 or i == len(tareas):
            print(f"  {i}/{len(tareas)}; fallos: {len(fallos)}", flush=True)

print(f"\nTerminado. Fallos: {len(fallos)}")
for f in fallos[:20]:
    print("  ", f)
sys.exit(1 if fallos else 0)
