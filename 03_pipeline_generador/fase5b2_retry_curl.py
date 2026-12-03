#!/usr/bin/env python3 -I
"""Reintenta los archivos que gdown no pudo traer usando el endpoint
drive.usercontent.google.com (curl) con verificación de contenido."""
import json
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]  # raíz del repositorio
RAW = Path(str(RAIZ / "work/piu_2026_12_03/raw"))
MAPA = RAW / "descarga_map_v3.json"
FALLOS = RAW / "descarga_fallos_v3.json"

def validar(ruta: Path):
    if not ruta.exists() or ruta.stat().st_size == 0:
        return False
    if ruta.suffix == ".json":
        try:
            json.loads(ruta.read_text(encoding="utf-8").replace("NaN", "null"))
            return True
        except Exception:
            return False
    if ruta.suffix == ".npz":
        return ruta.read_bytes()[:2] == b"PK"  # zip (npz)
    return True

def bajar(item):
    fid, ruta = item
    ruta.parent.mkdir(parents=True, exist_ok=True)
    url = f"https://drive.usercontent.google.com/download?id={fid}&export=download&confirm=t"
    for intento in range(4):
        try:
            subprocess.run(["curl", "-sL", "--max-time", "300", url, "-o", str(ruta)],
                           capture_output=True, text=True, timeout=320)
        except Exception:
            pass
        if validar(ruta):
            return (str(ruta), "ok")
        time.sleep(2 + 3 * intento)
    return (str(ruta), "ERROR curl")

pend = []
for e in json.loads(MAPA.read_text(encoding="utf-8")):
    p = Path(e["destino"])
    if not validar(p):
        pend.append((e["id"], p))
print(f"pendientes (curl): {len(pend)}")
fallos = []
t0 = time.time()
with ThreadPoolExecutor(max_workers=4) as ex:
    for i, (ruta, estado) in enumerate(ex.map(bajar, pend), 1):
        if estado != "ok":
            fallos.append((ruta, estado))
        if i % 25 == 0:
            print(f"{i}/{len(pend)} ({time.time()-t0:.0f}s) fallos={len(fallos)}", flush=True)
print(f"REINTENTO CURL: {len(pend) - len(fallos)} ok, {len(fallos)} fallos")
FALLOS.write_text(json.dumps(fallos, indent=1), encoding="utf-8")
