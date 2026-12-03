#!/usr/bin/env python3 -I
"""Construye el mapa de descarga v2 desde tree_map_full.json y descarga los faltantes.

Reglas:
  - Un RUN por canción y raíz (solo hay uno); UCS_000047/48 están anidados bajo
    ssc/UCS_000017 y se tratan como canciones propias.
  - No se toca 08_Videos editados (no está en el árbol).
  - Se descarga: mp3 fuente, .ssc fuente, events jsonl, manifests, npz alineado,
    skeleton/media_audit/quality/standardization, _control.
  - Se omite: wav (se recalcula desde mp3), audio_features.npz (30fps, se recalcula
    a 10ms), pose raw, parquet de frames, png de calidad, charts/ derivados.
  - Lo ya presente localmente (dataset2_2026-12-03) o en raw/ no se re-descarga.
"""
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]  # raíz del repositorio
BASE = Path(str(RAIZ / "work/dataset2_2026-12-03"))
RAW = Path(str(RAIZ / "work/piu_2026_12_03/raw"))
VIEJO = BASE / "dataset"
TM = json.loads((BASE / "tree_map_full.json").read_text(encoding="utf-8"))

def canciones_ucss(raiz):
    """Devuelve {UCS: nodo_RUN} mirando también UCS anidados dentro de otros UCS."""
    salida = {}
    for nombre, nodo in TM[raiz]["hijos"].items():
        if not nombre.startswith("UCS"):
            continue
        for hijo, hn in nodo["hijos"].items():
            if hijo.startswith("UCS"):
                salida[hijo] = hn  # UCS anidado (47/48 bajo UCS_000017 en ssc)
            else:
                salida[nombre] = nodo["hijos"]  # RUN normal (se sobrescribe si hay 1)
    # aplanar: quedarnos con el nodo RUN correcto
    plano = {}
    for nombre, nodo in TM[raiz]["hijos"].items():
        if not nombre.startswith("UCS"):
            continue
        for hijo, hn in nodo["hijos"].items():
            if hijo.startswith("UCS"):
                plano[hijo] = hn
    plano_normal = {n: d for n, d in TM[raiz]["hijos"].items() if n.startswith("UCS")}
    return plano_normal, plano

def run_unico(nodo):
    """El RUN único de una canción (regla: el único disponible; hay exactamente uno)."""
    runs = [k for k in nodo["hijos"] if k.startswith("RUN_")]
    return nodo["hijos"][runs[0]] if len(runs) == 1 else None

def archivo_en(carpeta, sub, patron):
    """Busca archivos cuyo nombre contiene 'patron' dentro de carpeta[sub]['hijos']."""
    nodo = carpeta["hijos"].get(sub)
    if not nodo:
        return []
    return [(nombre, v["id"]) for nombre, v in nodo["hijos"].items()
            if v.get("type") == "file" and patron in nombre]

def ya_existe(ruta: Path, vieja: Path | None = None):
    if ruta.exists() and ruta.stat().st_size > 0:
        return True
    if vieja and vieja.exists() and vieja.stat().st_size > 0:
        return True
    return False

tareas = []  # (fid, destino, "nuevo"|"ya")

audios, audios_anid = canciones_ucss("audios")
ssc, ssc_anid = canciones_ucss("ssc")
coreo, coreo_anid = canciones_ucss("coreografia3d")

todas = sorted(set(audios) | set(audios_anid) | set(ssc) | set(ssc_anid) | set(coreo) | set(coreo_anid))
print(f"canciones en el árbol: {len(todas)}")

for ucs in todas:
    # AUDIO: mp3 fuente + music_analysis
    nodo = audios.get(ucs) or audios_anid.get(ucs)
    if nodo:
        run = run_unico(nodo)
        if run:
            for nombre, fid in archivo_en(run, "source", ".mp3"):
                destino = RAW / ucs / "audio" / nombre
                tareas.append((fid, destino, "nuevo" if not ya_existe(destino) else "ya"))
            for nombre, fid in archivo_en(run, "processed", "music_analysis.json"):
                destino = RAW / ucs / "audio" / "music_analysis.json"
                vieja = VIEJO / ucs / "audio/music_analysis.json"
                tareas.append((fid, destino, "nuevo" if not ya_existe(destino, vieja) else "ya"))
    # SSC: fuente .ssc + events + manifest
    nodo = ssc.get(ucs) or ssc_anid.get(ucs)
    if nodo:
        run = run_unico(nodo)
        if run:
            for nombre, fid in archivo_en(run, "source", ".ssc"):
                destino = RAW / ucs / "ssc" / "fuente" / nombre
                tareas.append((fid, destino, "nuevo" if not ya_existe(destino) else "ya"))
            if "events" in run["hijos"]:
                for nombre, v in run["hijos"]["events"]["hijos"].items():
                    if v.get("type") == "file":
                        destino = RAW / ucs / "ssc" / "events" / nombre
                        vieja = VIEJO / ucs / "eventos" / nombre
                        tareas.append((v["id"], destino, "nuevo" if not ya_existe(destino, vieja) else "ya"))
            if "chart_manifest.json" in run["hijos"]:
                destino = RAW / ucs / "ssc" / "chart_manifest.json"
                vieja = VIEJO / ucs / "metadatos/chart_manifest.json"
                tareas.append((run["hijos"]["chart_manifest.json"]["id"], destino,
                               "nuevo" if not ya_existe(destino, vieja) else "ya"))
    # COREOGRAFIA: npz alineado + metadata + diagnostico
    nodo = coreo.get(ucs) or coreo_anid.get(ucs)
    if nodo:
        run = run_unico(nodo)
        if run:
            mov = run["hijos"].get("movement", {})
            if mov:
                ent = mov["hijos"].get("training", {})
                if ent:
                    for nombre, v in ent["hijos"].items():
                        if v.get("type") == "file" and "aligned_training" in nombre:
                            destino = RAW / ucs / "coreo" / "aligned_training.npz"
                            vieja = VIEJO / ucs / "movimiento/aligned_training.npz"
                            tareas.append((v["id"], destino, "nuevo" if not ya_existe(destino, vieja) else "ya"))
                diag = mov["hijos"].get("quality_diagnosis.json")
                if diag:
                    destino = RAW / ucs / "coreo" / "quality_diagnosis.json"
                    tareas.append((diag["id"], destino, "nuevo" if not ya_existe(destino) else "ya"))
                std = mov["hijos"].get("standardization_events.json")
                if std:
                    destino = RAW / ucs / "coreo" / "standardization_events.json"
                    tareas.append((std["id"], destino, "nuevo" if not ya_existe(destino) else "ya"))
            meta = run["hijos"].get("metadata", {})
            if meta:
                for nombre in ["song_manifest.json", "skeleton_schema.json", "media_audit.json"]:
                    v = meta["hijos"].get(nombre)
                    if v:
                        destino = RAW / ucs / "coreo" / nombre
                        vieja = VIEJO / ucs / "metadatos" / nombre if nombre == "song_manifest.json" else None
                        tareas.append((v["id"], destino, "nuevo" if not ya_existe(destino, vieja) else "ya"))

# _control global
ctrl = TM["coreografia3d"]["hijos"].get("_control")
if ctrl:
    v = ctrl["hijos"].get("ucs_training_state.json")
    if v:
        tareas.append((v["id"], RAW / "_control" / "ucs_training_state.json", "nuevo"))

pendientes = [(f, d) for f, d, e in tareas if e == "nuevo"]
print(f"tareas totales: {len(tareas)} | por descargar: {len(pendientes)}")
for f, d in pendientes[:6]:
    print("  ej:", d.relative_to(RAW))
RAW.mkdir(parents=True, exist_ok=True)
(RAW / "descarga_map_v2.json").write_text(
    json.dumps([{"id": f, "destino": str(d)} for f, d in pendientes], indent=1), encoding="utf-8")

if "--solo-mapa" in sys.argv:
    sys.exit(0)

def bajar(item):
    fid, ruta = item
    ruta.parent.mkdir(parents=True, exist_ok=True)
    for intento in range(4):
        r = subprocess.run(["gdown", "--no-cookies", "-q", f"https://drive.google.com/uc?id={fid}",
                            "-O", str(ruta)], capture_output=True, text=True)
        if ruta.exists() and ruta.stat().st_size > 0:
            return (ruta, "ok")
        time.sleep(2 + 2 * intento)
    return (ruta, f"ERROR: {r.stderr[-100:]}")

fallos = []
hechos = 0
t0 = time.time()
with ThreadPoolExecutor(max_workers=6) as ex:
    for ruta, estado in ex.map(bajar, pendientes):
        hechos += 1
        if estado != "ok":
            fallos.append((str(ruta), estado))
        if hechos % 25 == 0:
            print(f"{hechos}/{len(pendientes)} ({time.time()-t0:.0f}s)", flush=True)
print(f"DESCARGA COMPLETA: {hechos - len(fallos)} ok, {len(fallos)} fallos")
for f, e in fallos:
    print("FALLO:", f, e)
(RAW / "descarga_fallos.json").write_text(json.dumps(fallos, indent=1), encoding="utf-8")
