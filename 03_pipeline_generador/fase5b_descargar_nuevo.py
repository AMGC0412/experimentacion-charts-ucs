#!/usr/bin/env python3 -I
"""Descarga el corpus Drive NUEVO (75 canciones) sin videos.

Por canción: mp3 fuente, music_analysis.json, .ssc fuente, events/*.jsonl,
chart_manifest.json, aligned_training.npz (pose), quality_diagnosis.json,
standardization_events.json, song_manifest/skeleton_schema/media_audit.json.
Se omite: 08_Videos editados, wav, audio_features.npz (30fps), pose raw,
parquet de frames, charts/ derivados. Reanudable: lo existente no se baja.
"""
import json
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]  # raíz del repositorio
GDOWN = shutil.which("gdown") or "gdown"

RAW = Path(str(RAIZ / "work/piu_2026_12_03/raw"))
TM = json.loads(Path(str(RAIZ / "work/piu_2026_12_03/tree_map_drive_nuevo.json")).read_text(encoding="utf-8"))
RAICES = {"08_Audios": "audios", "08_SSC": "ssc", "08_Coreografias 3D": "coreografia3d"}

def mapear_ucs_run(nodo_modalidad):
    """{UCS: [nodo RUN, ...]} buscando también UCS anidados dentro de otros UCS."""
    ucs_runs = {}
    def walk(hijos, ucs_actual):
        for k, h in hijos.items():
            if k.startswith("UCS"):
                ucs_runs.setdefault(k, [])
                walk(h["hijos"], k)
            elif k.startswith("RUN_"):
                if ucs_actual:
                    ucs_runs.setdefault(ucs_actual, []).append(h)
            else:
                walk(h["hijos"], ucs_actual)
    walk(nodo_modalidad.get("hijos", {}), None)
    return ucs_runs

def arch_en(run, sub, patron):
    nodo = run["hijos"].get(sub, {})
    return [(n, v["id"]) for n, v in nodo.get("hijos", {}).items()
            if v.get("type") == "file" and patron in n]

def archivos_de(run, sub):
    nodo = run["hijos"].get(sub, {})
    return [(n, v["id"]) for n, v in nodo.get("hijos", {}).items() if v.get("type") == "file"]

def ya(ruta: Path):
    return ruta.exists() and ruta.stat().st_size > 0

tareas = []
for raiz, modo in RAICES.items():
    for ucs, runs in sorted(mapear_ucs_run(TM["hijos"][raiz]).items()):
        for run in runs:
            if modo == "audios":
                for n, fid in arch_en(run, "source", ".mp3"):
                    tareas.append((fid, RAW / ucs / "audio" / n))
                for n, fid in arch_en(run, "processed", "music_analysis.json"):
                    tareas.append((fid, RAW / ucs / "audio" / "music_analysis.json"))
            elif modo == "ssc":
                for n, fid in arch_en(run, "source", ".ssc"):
                    tareas.append((fid, RAW / ucs / "ssc" / "fuente" / n))
                for n, fid in archivos_de(run, "events"):
                    tareas.append((fid, RAW / ucs / "ssc" / "events" / n))
                if "chart_manifest.json" in run["hijos"]:
                    tareas.append((run["hijos"]["chart_manifest.json"]["id"],
                                   RAW / ucs / "ssc" / "chart_manifest.json"))
            elif modo == "coreografia3d":
                mov = run["hijos"].get("movement", {}).get("hijos", {})
                ent = mov.get("training", {}).get("hijos", {})
                for n, fid in [(n, v["id"]) for n, v in ent.items() if v.get("type") == "file" and "aligned_training" in n]:
                    tareas.append((fid, RAW / ucs / "coreo" / "aligned_training.npz"))
                for nombre in ("quality_diagnosis.json", "standardization_events.json"):
                    v = mov.get(nombre)
                    if v:
                        tareas.append((v["id"], RAW / ucs / "coreo" / nombre))
                meta = run["hijos"].get("metadata", {}).get("hijos", {})
                for nombre in ("song_manifest.json", "skeleton_schema.json", "media_audit.json"):
                    v = meta.get(nombre)
                    if v:
                        tareas.append((v["id"], RAW / ucs / "coreo" / nombre))

ctrl = TM["hijos"]["08_Coreografias 3D"]["hijos"].get("_control", {}).get("hijos", {}).get("ucs_training_state.json")
if ctrl:
    tareas.append((ctrl["id"], RAW / "_control" / "ucs_training_state.json"))

# dedup + filtrar existentes
vistos, pend = set(), []
for fid, dest in tareas:
    if str(dest) in vistos:
        continue
    vistos.add(str(dest))
    if not ya(dest):
        pend.append((fid, dest))
print(f"tareas únicas: {len(vistos)} | por descargar: {len(pend)}")
(RAW / "descarga_map_v3.json").write_text(
    json.dumps([{"id": f, "destino": str(d)} for f, d in pend], indent=1), encoding="utf-8")
if "--solo-mapa" in sys.argv:
    sys.exit(0)
from collections import Counter
print("por tipo:", Counter(d.suffix for _, d in pend))

def bajar(item):
    fid, ruta = item
    ruta.parent.mkdir(parents=True, exist_ok=True)
    tmp = ruta.with_suffix(ruta.suffix + ".part")
    for intento in range(5):
        try:
            r = subprocess.run([GDOWN, "--no-cookies", "-q", f"https://drive.google.com/uc?id={fid}",
                                "-O", str(tmp)], capture_output=True, text=True, timeout=600)
        except Exception as ex:
            err = f"ex: {ex}"
        else:
            if (not (tmp.exists() and tmp.stat().st_size > 0)) and r.returncode != 0:
                err = f"rc={r.returncode}: {(r.stderr or '')[-120:]}"
            elif tmp.exists() and tmp.stat().st_size > 0:
                tmp.replace(ruta)
                return (ruta, "ok")
            else:
                err = "vacío"
        time.sleep(2 + 2 * intento)
    tmp.unlink(missing_ok=True)
    return (ruta, f"ERROR: {err}")

fallos, hechos, t0 = [], 0, time.time()
with ThreadPoolExecutor(max_workers=6) as ex:
    for ruta, estado in ex.map(bajar, pend):
        hechos += 1
        if estado != "ok":
            fallos.append((str(ruta), estado))
        if hechos % 40 == 0:
            print(f"{hechos}/{len(pend)} ({time.time()-t0:.0f}s) fallos={len(fallos)}", flush=True)
print(f"DESCARGA COMPLETA: {hechos - len(fallos)} ok, {len(fallos)} fallos")
for f, e in fallos[:20]:
    print("FALLO:", f, e)
(RAW / "descarga_fallos_v3.json").write_text(json.dumps(fallos, indent=1), encoding="utf-8")
