#!/usr/bin/env python3 -I
"""Analiza tree_map.json: qué canciones tienen artefactos completos para el experimento."""
import json
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]  # raíz del repositorio
base = Path(str(RAIZ / "work/dataset2_2026-12-03"))
arbol = json.loads((base / "tree_map.json").read_text(encoding="utf-8"))

def hojas(nodo):
    """Devuelve dict {nombre: id} de entradas de un nivel."""
    return {k: v["id"] for k, v in nodo.items()} if nodo else {}

def buscar_hijos(nodo, nombre):
    if not nodo:
        return None
    v = nodo.get(nombre)
    return v["hijos"] if v else None

canciones = {}
for modalidad in ["audios", "coreografia3d", "ssc"]:
    for song, sv in arbol[modalidad].items():
        d = canciones.setdefault(song, {})
        runs = hojas(sv["hijos"])
        # si hay varios RUN, tomar el último (más reciente)
        if not runs:
            continue
        run_name = sorted(runs)[-1]
        d["run"] = run_name
        run_hijos = arbol[modalidad][song]["hijos"][run_name]["hijos"]

        if modalidad == "audios":
            processed = buscar_hijos(run_hijos, "processed") or {}
            for f in processed:
                if f == "audio_features.npz":
                    d["audio_features_id"] = processed[f]
                elif f == "music_analysis.json":
                    d["music_analysis_id"] = processed[f]
        elif modalidad == "coreografia3d":
            movement = buscar_hijos(run_hijos, "movement") or {}
            training = (movement.get("training") or {}).get("hijos", {}) if "training" in movement else {}
            for f in training:
                if f.endswith("__aligned_training.npz"):
                    d["aligned_npz_id"] = training[f]
            meta = buscar_hijos(run_hijos, "metadata") or {}
            if "song_manifest.json" in meta:
                d["song_manifest_id"] = meta["song_manifest.json"]
        elif modalidad == "ssc":
            events = buscar_hijos(run_hijos, "events") or {}
            jsonls = {f: fid for f, fid in events.items() if f.endswith(".jsonl")}
            d["events_ids"] = jsonls
            d["n_charts"] = len(jsonls)

completas = []
for song, d in sorted(canciones.items()):
    ok = all(k in d for k in ["audio_features_id", "music_analysis_id", "aligned_npz_id", "song_manifest_id"]) and d.get("n_charts", 0) > 0
    if ok:
        completas.append(song)
    else:
        faltan = [k for k in ["audio_features_id", "music_analysis_id", "aligned_npz_id", "song_manifest_id"] if k not in d]
        if faltan or d.get("n_charts", 0) == 0:
            print(f"  incompleta: {song} -> faltan {faltan} charts={d.get('n_charts', 0)}")

print(f"\nCanciones con artefactos COMPLETOS: {len(completas)}")
print("IDs:", ", ".join(completas))
total_charts = sum(canciones[s].get("n_charts", 0) for s in completas)
print(f"Charts totales en canciones completas: {total_charts}")

# guardar el mapa de descarga
descarga = {s: canciones[s] for s in completas}
(base / "descarga_map.json").write_text(json.dumps(descarga, ensure_ascii=False, indent=1), encoding="utf-8")
print(f"\nMapa de descarga guardado: {len(descarga)} canciones en descarga_map.json")
