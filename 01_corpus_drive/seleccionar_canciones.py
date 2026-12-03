#!/usr/bin/env python3 -I
"""Selecciona canciones con artefactos completos del árbol BFS y genera el mapa de descarga."""
import json
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]  # raíz del repositorio
base = Path(str(RAIZ / "work/dataset2_2026-12-03"))
arbol = json.loads((base / "tree_map_full.json").read_text(encoding="utf-8"))

canciones = {}
for modalidad in ["audios", "coreografia3d", "ssc"]:
    for song, sv in arbol[modalidad]["hijos"].items():
        d = canciones.setdefault(song, {})
        runs = sv["hijos"]
        if not runs:
            continue
        run_name = sorted(runs)[-1]  # el RUN más reciente
        d["run"] = run_name
        run = runs[run_name]["hijos"]

        if modalidad == "audios":
            for sub in run.values():
                if sub["type"] == "folder":
                    for f, fv in sub["hijos"].items():
                        if f == "audio_features.npz":
                            d["audio_features_id"] = fv["id"]
                        elif f == "music_analysis.json":
                            d["music_analysis_id"] = fv["id"]
        elif modalidad == "coreografia3d":
            mov = run.get("movement", {}).get("hijos", {})
            for sub_nombre, sub in mov.items():
                if sub["type"] == "folder":
                    for f, fv in sub["hijos"].items():
                        if f.endswith("__aligned_training.npz"):
                            d["aligned_npz_id"] = fv["id"]
            meta = run.get("metadata", {}).get("hijos", {})
            if "song_manifest.json" in meta:
                d["song_manifest_id"] = meta["song_manifest.json"]["id"]
        elif modalidad == "ssc":
            ev = run.get("events", {}).get("hijos", {})
            jsonls = {f: fv["id"] for f, fv in ev.items() if f.endswith(".jsonl")}
            d["events_ids"] = jsonls
            d["n_charts"] = len(jsonls)
            cm = run.get("chart_manifest.json")
            if cm:
                d["chart_manifest_id"] = cm["id"]

completas, incompletas = [], []
for song, d in sorted(canciones.items()):
    if song == "_control":
        continue
    requeridos = ["audio_features_id", "music_analysis_id", "aligned_npz_id", "song_manifest_id"]
    faltan = [k for k in requeridos if k not in d]
    if not faltan and d.get("n_charts", 0) > 0:
        completas.append(song)
    else:
        incompletas.append((song, faltan, d.get("n_charts", 0)))

print(f"Canciones completas: {len(completas)}")
print("  ", ", ".join(completas))
total_charts = sum(canciones[s].get("n_charts", 0) for s in completas)
print(f"Charts totales: {total_charts}")
print(f"\nIncompletas: {len(incompletas)}")
for s, faltan, n in incompletas:
    print(f"  {s}: faltan={faltan} charts={n}")

descarga = {s: canciones[s] for s in completas}
(base / "descarga_map.json").write_text(json.dumps(descarga, ensure_ascii=False, indent=1), encoding="utf-8")
print(f"\nMapa de descarga: {len(descarga)} canciones -> descarga_map.json")
