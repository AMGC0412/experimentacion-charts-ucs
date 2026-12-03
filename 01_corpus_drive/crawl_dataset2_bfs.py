#!/usr/bin/env python3 -I
"""Rastreo completo (BFS) del árbol DATASET2 en Drive: guarda nombres, IDs y tipos."""
import re
import json
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]  # raíz del repositorio
OUT = Path(str(RAIZ / "work/dataset2_2026-12-03/tree_map_full.json"))
UA = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36"}
PROF_MAX = 5  # modalidad(0) canción(1) RUN(2) subdir(3) archivo(4) -> 5 niveles

ENTRY_RE = re.compile(
    r'<div class="flip-entry" id="entry-[A-Za-z0-9_-]{20,}".*?'
    r'<a href="https://drive\.google\.com/(drive/folders|file/d)/([A-Za-z0-9_-]{20,})[^"]*".*?'
    r'<div class="flip-entry-title">(.*?)</div>',
    re.S,
)

def fetch_folder(fid):
    url = f"https://drive.google.com/embeddedfolderview?id={fid}#list"
    for intento in range(5):
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=45) as r:
                html = r.read().decode("utf-8", errors="replace")
            entradas = []
            for m in ENTRY_RE.finditer(html):
                tipo_raw, fid_e, name = m.group(1), m.group(2), m.group(3)
                tipo = "folder" if tipo_raw == "drive/folders" else "file"
                name = name.replace("&#39;", "'").replace("&amp;", "&").replace("&quot;", '"')
                entradas.append({"id": fid_e, "name": name, "type": tipo})
            vistos, unicos = set(), []
            for e in entradas:
                if e["id"] not in vistos:
                    vistos.add(e["id"])
                    unicos.append(e)
            return unicos
        except Exception as ex:
            if intento == 4:
                return [{"error": str(ex), "name": "", "id": "", "type": "error"}]
            time.sleep(1.5 + 1.5 * intento)

RAICES = {
    "audios": "1zJfGIiDVCOp-dxmW_o5LfkMgjoz3btbp",
    "coreografia3d": "1tpuARfyM41JeEMoGLAg7fwCqyt7MgxUY",
    "ssc": "1SMTkJ57lRtzZm_kBuRuzB5WCy4oU7fc9",
}

arbol = {k: {"id": v, "type": "folder", "hijos": {}} for k, v in RAICES.items()}
errores = []
cola = [(k, RAICES[k], arbol[k], 0) for k in RAICES]  # (nombre, id, nodo_padre_dict, profundidad)
# nota: el nodo raíz de cada modalidad se rellena con sus hijos

procesadas = 0
with ThreadPoolExecutor(max_workers=6) as ex:
    while cola:
        lote = cola[:]
        cola.clear()
        futuros = [ex.submit(fetch_folder, item[1]) for item in lote]
        for (nombre, fid, referencia, prof), f in zip(lote, futuros):
            res = f.result()
            if res and res[0].get("type") == "error":
                errores.append((nombre, res[0]["error"]))
                continue
            procesadas += 1
            if prof == 0:
                # primer nivel: carpetas de canción bajo la modalidad
                cont = arbol[nombre]["hijos"]
            else:
                cont = referencia
            for e in res:
                if "error" in e:
                    continue
                nodo = {"id": e["id"], "type": e["type"], "hijos": {}}
                cont[e["name"]] = nodo
                if e["type"] == "folder" and (prof + 1) <= PROF_MAX:
                    cola.append((e["name"], e["id"], nodo["hijos"], prof + 1))

OUT.write_text(json.dumps(arbol, ensure_ascii=False, indent=1), encoding="utf-8")
print(f"Carpetas listadas: {procesadas}; errores: {len(errores)}")
for e in errores[:8]:
    print("  ", e)
for k in RAICES:
    n_songs = len(arbol[k]["hijos"])
    n_files = sum(1 for _ in json.dumps(arbol[k]).split('"type": "file"'))
    print(f"{k}: {n_songs} canciones")
