#!/usr/bin/env python3 -I
"""Rastrea el árbol DATASET2 en Drive (vista embebida estática) y guarda el mapa
de carpetas/archivos con sus IDs. No descarga contenido pesado."""
import re
import json
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]  # raíz del repositorio
OUT = Path(str(RAIZ / "work/dataset2_2026-12-03/tree_map.json"))
UA = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36"}

ENTRY_RE = re.compile(
    r'<div class="flip-entry" id="entry-[A-Za-z0-9_-]{20,}".*?'
    r'<a href="https://drive\.google\.com/(drive/folders|file/d)/([A-Za-z0-9_-]{20,})".*?'
    r'<div class="flip-entry-title">(.*?)</div>',
    re.S,
)

def fetch_folder(fid):
    url = f"https://drive.google.com/embeddedfolderview?id={fid}#list"
    for intento in range(4):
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
            # deduplicar por id conservando orden
            vistos, unicos = set(), []
            for e in entradas:
                if e["id"] not in vistos:
                    vistos.add(e["id"])
                    unicos.append(e)
            return unicos
        except Exception as ex:
            if intento == 3:
                return [{"error": str(ex)}]
            time.sleep(2 + 2 * intento)

RAICES = {
    "audios": "1zJfGIiDVCOp-dxmW_o5LfkMgjoz3btbp",
    "coreografia3d": "1tpuARfyM41JeEMoGLAg7fwCqyt7MgxUY",
    "ssc": "1SMTkJ57lRtzZm_kBuRuzB5WCy4oU7fc9",
}

arbol = {}
errores = []

def crawlear(fid, clave, profundidad):
    """Crawlea una carpeta y devuelve dict anidado {nombre: {id, tipo, hijos}}."""
    res = fetch_folder(fid)
    if res and "error" in res[0]:
        errores.append((clave, res[0]["error"]))
        return {}
    nodo = {}
    with ThreadPoolExecutor(max_workers=8) as ex:
        futuros = {e["name"]: ex.submit(fetch_folder, e["id"]) for e in res if e["type"] == "folder" and profundidad > 0}
    for e in res:
        hijos = {}
        if e["type"] == "folder" and profundidad > 0:
            sub = futuros.get(e["name"])
            if sub:
                hijos = {h["name"]: {"id": h["id"], "type": h["type"], "hijos": {}}
                         for h in sub.result() if "error" not in h}
        nodo[e["name"]] = {"id": e["id"], "type": e["type"], "hijos": hijos}
    return nodo

print("Crawl de las 3 raíces (Audios / Coreografías 3D / SSC)…")
with ThreadPoolExecutor(max_workers=3) as ex:
    futuros_raiz = {k: ex.submit(crawlear, fid, k, 0) for k, fid in RAICES.items()}
    for k, f in futuros_raiz.items():
        arbol[k] = {}
        primer_nivel = f.result()
        # primer nivel = carpetas UCS_XXXXXX; para cada una crawlear su RUN (1 nivel más)
        print(f"  {k}: {len(primer_nivel)} carpetas de canción")
        with ThreadPoolExecutor(max_workers=6) as ex2:
            fut2 = {nombre: ex2.submit(crawlear, v["id"], nombre, 0) for nombre, v in primer_nivel.items()}
            for nombre, f2 in fut2.items():
                arbol[k][nombre] = {"id": primer_nivel[nombre]["id"], "type": "folder",
                                    "hijos": f2.result()}

OUT.write_text(json.dumps(arbol, ensure_ascii=False, indent=1), encoding="utf-8")
print(f"\nÁrbol guardado en {OUT}")
print(f"Errores de red: {len(errores)}")
for e in errores[:10]:
    print("  ", e)

# resumen: canciones con RUN por modalidad
for k in RAICES:
    con_run = sum(1 for s, v in arbol[k].items() if v["hijos"])
    print(f"{k}: {con_run}/{len(arbol[k])} canciones con RUN")
