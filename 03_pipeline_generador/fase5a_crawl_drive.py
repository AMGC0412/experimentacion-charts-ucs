#!/usr/bin/env python3 -I
"""Rastrea la carpeta nueva del usuario en Drive (BFS, sin descargar videos)
y guarda tree_map_drive_nuevo.json. Compara con el árbol viejo (40 UCS)."""
import json
import re
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]  # raíz del repositorio
OUT = Path(str(RAIZ / "work/piu_2026_12_03/tree_map_drive_nuevo.json"))
UA = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36"}
PROF_MAX = 7  # raíz(0) modalidad(1) canción(2) RUN(3) subdir(4) subdir(5) archivo(6)
RAIZ = "1NF0oXMaF3GLxau7-ULiXR4proT_jxOtF"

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
                    vistos.add(e["id"]); unicos.append(e)
            return unicos
        except Exception as ex:
            if intento == 4:
                return [{"error": str(ex), "name": "", "id": "", "type": "error"}]
            time.sleep(1.5 + 1.5 * intento)

arbol = {"id": RAIZ, "type": "folder", "hijos": {}}
errores = []
cola = [("", RAIZ, arbol["hijos"], 0)]
procesadas = 0
with ThreadPoolExecutor(max_workers=6) as ex:
    while cola:
        lote = cola[:]; cola.clear()
        futuros = [ex.submit(fetch_folder, item[1]) for item in lote]
        for (nombre, fid, cont, prof), f in zip(lote, futuros):
            res = f.result()
            if res and res[0].get("type") == "error":
                errores.append((nombre or "RAIZ", res[0]["error"]))
                continue
            procesadas += 1
            for e in res:
                nodo = {"id": e["id"], "type": e["type"], "hijos": {}}
                cont[e["name"]] = nodo
                if e["type"] == "folder" and (prof + 1) <= PROF_MAX:
                    cola.append((e["name"], e["id"], nodo["hijos"], prof + 1))

OUT.write_text(json.dumps(arbol, ensure_ascii=False, indent=1), encoding="utf-8")
print(f"Carpetas listadas: {procesadas}; errores: {len(errores)}")
for e in errores[:10]:
    print("  ERR:", e)
print("\nNIVEL 1 (raíz):")
for k, v in arbol["hijos"].items():
    print(f"  [{v['type']}] {k}")
    if v["type"] == "folder":
        for k2, v2 in list(v["hijos"].items())[:12]:
            print(f"      [{v2['type']}] {k2}")
