#!/usr/bin/env python3 -I
"""Inspección profunda del estado del pipeline UCS y del índice XLSX."""
import json
from collections import Counter
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]  # raíz del repositorio
base = Path(str(RAIZ / "work/dataset2_2026-12-03/control"))
data = json.loads((base / "ucs_training_state.json").read_text(encoding="utf-8"))

print("=== RUNS ===")
for r in data["runs"]:
    print(json.dumps(r, ensure_ascii=False, indent=1)[:900])
    print("---")

print("\n=== SONGS: campos de la primera canción ===")
first_song_id = sorted(data["songs"].keys())[0]
print("id:", first_song_id)
print(json.dumps(data["songs"][first_song_id], ensure_ascii=False, indent=1)[:1800])

print("\n=== SONGS: distribución de estados ===")
def field(song, f):
    v = song.get(f, "<ausente>")
    return v if isinstance(v, (str, int, float, bool)) else type(v).__name__
for f in ["status", "state", "etapa", "fase"]:
    vals = Counter(field(s, f) for s in data["songs"].values())
    if set(vals) != {"<ausente>"}:
        print(f"campo '{f}':", dict(vals))
# claves más frecuentes en songs
kc = Counter(k for s in data["songs"].values() for k in s.keys())
print("\ncampos presentes en songs:", dict(kc))

print("\n=== CHARTS: campos del primer chart ===")
print(json.dumps(data["charts"][0], ensure_ascii=False, indent=1)[:1200])
kc2 = Counter(k for c in data["charts"] for k in c.keys())
print("\ncampos presentes en charts:", dict(kc2))
print("\ntotal charts:", len(data["charts"]))
print("charts por canción (histograma):", dict(Counter(c["song_id"] for c in data["charts"])))

print("\n=== XLSX índice ===")
import zipfile, re
z = zipfile.ZipFile(base / "indice.xlsx")
print("hojas:", z.namelist()[:12])
try:
    import openpyxl
    wb = openpyxl.load_workbook(base / "indice.xlsx", read_only=True, data_only=True)
    for ws in wb.worksheets:
        print(f"\nhoja '{ws.title}': {ws.max_row} filas x {ws.max_column} cols")
        for i, row in enumerate(ws.iter_rows(values_only=True)):
            if i < 4:
                print("  ", [str(v)[:28] if v is not None else "" for v in row][:14])
            else:
                break
except ImportError:
    print("openpyxl no disponible")
