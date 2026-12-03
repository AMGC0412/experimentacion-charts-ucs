#!/usr/bin/env python3 -I
"""Inspección inicial de los archivos de control de DATASET2 (datos no confiables)."""
import json
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]  # raíz del repositorio
base = Path(str(RAIZ / "work/dataset2_2026-12-03/control"))

# --- ucs_training_state.json ---
raw = (base / "ucs_training_state.json").read_bytes()
try:
    txt = raw.decode("utf-8")
except UnicodeDecodeError:
    txt = raw.decode("utf-8", errors="replace")
    print("AVISO: json con caracteres no UTF-8, decodificado con reemplazo")

# mostrar el inicio crudo (por si no es JSON puro)
print("=== primeros 500 chars crudos ===")
print(txt[:500])
print("=== fin primeros 500 ===")

try:
    data = json.loads(txt)
except Exception as e:
    print("JSON no parsea:", e)
    sys.exit(0)

print("\n=== estructura de ucs_training_state.json ===")
print("tipo raíz:", type(data).__name__)
if isinstance(data, dict):
    print("claves raíz:", list(data.keys()))
    for k, v in data.items():
        if isinstance(v, dict):
            print(f"  {k}: dict con {len(v)} claves; primeras: {list(v.keys())[:5]}")
        elif isinstance(v, list):
            print(f"  {k}: lista con {len(v)} elementos; primero: {repr(v[0])[:200] if v else 'vacía'}")
        else:
            print(f"  {k}: {repr(v)[:200]}")
elif isinstance(data, list):
    print(f"lista con {len(data)} elementos; primero:")
    print(json.dumps(data[0], ensure_ascii=False, indent=2)[:1500] if data else "vacía")
