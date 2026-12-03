#!/usr/bin/env python3 -I
"""Volcado completo del índice de entrenamiento UCS (xlsx no confiable)."""
from pathlib import Path
import openpyxl

RAIZ = Path(__file__).resolve().parents[1]  # raíz del repositorio
base = Path(str(RAIZ / "work/dataset2_2026-12-03/control/indice.xlsx"))
wb = openpyxl.load_workbook(base, read_only=True, data_only=True)
print("hojas:", wb.sheetnames)

for ws in wb.worksheets:
    rows = list(ws.iter_rows(values_only=True))
    print(f"\n===== hoja '{ws.title}': {len(rows)} filas =====")
    if ws.title == "Resumen":
        for r in rows:
            print("  ", r)
    else:
        header = [str(h) if h is not None else "" for h in rows[0]]
        print("columnas:", header)
        for r in rows[1:4]:
            print("  fila:", [str(v)[:30] if v is not None else "" for v in r])
        # última fila
        if len(rows) > 4:
            print("  última:", [str(v)[:30] if v is not None else "" for v in rows[-1]])
