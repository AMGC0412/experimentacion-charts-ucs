#!/usr/bin/env python3 -I
"""Verificación de la tabla por compás antes del experimento."""
import numpy as np
import pandas as pd
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]  # raíz del repositorio
BASE = Path(str(RAIZ / "work/dataset2_2026-12-03"))
df = pd.read_parquet(BASE / "dataset_compas.parquet")

print(f"Filas: {len(df)} | charts: {df['chart_id'].nunique()} | canciones: {df['song_id'].nunique()}")
print(f"\nDistribución por nivel (pump-single):")
print(df.groupby("nivel").agg(compases=("dens_raw", "size"),
                              dens_media=("dens_raw", "mean")).round(2).to_string())

banda = df[(df["nivel"] >= 9) & (df["nivel"] <= 20)]
print(f"\nBanda 9-20: {len(banda)} compases, {banda['chart_id'].nunique()} charts, {banda['song_id'].nunique()} canciones")
print(f"Compases por canción (banda): {banda.groupby('song_id').size().describe().round(1).to_dict()}")

print("\n=== Etiquetas y descriptores estructurales (banda 9-20) ===")
for col in ["rep_inmediata", "rep_ventana4", "espejo_ventana8"]:
    print(f"  {col}: media={banda[col].mean():.3f}")
for col in ["rep_score", "espejo_score", "balance_izq_der", "entropia_carriles", "filas_distintas"]:
    s = banda[col]
    print(f"  {col}: media={s.mean():.3f} p25={s.quantile(.25):.3f} mediana={s.median():.3f} p75={s.quantile(.75):.3f}")
print(f"  prevalencia rep_score>=0.9: {(banda['rep_score']>=0.9).mean():.3f}")
print(f"  prevalencia espejo_score>=0.9: {(banda['espejo_score']>=0.9).mean():.3f}")

print("\n=== NaNs por grupo de rasgos (banda) ===")
grupos = {"audio": [c for c in df.columns if c.startswith("a_")],
          "danza2d": [c for c in df.columns if c.startswith("d2_")],
          "danza3d": [c for c in df.columns if c.startswith("d3_")]}
for g, cols in grupos.items():
    sub = banda[cols]
    print(f"  {g}: {len(cols)} columnas, NaN total={sub.isna().sum().sum()}, "
          f"filas con algún NaN={sub.isna().any(axis=1).sum()}")

print("\n=== correlaciones rápidas (banda): dens_z vs rasgos seleccionados ===")
sel = ["a_onset_media", "a_rms_media", "d2_vel_media_global", "d3_vel_media_global",
       "d2_sim_munecaI_munecaD_x", "d3_sim_munecaI_munecaD_x", "d2_sim_m1", "d3_sim_m1", "a_sim_m1"]
print(banda[sel + ["dens_z"]].corr(method="spearman")["dens_z"].round(3).to_string())

print("\n=== elegibilidad por canción (manifiestos) ===")
import json
resumen = json.loads((BASE / "resumen_construccion.json").read_text(encoding="utf-8"))
elig = [v for v in resumen["canciones"].values()]
print(f"  elegibles 2D: {sum(v['elegible_2d'] for v in elig)}/35")
print(f"  elegibles 3D: {sum(v['elegible_3d'] for v in elig)}/35 (método: {set(v['metodo_3d'] for v in elig)})")
print(f"  cobertura 2D: min={min(v['cobertura_2d'] for v in elig):.3f}, "
      f"mediana={sorted(v['cobertura_2d'] for v in elig)[17]:.3f}")
print("\nProblemas registrados:", resumen.get("problemas", []) or "ninguno")
