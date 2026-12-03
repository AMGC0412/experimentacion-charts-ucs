#!/usr/bin/env python3 -I
"""Fase 1b: verificación de sincronía contra el AUDIO (el árbitro).

Para cada chart pump-single compara dos mapas beat→tiempo:
  - jsonl (time_s del toolchain)  ·  - parser (semántica StepMania del .ssc fuente)
Métrica de alineación: envolvente de onset (10 ms) media en los instantes de tap
normalizada por la media global; se toma el máximo en ±30 ms (tolerancia de jitter).
También produce figuras de sincronía (3 canciones) y pistas de clic (2 canciones).
"""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]  # raíz del repositorio
_spec = importlib.util.spec_from_file_location(
    "ssc_parser", str(Path(__file__).resolve().parent / "ssc_parser.py"))
ssc_parser = importlib.util.module_from_spec(_spec)
sys.modules["ssc_parser"] = ssc_parser
_spec.loader.exec_module(ssc_parser)
parse_ssc = ssc_parser.parse_ssc

RAW = Path(str(RAIZ / "work/piu_2026_12_03/raw"))
VIEJO = Path(str(RAIZ / "work/dataset2_2026-12-03/dataset"))
FEAT = Path(str(RAIZ / "work/piu_2026_12_03/features"))
SAL = Path(str(RAIZ / "work/piu_2026_12_03/auditoria"))
SAL.mkdir(parents=True, exist_ok=True)

def eventos_chart(song):
    out = {}
    for base in [RAW / song / "ssc/events", VIEJO / song / "eventos"]:
        if base.exists():
            for f in sorted(base.glob("*.jsonl")):
                if f.stem not in out:
                    out[f.stem] = [json.loads(l) for l in f.read_text(encoding="utf-8").splitlines() if l.strip()]
    return out

def manifest_o_derivado(song):
    """chart_manifest si existe; si no, deriva los charts pump-single del .ssc fuente
    (UCS_000037/46/48: el toolchain no las procesó; corrección documentada)."""
    for p in [RAW / song / "ssc/chart_manifest.json", VIEJO / song / "metadatos/chart_manifest.json"]:
        if p.exists():
            return json.loads(p.read_text(encoding="utf-8")), "manifest"
    charts = []
    for sp in sorted((RAW / song / "ssc/fuente").glob("*.ssc")):
        try:
            s = parse_ssc(sp)
        except Exception:
            continue
        for k, ch in enumerate([c for c in s.charts if c.stepstype == "pump-single"], 1):
            charts.append({"chart_id": f"{song}_S01_C{k:03d}", "difficulty": ch.difficulty,
                           "meter": float(ch.meter or 0), "stepstype": "pump-single",
                           "derivado": True, "archivo": sp.name})
    return {"charts": charts}, "derivado"

def score_alineacion(env, fps, tiempos, radio_ms=30):
    """Envolvente media en los tiempos (máximo local en ±radio_ms), normalizada."""
    if len(tiempos) == 0:
        return np.nan
    r = max(1, int(round(fps * radio_ms / 1000.0)))
    idx = np.round(np.asarray(tiempos) * fps).astype(int)
    idx = idx[(idx >= 0) & (idx < len(env))]
    if len(idx) == 0:
        return np.nan
    ventanas = [env[max(0, i - r):i + r + 1].max() for i in idx]
    return float(np.mean(ventanas) / (np.mean(env) + 1e-9))

filas = []
for song in sorted(d.name for d in RAW.iterdir() if d.name.startswith("UCS")):
    fpath = FEAT / f"{song}_audio100.npz"
    if not fpath.exists():
        continue
    z = np.load(fpath)
    env, fps, dur = z["onset"], float(z["fps"]), float(z["dur"])
    cm, origen_manifest = manifest_o_derivado(song)
    cm_charts = {c["chart_id"]: c for c in cm.get("charts", [])}
    sscs = {}
    for sp in sorted((RAW / song / "ssc/fuente").glob("*.ssc")):
        try:
            s = parse_ssc(sp)
        except Exception:
            continue
        for ch in s.charts:
            sscs[(sp.name, ch.stepstype, ch.difficulty, ch.meter)] = ch
    evs_por_chart = eventos_chart(song)
    for cid, meta in sorted(cm_charts.items()):
        if meta.get("stepstype") != "pump-single":
            continue
        evs = evs_por_chart.get(cid, [])
        key = None
        for (fname, st, dif, met) in sscs:
            if st == "pump-single" and dif == meta.get("difficulty") and met == (meta.get("meter") or -1):
                key = (fname, st, dif, met)
                break
        if key is None:
            continue
        ch = sscs[key]
        notas = [n for n in ch.notes() if n["type"] in ("tap", "hold", "roll")]
        t_jsonl = [e["time_s"] for e in evs if e["note_type"] in ("tap", "hold_start") and e.get("time_s") is not None]
        t_parser = [n["second"] for n in notas]
        t_parser = [t for t in t_parser if 0 <= t < dur]
        s_jsonl = score_alineacion(env, fps, t_jsonl)
        s_parser = score_alineacion(env, fps, t_parser)
        dts = None
        if t_jsonl and t_parser and len(t_jsonl) == len(t_parser):
            try:
                m = {(round(e["beat"], 4), e["lane_index"]): e["time_s"] for e in evs if e["note_type"] in ("tap", "hold_start") and e.get("time_s") is not None}
                p = {(round(n["beat"], 4), ssc_parser.PANELS_SINGLE.index(n["panel"])): n["second"] for n in notas}
                com = set(m) & set(p)
                if com:
                    dts = float(np.max([abs(m[k] - p[k]) for k in com]))
            except Exception:
                pass
        filas.append({"song_id": song, "chart_id": cid, "difficulty": meta.get("difficulty"),
                      "meter": meta.get("meter"), "n_taps": len(t_jsonl),
                      "origen": "derivado" if meta.get("derivado") else "jsonl",
                      "align_jsonl": s_jsonl, "align_parser": s_parser,
                      "max_dt_ms": (dts * 1000 if dts is not None else np.nan)})

df = pd.DataFrame(filas)
df.to_csv(SAL / "audit_timing_audio.csv", index=False)

div = df[df["max_dt_ms"] > 5]
iguales = df[df["max_dt_ms"] <= 5]
veredicto = {
    "charts": int(len(df)),
    "charts_coinciden": int(len(iguales)),
    "charts_divergentes": int(len(div)),
    "divergentes_jsonl_mejor": int((div["align_jsonl"] > div["align_parser"]).sum()),
    "divergentes_parser_mejor": int((div["align_jsonl"] <= div["align_parser"]).sum()),
    "align_jsonl_media": float(df["align_jsonl"].mean()),
    "align_parser_media": float(df["align_parser"].mean()),
    "align_coinciden_media": float(iguales["align_parser"].mean()) if len(iguales) else np.nan,
}
print(json.dumps(veredicto, indent=1, ensure_ascii=False))
print("\nDivergentes (top 8 por max_dt):")
print(div.nlargest(8, "max_dt_ms")[["song_id", "chart_id", "difficulty", "meter",
                                    "align_jsonl", "align_parser", "max_dt_ms"]].to_string(index=False))
(SAL / "veredicto_timing.json").write_text(json.dumps(veredicto, indent=1), encoding="utf-8")
