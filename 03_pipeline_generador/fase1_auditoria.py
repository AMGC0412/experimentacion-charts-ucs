#!/usr/bin/env python3 -I
"""Fase 1: auditoría de las 40 canciones del corpus PIU (Drive DATASET2).

Produce:
  - audit_canciones.csv   (una fila por canción, ~30 campos)
  - audit_charts.csv      (una fila por chart pump-single: verificación jsonl vs .ssc)
  - audit_problemas.md    (problemas encontrados y correcciones)
  - fig_sincronia_<song>.png (sincronía audio/chart/pose, 3 canciones)
  - clic_<song>.wav       (pistas de clic para verificación auditiva, 2 canciones)
"""
import json
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

import importlib.util

RAIZ = Path(__file__).resolve().parents[1]  # raíz del repositorio
_spec = importlib.util.spec_from_file_location(
    "ssc_parser", str(Path(__file__).resolve().parent / "ssc_parser.py"))
ssc_parser = importlib.util.module_from_spec(_spec)
sys.modules["ssc_parser"] = ssc_parser
_spec.loader.exec_module(ssc_parser)
parse_ssc = ssc_parser.parse_ssc
PANELS_SINGLE = ssc_parser.PANELS_SINGLE

RAW = Path(str(RAIZ / "work/piu_2026_12_03/raw"))
VIEJO = Path(str(RAIZ / "work/dataset2_2026-12-03/dataset"))
SAL = Path(str(RAIZ / "work/piu_2026_12_03/auditoria"))
SAL.mkdir(parents=True, exist_ok=True)

canciones = sorted(d.name for d in RAW.iterdir() if d.name.startswith("UCS"))
print(f"canciones: {len(canciones)}")

def json_load(p):
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None

def ffprobe_dur(p):
    try:
        r = subprocess.run(["ffprobe", "-v", "quiet", "-show_entries", "format=duration",
                            "-of", "csv=p=0", str(p)], capture_output=True, text=True, timeout=60)
        return float(r.stdout.strip())
    except Exception:
        return np.nan

def ruta_npz(song):
    for p in [RAW / song / "coreo/aligned_training.npz",
              VIEJO / song / "movimiento/aligned_training.npz"]:
        if p.exists():
            return p
    return None

def eventos_chart(song):
    """{chart_id: [eventos]} desde raw o local."""
    out = defaultdict(list)
    for base in [RAW / song / "ssc/events", VIEJO / song / "eventos"]:
        if base.exists():
            for f in sorted(base.glob("*.jsonl")):
                cid = f.stem
                if cid in out:
                    continue
                try:
                    out[cid] = [json.loads(l) for l in f.read_text(encoding="utf-8").splitlines() if l.strip()]
                except Exception:
                    out[cid] = []
    return out

filas, filas_charts, problemas = [], [], []
subdiv_hist = Counter()
split_por_grupo = defaultdict(set)

for song in canciones:
    f = {"song_id": song}
    # ── manifiestos ──
    sm = json_load(RAW / song / "coreo/song_manifest.json") or json_load(VIEJO / song / "metadatos/song_manifest.json")
    cm = json_load(RAW / song / "ssc/chart_manifest.json") or json_load(VIEJO / song / "metadatos/chart_manifest.json")
    qd = json_load(RAW / song / "coreo/quality_diagnosis.json")
    ma = json_load(RAW / song / "coreo/media_audit.json")
    if sm is None:
        problemas.append(f"{song}: sin song_manifest")
    for k in ["split", "split_group", "coverage_2d", "pose_detection_rate", "audio_duration_s",
              "video_duration_s", "duration_difference_video_minus_audio_s", "ssc_chart_count",
              "timing_valid_chart_count", "training_eligible_2d", "training_eligible_3d",
              "training_eligible_multimodal", "pose_3d_method", "run_id", "title", "artist"]:
        f[k] = sm.get(k) if sm else None
    if sm:
        split_por_grupo[sm.get("split_group")].add(song)
    # ruta D:\ remapeada (informativo)
    if cm and cm.get("charts"):
        f["rutas_windows"] = int("D:\\" in json.dumps(cm))
    # ── audio ──
    mp3s = sorted((RAW / song / "audio").glob("*.mp3"))
    f["mp3"] = mp3s[0].name if mp3s else None
    f["mp3_dur_s"] = ffprobe_dur(mp3s[0]) if mp3s else np.nan
    ma_dur = (ma or {}).get("audio_duration_s") if isinstance(ma, dict) else None
    f["media_audit_dur_s"] = ma_dur
    # ── pose ──
    npz_p = ruta_npz(song)
    if npz_p:
        z = np.load(npz_p, allow_pickle=False)
        f["npz_dur_s"] = float(z["duration_s"])
        f["fps_pose"] = int(z["fps"])
        f["pose_detect_rate"] = float(z["detected"].mean())
        f["pose2d_valid_rate"] = float(z["pose2d_valid_mask"].mean())
        f["conf_media"] = float(z["confidence"][z["pose2d_valid_mask"]].mean()) if z["pose2d_valid_mask"].any() else np.nan
        f["pose_3d_valid_rate"] = float(z["valid_3d_observation_mask"].mean())
        f["pose_3d_metodo_npz"] = str(z["pose_3d_method"])
    else:
        f["pose_npz"] = False
        problemas.append(f"{song}: SIN aligned_training.npz (ni en Drive útil ni local)")
    # ── ssc fuente ──
    sscs = sorted((RAW / song / "ssc/fuente").glob("*.ssc"))
    f["n_ssc_fuente"] = len(sscs)
    charts_ssc = []
    for sp in sscs:
        try:
            ssc = parse_ssc(sp)
        except Exception as e:
            problemas.append(f"{song}: fallo parse {sp.name}: {e}")
            continue
        for ch in ssc.charts:
            charts_ssc.append({"archivo": sp.name, "chart": ch,
                               "n_bpms": len(ch.timing.bpms), "n_stops": len(ch.timing.stops),
                               "offset": ch.timing.offset,
                               "n_notas": len([n for n in ch.notes() if n["type"] in ("tap", "hold", "roll")])})
    singles = [c for c in charts_ssc if c["chart"].stepstype == "pump-single"]
    f["n_charts_ssc"] = len(charts_ssc)
    f["n_single_ssc"] = len(singles)
    f["tipos_ssc"] = ";".join(sorted({c["chart"].stepstype for c in charts_ssc}))
    f["charts_con_bpms_varios"] = sum(1 for c in singles if c["n_bpms"] > 1)
    f["charts_con_stops"] = sum(1 for c in singles if c["n_stops"] > 0)
    # subdivisión de filas (para la resolución de la rejilla)
    for c in singles:
        for m in c["chart"].measures:
            if m:
                subdiv_hist[len(m)] += 1
    # timing variable entre charts de la misma canción
    offs = {round(c["offset"], 6) for c in singles}
    bpms_firmas = {(tuple((b, round(v, 6)) for b, v in c["chart"].timing.bpms[:3])) for c in singles}
    f["timing_varia_entre_charts"] = len(offs) > 1 or len(bpms_firmas) > 1
    # ── eventos jsonl ──
    evs = eventos_chart(song)
    f["n_events_jsonl"] = len(evs)
    f["n_eventos_total"] = sum(len(v) for v in evs.values())
    # ── verificación jsonl vs ssc por chart (solo pump-single) ──
    cm_charts = {c["chart_id"]: c for c in (cm.get("charts", []) if cm else [])}
    for cid, evs_c in sorted(evs.items()):
        meta = cm_charts.get(cid, {})
        dif = meta.get("difficulty")
        if meta.get("stepstype") != "pump-single":
            continue  # double: experimento aparte (documentado)
        # buscar chart pump-single del .ssc con misma dificultad+meter
        cand = [c for c in singles if c["chart"].difficulty == dif
                and (c["chart"].meter or -1) == (meta.get("meter") or -1)]
        fc = {"song_id": song, "chart_id": cid, "difficulty": dif, "meter": meta.get("meter"),
              "n_eventos": len(evs_c), "match_ssc": len(cand) == 1}
        if len(cand) == 1:
            ch = cand[0]["chart"]
            fc["n_stops_ssc"] = len(ch.timing.stops)
            fc["n_delays_ssc"] = len(ch.timing.delays)
            notas = [n for n in ch.notes() if n["type"] in ("tap", "hold", "roll")]
            ev_ok = [e for e in evs_c if e["note_type"] in ("tap", "hold_start")
                     and e.get("time_s") is not None]
            fc["n_notas_ssc"] = len(notas)
            fc["delta_conteo"] = len(ev_ok) - len(notas)
            if notas and ev_ok:
                # claves: (beat redondeado, lane 0-4); panel 'DL' -> 3
                ev_map = {(round(float(e["beat"]), 4), int(e["lane_index"])): e for e in ev_ok}
                ss_map = {(round(n["beat"], 4), PANELS_SINGLE.index(n["panel"])): n for n in notas}
                comunes = set(ev_map) & set(ss_map)
                fc["pares_comunes"] = len(comunes)
                if comunes:
                    dts = [abs(ev_map[k]["time_s"] - ss_map[k]["second"]) for k in comunes]
                    fc["max_dt_s"] = float(np.max(dts))
                    fc["med_dt_s"] = float(np.median(dts))
        filas_charts.append(fc)
        if not fc.get("match_ssc"):
            problemas.append(f"{song}/{cid}: sin chart pump-single coincidente en .ssc fuente ({dif}, meter {meta.get('meter')})")
        elif abs(fc.get("delta_conteo", 0)) > 0:
            problemas.append(f"{song}/{cid}: conteo jsonl vs ssc difiere en {fc['delta_conteo']:+d}")
        elif fc.get("max_dt_s", 0) > 0.005:
            problemas.append(f"{song}/{cid}: tiempos jsonl vs parser difieren hasta {fc['max_dt_s']*1000:.0f} ms "
                             f"(stops={fc.get('n_stops_ssc',0)}, delays={fc.get('n_delays_ssc',0)}): "
                             "semántica de STOPS/DELAYS distinta entre el generador del corpus y nuestro parser; "
                             "se resuelve con la verificación contra el audio")
    # UCS_000048 sin eventos
    if not evs and sscs:
        problemas.append(f"{song}: SIN events jsonl; hay {len(singles)} charts pump-single en el .ssc fuente (recuperables parseando)")
    filas.append(f)

df = pd.DataFrame(filas)
dfc = pd.DataFrame(filas_charts)
df.to_csv(SAL / "audit_canciones.csv", index=False)
dfc.to_csv(SAL / "audit_charts.csv", index=False)

# ── resumen de split ──
split_tabla = df.groupby("split").agg(n=("song_id", "count"), canciones=("song_id", lambda s: ",".join(s)))
grupos = df["split_group"].nunique()
tam_grupo = df.groupby("split_group")["song_id"].count()
test = df[df["split"] == "test"]
rep_test = dfc[dfc["song_id"].isin(test["song_id"])] if len(test) else dfc.iloc[0:0]

resumen = [
    "# Auditoría Fase 1 — corpus PIU (Drive DATASET2)",
    "",
    f"- Canciones con carpeta en el Drive: **{len(canciones)}** (IDs UCS_000001..UCS_000048 con huecos; "
    f"el usuario esperaba 48: faltan {48 - len(canciones)} IDs que no existen en ninguna de las tres carpetas).",
    f"- Con mp3: {int(df['mp3'].notna().sum())} · con .ssc fuente: {int((df['n_ssc_fuente'] > 0).sum())} · "
    f"con npz de pose: {int(df['npz_dur_s'].notna().sum())}",
    f"- Charts pump-single en .ssc fuente: {int(df['n_single_ssc'].sum())} en {len(dfc['song_id'].unique())} canciones",
    f"- Charts con events jsonl verificados: {len(dfc)}",
    f"- Charts con BPM variable: {int(df['charts_con_bpms_varios'].sum())} · con stops: {int(df['charts_con_stops'].sum())} · "
    f"canciones con timing variable entre charts: {int(df['timing_varia_entre_charts'].sum())}",
    f"- Diferencia máxima jsonl vs .ssc (tiempos): {dfc['max_dt_s'].max() if 'max_dt_s' in dfc else 'n/d'} s "
    f"(mediana de medianas: {dfc['med_dt_s'].median() if 'med_dt_s' in dfc else 'n/d'} s)",
    f"- Split por canción: {dict(split_tabla['n'])} · grupos split_group: {grupos} (tamaños "
    f"{sorted(tam_grupo.unique())})",
    f"- Charts en test: {len(rep_test)} · dificultades test: "
    f"{sorted(rep_test['meter'].dropna().unique()) if len(rep_test) else '—'}",
    "",
    "## Subdivisión de filas por compás (decide la rejilla del modelo)",
]
for k in sorted(subdiv_hist):
    resumen.append(f"- {k} líneas/compás (= {4/k:g} de beat): {subdiv_hist[k]} compases")
resumen += ["", "## Problemas y correcciones", ""]
resumen += [f"- {p}" for p in problemas] or ["- Ninguno"]
(SAL / "audit_problemas.md").write_text("\n".join(resumen), encoding="utf-8")

print("\n".join(resumen[:40]))
print("\n[OK] auditoría base escrita en", SAL)
