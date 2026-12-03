#!/usr/bin/env python3 -I
"""Construye la tabla por compás (canción × chart × compás) para el diagnóstico PE1/HE0.

Fuentes (todas alineadas al eje temporal del audio, rejilla 30 fps):
  - dataset/<song>/movimiento/aligned_training.npz : pose 2D/3D + log-mel de audio
  - dataset/<song>/audio/music_analysis.json        : tempo
  - dataset/<song>/metadatos/{song,chart}_manifest  : elegibilidad, dificultades, timing
  - dataset/<song>/eventos/*.jsonl                  : notas de cada chart

Salidas:
  - work/dataset2_2026-12-03/dataset_compas.parquet  (filas = chart × compás)
  - work/dataset2_2026-12-03/resumen_construccion.json
"""
import json
import numpy as np
import pandas as pd
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]  # raíz del repositorio
BASE = Path(str(RAIZ / "work/dataset2_2026-12-03"))
DATOS = BASE / "dataset"
SALIDA_TABLA = BASE / "dataset_compas.parquet"
SALIDA_RESUMEN = BASE / "resumen_construccion.json"

# articulaciones MediaPipe-33 (índices) para rasgos cinemáticos
J = {"nose": 0, "hombroI": 11, "hombroD": 12, "codoI": 13, "codoD": 14,
     "munecaI": 15, "munecaD": 16, "caderaI": 23, "caderaD": 24,
     "rodillaI": 25, "rodillaD": 26, "tobilloI": 27, "tobilloD": 28}
PARES_LR = [("munecaI", "munecaD"), ("codoI", "codoD"), ("tobilloI", "tobilloD"),
            ("rodillaI", "rodillaD"), ("hombroI", "hombroD"), ("caderaI", "caderaD")]
KEYS = ["munecaI", "munecaD", "tobilloI", "tobilloD", "caderaI", "caderaD",
        "codoI", "codoD", "rodillaI", "rodillaD"]

def cargar_cancion(song_dir: Path):
    sid = song_dir.name
    man = json.loads((song_dir / "metadatos/song_manifest.json").read_text(encoding="utf-8"))
    cman = json.loads((song_dir / "metadatos/chart_manifest.json").read_text(encoding="utf-8"))
    npz = np.load(song_dir / "movimiento/aligned_training.npz", allow_pickle=False)
    ev_archivos = sorted((song_dir / "eventos").glob("*.jsonl"))
    eventos = {}
    for f in ev_archivos:
        cid = f.stem
        eventos[cid] = [json.loads(l) for l in f.read_text(encoding="utf-8").splitlines() if l.strip()]
    return sid, man, cman, npz, eventos

def firma_compas(notas):
    """Firma estructural del compás: tupla ordenada de (fila, carril) de impactos."""
    return tuple(sorted((int(n["row_index"]), int(n["lane_number"])) for n in notas))

def patron_vector(notas, filas_max=16):
    """Descriptor de patrón del compás: histograma de carriles (5) + perfil de filas (16).
    Forma pura (sin densidad), normalizada, para similitud difusa."""
    lanes = np.zeros(5)
    filas = np.zeros(filas_max)
    for n in notas:
        l = int(n["lane_number"]) - 1
        r = int(n["row_index"])
        if 0 <= l < 5:
            lanes[l] += 1
        if 0 <= r < filas_max:
            filas[r] += 1
    if lanes.sum() > 0:
        lanes = lanes / np.linalg.norm(lanes)
    if filas.sum() > 0:
        filas = filas / np.linalg.norm(filas)
    return lanes, filas

def cos_patron(a, b):
    """Coseno entre descriptores de patrón (carriles + filas concatenadas)."""
    if a is None or b is None:
        return np.nan
    u = np.concatenate(a); v = np.concatenate(b)
    na, nb = np.linalg.norm(u), np.linalg.norm(v)
    if na == 0 or nb == 0:
        return 0.0  # compás vacío: sin patrón comparable
    return float(np.dot(u, v) / (na * nb))

def espejo_pares(pares):
    """Espejo de un descriptor de patrón: invierte el histograma de carriles."""
    if pares is None:
        return None
    lanes, filas = pares
    return lanes[::-1].copy(), filas

def espejo_firma(f):
    """Espejo izquierda-derecha del pad: carriles 1<->5, 2<->4, 3 fijo."""
    return tuple(sorted((r, 6 - l) for r, l in f))

def rasgos_danza(pose, conf, det, t0, t1, timestamps, es_3d):
    """Rasgos cinemáticos del compás a partir de la pose (N,33,{2,3})."""
    mask = (timestamps >= t0) & (timestamps < t1)
    if mask.sum() < 3:
        return None
    p = pose[mask].astype(np.float64)
    c = conf[mask].astype(np.float64)
    d = det[mask].astype(bool)
    dt = np.diff(timestamps[mask])
    dt = np.where(dt > 0, dt, 1e-9)
    vel = np.linalg.norm(np.diff(p, axis=0), axis=2) / dt[:, None]  # (T-1, 33)
    r = {}
    articulaciones = sorted(set(KEYS) | {a for par in PARES_LR for a in par})
    for k in articulaciones:
        r[f"vel_{k}"] = float(np.nanmean(vel[:, J[k]]))
    r["vel_media_global"] = float(np.nanmean(vel[:, list(J.values())]))
    r["vel_max_munecas"] = float(np.nanmax(vel[:, [J["munecaI"], J["munecaD"]]]))
    r["vel_max_tobillos"] = float(np.nanmax(vel[:, [J["tobilloI"], J["tobilloD"]]]))
    # rebote vertical y dispersión por eje del punto medio de cadera
    pm_cad = (p[:, J["caderaI"]] + p[:, J["caderaD"]]) / 2.0
    for eje, nom in enumerate("xyz"[: p.shape[2]]):
        r[f"cadera_std_{nom}"] = float(np.std(pm_cad[:, eje]))
    # simetría izquierda-derecha: correlación de trayectorias espejadas
    for izq, der in PARES_LR:
        a, b = p[:, J[izq]].copy(), p[:, J[der]].copy()
        b[:, 0] = -b[:, 0] if es_3d else 1.0 - b[:, 0]
        for eje in range(min(2, a.shape[1])):
            va, vb = a[:, eje] - a[:, eje].mean(), b[:, eje] - b[:, eje].mean()
            denom = (np.std(va) * np.std(vb)) + 1e-12
            r[f"sim_{izq}_{der}_{'xy'[eje]}"] = float(np.mean(va * vb) / denom)
        r[f"asim_vel_{izq}_{der}"] = abs(r[f"vel_{izq}"] - r[f"vel_{der}"])
    r["confianza_media"] = float(np.nanmean(c[:, list(J.values())]))
    r["frames_validos"] = float(np.mean(d))
    return r

def rasgos_audio(logmel, onset, rms, t0, t1, timestamps, n_bandas=8):
    mask = (timestamps >= t0) & (timestamps < t1)
    if mask.sum() < 3:
        return None
    lm = logmel[mask]
    r = {}
    r["logmel_media"] = float(np.mean(lm))
    r["logmel_std"] = float(np.std(lm))
    r["onset_media"] = float(np.mean(onset[mask]))
    r["onset_max"] = float(np.max(onset[mask]))
    r["onset_std"] = float(np.std(onset[mask]))
    r["rms_media"] = float(np.mean(rms[mask]))
    r["rms_max"] = float(np.max(rms[mask]))
    # bandas espectrales (80 bins de mel -> n_bandas bandas) y flujo dentro del compás
    paso = max(1, lm.shape[1] // n_bandas)
    for b in range(n_bandas):
        r[f"banda{b}"] = float(np.mean(lm[:, b * paso:(b + 1) * paso]))
    r["flujo_mel"] = float(np.mean(np.abs(np.diff(lm, axis=0)))) if lm.shape[0] > 1 else 0.0
    return r

def construir():
    filas = []
    resumen = {"canciones": {}, "problemas": []}
    canciones = sorted([d for d in DATOS.iterdir() if d.is_dir()])
    print(f"Canciones en dataset/: {len(canciones)}")

    # descriptors por canción para autosemejanza entre compases (danza y audio)
    por_cancion = {}
    for sd in canciones:
        try:
            sid, man, cman, npz, eventos = cargar_cancion(sd)
        except Exception as e:
            resumen["problemas"].append(f"{sd.name}: carga fallida: {e}")
            continue
        ts = npz["timestamps"].astype(np.float64)
        p2 = npz["pose_2d_raw"].astype(np.float64)
        p3 = npz["pose_3d_estimated_smooth"].astype(np.float64)
        conf = npz["confidence"].astype(np.float64)
        det = npz["detected"].astype(bool)
        logmel = npz["audio_logmel"].astype(np.float64)
        onset = npz["audio_onset_strength"].astype(np.float64)
        rms = npz["audio_rms"].astype(np.float64)

        # compases de la canción: unión de los grids de todos los charts (grid por chart)
        # se arma por chart porque el mapping beat->tiempo puede diferir sutilmente
        charts_ok = []
        for c in cman["charts"]:
            cid = c["chart_id"]
            if c.get("stepstype") != "pump-single":
                continue
            ev = eventos.get(cid, [])
            ev = [e for e in ev if e.get("within_audio", True)]
            if len(ev) < 20:
                continue
            charts_ok.append((c, ev))
        if not charts_ok:
            resumen["problemas"].append(f"{sid}: sin charts pump-single usables")
            continue

        # descriptors por compás (danza) para autosemejanza: grid del primer chart con notas
        # (todos comparten BPM/offset de la canción en la práctica; se recalcula por chart abajo)
        por_cancion[sid] = {"man": man, "charts": charts_ok, "ts": ts, "p2": p2, "p3": p3,
                            "conf": conf, "det": det, "logmel": logmel, "onset": onset,
                            "rms": rms}
        resumen["canciones"][sid] = {
            "artista": man.get("artist"), "cancion": man.get("title"),
            "split": man.get("split"),
            "elegible_2d": bool(man.get("training_eligible_2d", False)),
            "elegible_3d": bool(man.get("training_eligible_3d", False)),
            "cobertura_2d": man.get("coverage_2d"),
            "metodo_3d": man.get("pose_3d_method"),
            "fps": int(npz["fps"]) if "fps" in npz.files else 30,
            "frames": int(len(ts)),
            "duracion_s": float(ts[-1]) if len(ts) else 0.0,
            "charts": [c["chart_id"] for c, _ in charts_ok],
        }

    # segunda pasada: construir filas por chart
    for sid, info in por_cancion.items():
        man = info["man"]
        n_cancion = len(por_cancion)
        for c, ev in info["charts"]:
            cid = c["chart_id"]
            ev_orden = sorted(ev, key=lambda e: e["beat"])
            beats = np.array([e["beat"] for e in ev_orden])
            tiempos = np.array([e["time_s"] for e in ev_orden])
            m_min, m_max = int(np.floor(beats.min() / 4)), int(np.floor(beats.max() / 4))

            # notas por compás
            notas_m = {m: [] for m in range(m_min, m_max + 1)}
            for e in ev_orden:
                if e["note_type"] in ("tap", "hold_start") and e.get("lane_number") is not None:
                    notas_m[int(e["measure_index"])].append(e)

            firmas, patrones, dens = {}, {}, {}
            for m in range(m_min, m_max + 1):
                firmas[m] = firma_compas(notas_m[m])
                patrones[m] = patron_vector(notas_m[m])
                dens[m] = len(notas_m[m])

            # z-score de densidad dentro del chart (estructura relativa, independiente de dificultad)
            dens_arr = np.array([dens[m] for m in range(m_min, m_max + 1)], dtype=float)
            mu, sd = dens_arr.mean(), dens_arr.std() + 1e-9
            total_m = m_max - m_min + 1

            # rasgos por compás (danza y audio), con historia para autosemejanza
            desc_d2, desc_d3, desc_a, t_vent = {}, {}, {}, {}
            for m in range(m_min, m_max + 1):
                t0 = float(np.interp(4 * m, beats, tiempos))
                t1 = float(np.interp(4 * (m + 1), beats, tiempos))
                if t1 - t0 < 0.05:
                    t1 = t0 + 0.05
                t_vent[m] = (t0, t1)
                desc_d2[m] = rasgos_danza(info["p2"], info["conf"], info["det"], t0, t1, info["ts"], False)
                desc_d3[m] = rasgos_danza(info["p3"], info["conf"], info["det"], t0, t1, info["ts"], True)
                desc_a[m] = rasgos_audio(info["logmel"], info["onset"], info["rms"], t0, t1, info["ts"])

            def cos_sim(u, v):
                if u is None or v is None:
                    return np.nan
                keys = [k for k in ("vel_munecaI", "vel_munecaD", "vel_tobilloI", "vel_tobilloD",
                                    "vel_caderaI", "vel_caderaD", "vel_codoI", "vel_codoD")
                        if k in u and k in v]
                a = np.array([u[k] for k in keys]); b = np.array([v[k] for k in keys])
                na, nb = np.linalg.norm(a), np.linalg.norm(b)
                return float(np.dot(a, b) / (na * nb + 1e-12)) if na * nb > 0 else np.nan

            def cos_audio(u, v):
                """Similaridad acústica entre compases: decae con la distancia media (dB) entre bandas."""
                if u is None or v is None:
                    return np.nan
                keys = [k for k in u if k.startswith("banda")]
                if not keys:
                    return np.nan
                a = np.array([u[k] for k in keys]); b = np.array([v[k] for k in keys])
                return float(np.exp(-np.mean(np.abs(a - b)) / 10.0))

            for m in range(m_min, m_max + 1):
                if desc_d2[m] is None or desc_a[m] is None:
                    continue
                fila = {"song_id": sid, "chart_id": cid, "medida": m,
                        "pos_relativa": (m - m_min) / max(1, total_m - 1),
                        "dificultad": c.get("difficulty", ""), "nivel": float(c.get("meter", 0)),
                        "dens_raw": dens[m], "dens_z": (dens[m] - mu) / sd,
                        "n_notas_compas": dens[m]}
                f = firmas[m]
                # etiquetas estructurales del chart (firma exacta; raras, se reportan como referencia)
                hist4 = [firmas.get(m - k) for k in (1, 2, 3, 4) if m - k >= m_min]
                hist8 = [firmas.get(m - k) for k in range(1, 9) if m - k >= m_min]
                fila["rep_inmediata"] = int(f != () and f in hist4[:1])
                fila["rep_ventana4"] = int(f != () and f in hist4)
                fila["espejo_ventana8"] = int(f != () and espejo_firma(f) in [g for g in hist8 if g])
                # descriptores estructurales difusos (los que usa la partitura: similitud, no identidad)
                if m - 1 >= m_min:
                    sims_rep = [cos_patron(patrones[m], patrones[m - k]) for k in range(1, 9) if m - k >= m_min]
                    sims_esp = [cos_patron(patrones[m], espejo_pares(patrones[m - k])) for k in range(1, 9) if m - k >= m_min]
                    fila["rep_score"] = float(np.nanmax(sims_rep)) if sims_rep else np.nan
                    fila["espejo_score"] = float(np.nanmax(sims_esp)) if sims_esp else np.nan
                else:
                    fila["rep_score"] = np.nan
                    fila["espejo_score"] = np.nan
                notas = notas_m[m]
                if notas:
                    carriles = np.array([n["lane_number"] for n in notas])
                    izq = int(np.sum(carriles <= 2)); der = int(np.sum(carriles >= 4)); cen = int(np.sum(carriles == 3))
                    fila["balance_izq_der"] = (izq - der) / (izq + der + cen + 1e-9)
                    _, h_lanes = np.unique(carriles, return_counts=True)
                    p = h_lanes / h_lanes.sum()
                    fila["entropia_carriles"] = float(-(p * np.log(p + 1e-12)).sum() / np.log(5))
                    fila["filas_distintas"] = float(len({n["row_index"] for n in notas}))
                else:
                    fila["balance_izq_der"] = 0.0
                    fila["entropia_carriles"] = 0.0
                    fila["filas_distintas"] = 0.0
                # audio
                for k, v in desc_a[m].items():
                    fila[f"a_{k}"] = v
                for k, clave in ((1, "a_sim_m1"), (2, "a_sim_m2"), (4, "a_sim_m4")):
                    fila[clave] = cos_audio(desc_a[m], desc_a.get(m - k))
                # danza 2D y 3D
                for pref, fuente in (("d2_", desc_d2), ("d3_", desc_d3)):
                    d = fuente[m]
                    if d is None:
                        fila = None
                        break
                    for kk, vv in d.items():
                        fila[pref + kk] = vv
                    for k, clave in ((1, pref + "sim_m1"), (2, pref + "sim_m2"), (4, pref + "sim_m4")):
                        fila[clave] = cos_sim(d, fuente.get(m - k))
                if fila is None:
                    continue
                filas.append(fila)

    df = pd.DataFrame(filas)
    df.to_parquet(SALIDA_TABLA, index=False)
    resumen["filas_totales"] = int(len(df))
    resumen["charts_representados"] = int(df["chart_id"].nunique())
    resumen["canciones_con_filas"] = int(df["song_id"].nunique())
    SALIDA_RESUMEN.write_text(json.dumps(resumen, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"Filas: {len(df)}; charts: {df['chart_id'].nunique()}; canciones: {df['song_id'].nunique()}")
    print(f"Guardado: {SALIDA_TABLA}")
    if resumen["problemas"]:
        print("Problemas:", resumen["problemas"])

if __name__ == "__main__":
    construir()
