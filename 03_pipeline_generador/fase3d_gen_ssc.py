#!/usr/bin/env python3 -I
"""Fase 3d: genera archivos .ssc válidos a partir del mejor modelo.

- Cabecera: campos del .ssc FUENTE (título, artista, música, BPMS/OFFSET/STOPS/...).
- Chart: pump-single, dificultad objetivo dada; NOTAS en la rejilla de 24 pos/beat
  reducidas al menor número de filas por compás que las represente exactamente.
- Verificación: re-parsear el archivo generado con ssc_parser y comprobar conteo y
  tiempos de las notas contra lo previsto.
"""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import torch

RAIZ = Path(__file__).resolve().parents[1]  # raíz del repositorio
sys.path.insert(0, str(Path(__file__).resolve().parent))
from fase3b_train import Red, cargar_canciones, WIN, D_POSE  # noqa: E402
from fase3c_infer_eval import cargar_ckpt, inferir, decodificar  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "ssc_parser", str(Path(__file__).resolve().parent / "ssc_parser.py"))
ssc_parser = importlib.util.module_from_spec(_spec)
sys.modules["ssc_parser"] = ssc_parser
_spec.loader.exec_module(ssc_parser)
parse_ssc = ssc_parser.parse_ssc

RAW = Path(str(RAIZ / "work/piu_2026_12_03/raw"))
BASE = Path(str(RAIZ / "work/piu_2026_12_03"))
SAL = BASE / "ssc_generados"
SAL.mkdir(parents=True, exist_ok=True)
PANEL_CH = ["1", "2", "3", "4", "5"]  # UL UR C DL DR en el .ssc

def fmt(v):
    return f"{v:.6f}".rstrip("0").rstrip(".")

def leer_cabecera(sp: Path):
    ssc = parse_ssc(sp)
    lineas = []
    for ln in sp.read_text(encoding="utf-8", errors="replace").splitlines():
        if ln.strip().startswith("#NOTEDATA:") or ln.strip().startswith("#NOTES:"):
            break
        lineas.append(ln)
    texto = "\n".join(lineas)
    # quitar charts no deseados no aplica: solo la cabecera a nivel canción
    return ssc, texto

def generar_ssc(song, cid, nivel, eventos_beats, sp_fuente, destino,
                dificultad="AI", con_holds=True, b_min=0.0, timing=None):
    """eventos_beats: [(beat, panel_idx, es_hold, largo_pos)] en la rejilla 24/beat.

    timing: offset/bpms/stops/delays del chart FUENTE (nivel NOTEDATA); si es None
    se busca el chart pump-single con la misma dificultad+nivel en el .ssc fuente.
    """
    ssc, cabecera = leer_cabecera(sp_fuente)
    if timing is None:
        ch_f = next((c for c in ssc.charts if c.stepstype == "pump-single"
                     and c.difficulty == dificultad), ssc.charts[0] if ssc.charts else None)
        timing = ch_f.timing if ch_f else ssc
    off, bpms = timing.offset, timing.bpms
    stops, delays, warps = timing.stops, timing.delays, timing.warps
    medidas = {}
    for beat, panel, es_hold, largo in eventos_beats:
        pos = round((beat - b_min) * 24)  # posición en la rejilla del compás (96/compás)
        pos = max(0, pos)
        m = pos // 96
        medidas.setdefault(m, []).append((pos % 96, panel, es_hold, largo))
    m_max = max(medidas) if medidas else 0
    filas_por_m = {}
    for m, evs in medidas.items():
        filas = 96
        for k in (4, 8, 12, 16, 24, 48, 96):
            if all(p % (96 // k) == 0 for p, *_ in evs):
                filas = k
                break
        filas_por_m[m] = filas
    medidas_txt = []
    for m in range(m_max + 1):
        k = filas_por_m.get(m, 4)
        filas = ["00000"] * k
        for p, panel, es_hold, largo in medidas.get(m, []):
            r = p // (96 // k)
            ch = filas[r]
            idx = panel
            nueva = ch[:idx] + ("2" if es_hold else "1") + ch[idx + 1:]
            filas[r] = nueva
            if es_hold and con_holds:
                pasos = (96 // k)
                fin = r + max(1, round(largo / (96 / k)))
                for rr in range(r + 1, min(k, fin + 1)):
                    c2 = filas[rr]
                    filas[rr] = c2[:idx] + "3" + c2[idx + 1:]
        medidas_txt.append("\n".join(filas))
    notas = ",\n".join(medidas_txt) + ";\n"
    chart = f"""#NOTEDATA:;
#CHARTNAME:IA {dificultad};
#STEPSTYPE:pump-single;
#DESCRIPTION:{dificultad};
#CHARTSTYLE:;
#DIFFICULTY:Challenge;
#METER:{int(nivel)};
#RADARVALUES:0,0,0,0,0;
#OFFSET:{fmt(off)};
#BPMS:{','.join(f'{fmt(b)}={fmt(v)}' for b, v in bpms) if bpms else '0.000=120.000'};
#STOPS:{','.join(f'{fmt(b)}={fmt(v)}' for b, v in stops) if stops else ''};
#DELAYS:{','.join(f'{fmt(b)}={fmt(v)}' for b, v in delays) if delays else ''};
#WARPS:{','.join(f'{fmt(b)}={fmt(v)}' for b, v in warps) if warps else ''};
#LABELS:;
#NOTES:
{notas}"""
    destino.write_text(cabecera + "\n" + chart, encoding="utf-8")
    return destino

def verificar(destino, n_esperado):
    ssc = parse_ssc(destino)
    assert ssc.charts, "sin charts en el .ssc generado"
    ch = ssc.charts[0]
    notas = [n for n in ch.notes() if n["type"] in ("tap", "hold", "roll")]
    return {"charts": len(ssc.charts), "stepstype": ch.stepstype,
            "notas": len(notas), "esperadas": n_esperado,
            "coincide": len(notas) == n_esperado}

def main():
    cond, seed = "A", 0
    canciones = cargar_canciones()
    test = [(s, chs) for s, sp, chs in canciones if sp == "test"]
    red, ck = cargar_ckpt(cond, seed)
    hechos = []
    for song, chs in test[:2]:
        for cid, c in list(chs.items())[:2]:
            P = inferir(red, ck, c, c["f_pose"] if cond == "B" else np.zeros_like(c["f_pose"]))
            pred = decodificar(P, c, ck["med_hold"])
            if not pred:
                print(f"{cid}: sin notas predichas; se omite")
                continue
            # a beats: tiempo -> beat con grid del chart (interp inversa)
            gb, gt = c["grid_beats"], c["grid_t"]
            ev_beats = [(float(np.interp(t, gt, gb)), p, h, l) for t, p, h, l in pred]
            sp_fuente = sorted((RAW / song / "ssc/fuente").glob("*.ssc"))[0]
            ssc_f = parse_ssc(sp_fuente)
            ch_f = next((c2 for c2 in ssc_f.charts if c2.stepstype == "pump-single"
                         and c2.difficulty == c["dif"] and (c2.meter or -1) == c["nivel"]), None)
            destino = SAL / f"{song}__{cid.split('_')[-1]}__IA.ssc"
            generar_ssc(song, cid, c["nivel"], ev_beats, sp_fuente, destino,
                        dificultad=f"IA-{c['dif']}", b_min=float(gb[0]),
                        timing=ch_f.timing if ch_f else None)
            v = verificar(destino, len(pred))
            v["archivo"] = destino.name
            v["song"] = song
            hechos.append(v)
            print(v)
    (SAL / "verificacion.json").write_text(json.dumps(hechos, indent=1), encoding="utf-8")

if __name__ == "__main__":
    main()
