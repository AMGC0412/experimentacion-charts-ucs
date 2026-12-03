#!/usr/bin/env python3 -I
"""Parser de .ssc (StepMania SSC, formato NOTEDATA) reconstruido tras perderse
el original (scripts/piu_2026-12-01/). Interfaz idéntica a la usada por las
fases 1b/3a/3d/4d/5x:
  parse_ssc(path) -> SSC con .charts; Chart con .stepstype, .difficulty,
  .meter, .timing (.offset/.bpms/.stops/.delays/.warps) y .notes() ->
  [{"beat","second","panel","type"}] (tap/hold/roll; colas y minas omitidas).
Fórmula calibrada contra los events jsonl del toolchain (residuo 0.0000):
  second(beat) = -offset + integral(60/bpm) por segmentos de #BPMS.
"""
from pathlib import Path

PANELS_SINGLE = ["UL", "UR", "C", "DL", "DR"]  # columnas 0..4 del pump-single
PANELS_DOUBLE = ["UL", "UR", "C", "DL", "DR", "UL2", "UR2", "C2", "DL2", "DR2"]

class Timing:
    def __init__(self, offset=0.0, bpms=None, stops=None, delays=None, warps=None):
        self.offset = float(offset)
        self.bpms = sorted(bpms or [(0.0, 120.0)])
        self.stops = stops or []
        self.delays = delays or []
        self.warps = warps or []

    def segundo(self, beat):
        t = -self.offset
        prev_b, prev_v = 0.0, self.bpms[0][1]
        for b, v in self.bpms[1:] + [(float("inf"), 0.0)]:
            if beat <= b:
                return t + (beat - prev_b) * 60.0 / prev_v
            t += (b - prev_b) * 60.0 / prev_v
            prev_b, prev_v = b, v
        return t + (beat - prev_b) * 60.0 / prev_v

def _parse_valores(txt):
    """'#BPMS:0=162,32=170;' -> [(0.0,162.0),(32.0,170.0)]"""
    out = []
    for par in (txt or "").split(","):
        par = par.strip()
        if not par or "=" not in par:
            continue
        b, v = par.split("=", 1)
        try:
            out.append((float(b), float(v)))
        except ValueError:
            continue
    return out

class Chart:
    def __init__(self, stepstype, difficulty, meter, timing, measures, description=""):
        self.stepstype = stepstype
        self.difficulty = difficulty
        self.meter = meter
        self.timing = timing
        self.measures = measures  # lista de medidas; cada medida = lista de filas
        self.description = description

    def notes(self):
        out = []
        panel_names = PANELS_SINGLE if self.stepstype == "pump-single" else PANELS_DOUBLE
        for m, filas in enumerate(self.measures):
            R = len(filas)
            if R == 0:
                continue
            for r, fila in enumerate(filas):
                beat = 4.0 * m + 4.0 * r / R
                for i, ch in enumerate(fila):
                    if ch == "1":
                        tipo = "tap"
                    elif ch in "24":
                        tipo = "hold" if ch == "2" else "roll"
                    else:
                        continue
                    panel = panel_names[i] if i < len(panel_names) else f"c{i}"
                    out.append({"beat": beat, "second": self.timing.segundo(beat),
                                "panel": panel, "type": tipo, "measure": m, "row": r})
        return out

class SSC:
    def __init__(self, timing):
        self.timing = timing  # timing a nivel canción (fallback)
        self.offset = timing.offset
        self.bpms = timing.bpms
        self.stops = timing.stops
        self.delays = timing.delays
        self.warps = timing.warps
        self.charts = []

def parse_ssc(ruta):
    texto = Path(ruta).read_text(encoding="utf-8", errors="replace")
    lineas = texto.splitlines()
    # canción
    song = Timing()
    charts = []
    cur = None
    en_notas = False
    medidas_txt = []

    def cerrar_chart():
        nonlocal cur, medidas_txt
        if cur is None:
            return
        medidas = [[]]
        for ln in medidas_txt:
            ln = ln.split("//")[0].strip()
            if not ln or ln == ";":
                continue
            if ln.endswith(","):
                ln = ln[:-1].strip()
                if ln:
                    medidas[-1].append(ln)
                medidas.append([])
                continue
            medidas[-1].append(ln)
        cur.measures = [m for m in medidas if m]
        charts.append(cur)
        cur, medidas_txt = None, []

    i = 0
    while i < len(lineas):
        ln = lineas[i].strip()
        if en_notas:
            if ln.startswith(";"):
                cerrar_chart()
                en_notas = False
            elif ln.startswith("#") and not any(c in ln for c in "0123456789"):
                # atributo tras empezar notas: fin de datos (raro)
                cerrar_chart()
                en_notas = False
                continue  # reprocesar la línea
            else:
                if ln:
                    medidas_txt.append(ln)
            i += 1
            continue
        if ln.startswith("//"):
            i += 1
            continue
        if ln.upper().startswith("#NOTEDATA"):
            cerrar_chart()
            cur = Chart("dance-single", "Edit", 1, Timing(song.offset, list(song.bpms),
                                                          list(song.stops), list(song.delays),
                                                          list(song.warps)), [])
            i += 1
            continue
        if ln.upper().startswith("#NOTES"):
            if cur is None:
                # formato SM clásico: #NOTES:stepstype:desc:difficulty:meter:radar:
                partes = ln.split(":")
                st = partes[1].strip() if len(partes) > 1 else "dance-single"
                dif = partes[3].strip() if len(partes) > 3 else "Edit"
                met = partes[4].strip() if len(partes) > 4 else "1"
                cur = Chart(st, dif, float(met or 1), Timing(), [], "")
            en_notas = True
            i += 1
            continue
        if ln.startswith("#") and ":" in ln:
            clave, valor = ln[1:].split(":", 1)
            valor = valor.rstrip(";").strip()
            clave = clave.upper()
            destino = cur.timing if cur is not None else song
            if clave == "STEPSTYPE" and cur is not None:
                cur.stepstype = valor
            elif clave in ("DIFFICULTY", "CHARTNAME") and cur is not None:
                cur.difficulty = valor
            elif clave == "DESCRIPTION" and cur is not None:
                cur.description = valor
            elif clave == "METER" and cur is not None:
                try:
                    cur.meter = float(valor)
                except ValueError:
                    cur.meter = 1
            elif clave == "OFFSET":
                try:
                    destino.offset = float(valor)
                except ValueError:
                    pass
            elif clave == "BPMS":
                v = _parse_valores(valor)
                if v:
                    destino.bpms = v
            elif clave == "STOPS":
                destino.stops = _parse_valores(valor)
            elif clave == "DELAYS":
                destino.delays = _parse_valores(valor)
            elif clave == "WARPS":
                destino.warps = _parse_valores(valor)
        i += 1
    cerrar_chart()
    ssc = SSC(song)
    ssc.charts = charts
    return ssc
