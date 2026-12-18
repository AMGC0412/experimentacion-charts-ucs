"""Parseo no destructivo de SSC y exportación de eventos de chart.

Cada SSC derivado conserva el encabezado de canción y un único bloque
NOTEDATA. Los archivos fuente se conservan aparte. La tabla de eventos guarda
tanto beat como segundo, para no perder la posición musical original.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
import unicodedata

TAG_RE = re.compile(r"(?im)^[ \t]*#([A-Z0-9_]+)[ \t]*:")
NOTEDATA_RE = re.compile(r"(?im)^[ \t]*#NOTEDATA[ \t]*:[ \t]*;")

NOTE_TYPES = {
    "1": "tap", "2": "hold_start", "3": "hold_end", "4": "roll_start",
    "M": "mine", "L": "lift", "F": "fake", "K": "keysound",
}


@dataclass
class SSCChart:
    source_path: str
    source_index: int
    chart_id: str
    raw_block: str
    song_tags: dict
    chart_tags: dict
    metadata: dict
    events: list[dict]
    timing_status: str
    timing_notes: list[str]


def _decode(path: Path) -> str:
    raw = path.read_bytes()
    for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def _without_comments(text: str) -> str:
    lines = []
    for line in text.splitlines():
        # SSC comment lines and inline chart annotations. Preserve URL-like
        # values unless // is preceded by whitespace.
        if re.match(r"^\s*//", line):
            continue
        line = re.sub(r"\s+//.*$", "", line)
        lines.append(line)
    return "\n".join(lines)


def _tag_map(text: str) -> dict[str, str]:
    clean = _without_comments(text)
    matches = list(TAG_RE.finditer(clean))
    result: dict[str, str] = {}
    for i, match in enumerate(matches):
        name = match.group(1).upper()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(clean)
        value = clean[match.end():end].strip()
        # A tag ends at its semicolon. NOTES is multiline and also ends in a
        # semicolon, which is removed only after the whole block is captured.
        if value.endswith(";"):
            value = value[:-1].rstrip()
        elif ";" in value and name != "NOTES":
            value = value.split(";", 1)[0].strip()
        result[name] = value
    return result


def _pairs(value: str | None, arity: int = 2) -> list[tuple[float, ...]]:
    if not value:
        return []
    out = []
    for item in value.replace("\n", "").split(","):
        bits = [x.strip() for x in item.split("=")]
        if len(bits) < arity:
            continue
        try:
            out.append(tuple(float(x) for x in bits[:arity]))
        except ValueError:
            continue
    return sorted(out, key=lambda x: x[0])


class BeatTimeMap:
    """Convierte beat a segundo con BPM, offset, stop/delay y warp.

    Esta conversión cubre las etiquetas temporales SSC frecuentes. Los casos
    ambiguos se conservan en beat y se marcan para revisión, sin inventar
    tiempos en segundos.
    """
    def __init__(self, tags: dict[str, str]):
        self.bpm = _pairs(tags.get("BPMS"), 2)
        self.stops = dict(_pairs(tags.get("STOPS"), 2))
        self.delays = dict(_pairs(tags.get("DELAYS"), 2))
        self.warps = [(b, b + length) for b, length in _pairs(tags.get("WARPS"), 2)
                      if length > 0]
        self.timesigs = _pairs(tags.get("TIMESIGNATURES"), 3)
        try:
            self.offset = float((tags.get("OFFSET") or "0").strip())
        except ValueError:
            self.offset = 0.0
            self.error = "offset_invalid"
        else:
            self.error = ""
        if not self.bpm or any(value <= 0 for _, value in self.bpm):
            self.error = self.error or "bpm_missing_or_nonpositive"
        for b, _ in self.stops.items():
            if any(a < b < z for a, z in self.warps):
                self.error = self.error or "stop_inside_warp"
        for b, _ in self.delays.items():
            if any(a < b < z for a, z in self.warps):
                self.error = self.error or "delay_inside_warp"

    def _bpm_at_zero(self) -> float:
        before = [v for b, v in self.bpm if b <= 0]
        return before[-1] if before else self.bpm[0][1]

    def is_warped(self, beat: float) -> bool:
        return any(a < beat < z for a, z in self.warps)

    def seconds_at(self, target: float) -> float | None:
        if self.error or target < 0:
            return None
        if target == 0:
            return -self.offset + self.delays.get(0.0, 0.0)
        boundaries = {0.0, float(target)}
        boundaries.update(b for b, _ in self.bpm if 0 < b <= target)
        boundaries.update(b for b in self.stops if 0 < b <= target)
        boundaries.update(b for b in self.delays if 0 < b <= target)
        for a, z in self.warps:
            if 0 < a <= target:
                boundaries.add(a)
            if 0 < z <= target:
                boundaries.add(z)
        points = sorted(boundaries)
        elapsed = -self.offset
        current = 0.0
        bpm = self._bpm_at_zero()
        bpm_at = {}
        for b, v in self.bpm:
            bpm_at[b] = v
        for point in points:
            if point > current:
                span = point - current
                skipped = sum(max(0.0, min(point, z) - max(current, a))
                              for a, z in self.warps)
                elapsed += max(0.0, span - skipped) * 60.0 / bpm
            current = point
            # Delay pauses before notes at its beat; stop pauses after them.
            elapsed += self.delays.get(point, 0.0)
            if point in bpm_at:
                bpm = bpm_at[point]
            if point < target:
                elapsed += self.stops.get(point, 0.0)
        return elapsed

    def measure_beats(self, count: int) -> tuple[list[float], list[str]]:
        changes = self.timesigs or [(0.0, 4.0, 4.0)]
        starts, notes = [], []
        beat = 0.0
        for _ in range(count):
            starts.append(beat)
            applicable = [x for x in changes if x[0] <= beat + 1e-8]
            _, numerator, denominator = applicable[-1] if applicable else (0, 4, 4)
            if denominator <= 0 or numerator <= 0:
                notes.append("timesignature_invalid")
                measure_len = 4.0
            else:
                measure_len = numerator * 4.0 / denominator
            next_beat = beat + measure_len
            if any(beat + 1e-8 < x[0] < next_beat - 1e-8 for x in changes):
                notes.append("timesignature_change_inside_measure")
            beat = next_beat
        return starts, sorted(set(notes))


def _parse_events(notes_text: str, tags: dict[str, str], song_id: str,
                  chart_id: str) -> tuple[list[dict], str, list[str]]:
    clean = _without_comments(notes_text).strip()
    if clean.endswith(";"):
        clean = clean[:-1]
    measures = clean.split(",")
    rows_by_measure = []
    for measure in measures:
        rows = []
        for line in measure.splitlines():
            token = re.sub(r"\s+", "", line).upper()
            if token and re.fullmatch(r"[0-9A-Z]+", token):
                rows.append(token)
        rows_by_measure.append(rows)
    time_map = BeatTimeMap(tags)
    fake_ranges = _pairs(tags.get("FAKES"), 2)
    starts, notes_flags = time_map.measure_beats(len(rows_by_measure))
    events: list[dict] = []
    pending_holds: dict[int, list[dict]] = {}
    note_symbol_counts: dict[str, int] = {}
    lane_count = max((len(row) for block in rows_by_measure for row in block), default=0)
    for measure_index, rows in enumerate(rows_by_measure):
        if not rows:
            continue
        _, numerator, denominator = (0, 4, 4)
        applicable = [x for x in (time_map.timesigs or [(0.0, 4.0, 4.0)])
                      if x[0] <= starts[measure_index] + 1e-8]
        if applicable:
            _, numerator, denominator = applicable[-1]
        measure_beats = numerator * 4.0 / denominator if denominator > 0 else 4.0
        for row_index, row in enumerate(rows):
            beat = starts[measure_index] + (row_index / len(rows)) * measure_beats
            for lane, symbol in enumerate(row):
                if symbol in ("0", "."):
                    continue
                note_symbol_counts[symbol] = note_symbol_counts.get(symbol, 0) + 1
                event = {
                    "song_id": song_id, "chart_id": chart_id,
                    "beat": round(beat, 8),
                    "time_s": None if time_map.is_warped(beat) else time_map.seconds_at(beat),
                    "measure_index": measure_index, "row_index": row_index,
                    "lane_index": lane, "lane_number": lane + 1,
                    "note_symbol": symbol,
                    "note_type": NOTE_TYPES.get(symbol, "unknown"),
                    "hold_id": None, "is_warped": time_map.is_warped(beat),
                    "is_fake": any(a <= beat < a + length for a, length in fake_ranges),
                }
                if symbol in ("2", "4"):
                    hold_id = f"{chart_id}_H{len(events)+1:06d}"
                    event["hold_id"] = hold_id
                    pending_holds.setdefault(lane, []).append(event)
                elif symbol == "3" and pending_holds.get(lane):
                    start_event = pending_holds[lane].pop(0)
                    event["hold_id"] = start_event["hold_id"]
                    start_event["hold_end_beat"] = round(beat, 8)
                    start_event["hold_end_time_s"] = event["time_s"]
                events.append(event)
    for event in events:
        event.setdefault("hold_end_beat", None)
        event.setdefault("hold_end_time_s", None)
    flags = list(notes_flags)
    if not lane_count:
        flags.append("no_note_rows")
    if time_map.error:
        flags.append(time_map.error)
    timing_status = "ok" if not flags else "review"
    # Keep note counts in stable order for manifests and Excel.
    return events, timing_status, sorted(set(flags + [f"note_count_{k}_{v}" for k, v in note_symbol_counts.items()]))


def _safe_token(text: str, fallback: str = "UNKNOWN") -> str:
    value = unicodedata.normalize("NFKD", str(text or ""))
    value = "".join(c for c in value if not unicodedata.combining(c))
    value = re.sub(r"[^A-Za-z0-9]+", "_", value).strip("_").upper()
    return value[:80] or fallback


def _chart_metadata(song_tags: dict[str, str], chart_tags: dict[str, str]) -> dict:
    merged = dict(song_tags)
    merged.update(chart_tags)
    song_type = (song_tags.get("SONGTYPE") or song_tags.get("SONGCATEGORY") or "UNKNOWN").strip()
    song_type_key = re.sub(r"\s+", "", song_type).upper()
    if song_type_key in ("FULLSONG", "FULL_SONG", "FULL-SONG"):
        song_type = "FULL SONG"
    else:
        song_type = song_type.upper() or "UNKNOWN"
    try:
        meter = float((merged.get("METER") or "").strip())
    except ValueError:
        meter = None
    return {
        "song_type": song_type,
        "stepstype": (merged.get("STEPSTYPE") or "UNKNOWN").strip().lower(),
        "chart_name": (merged.get("CHARTNAME") or "").strip(),
        "description": (merged.get("DESCRIPTION") or "").strip(),
        "difficulty": (merged.get("DIFFICULTY") or "UNKNOWN").strip(),
        "meter": meter,
        "credit": (merged.get("CREDIT") or "").strip(),
        "music_tag": (merged.get("MUSIC") or "").strip(),
        "offset": merged.get("OFFSET", song_tags.get("OFFSET", "0")),
        "bpm_tag": merged.get("BPMS", song_tags.get("BPMS", "")),
        "timing_tags": {k: merged.get(k, song_tags.get(k, ""))
                        for k in ("BPMS", "STOPS", "DELAYS", "WARPS", "TIMESIGNATURES", "FAKES")},
    }


def parse_ssc(path: str | Path, song_id: str, chart_id_prefix: str) -> list[SSCChart]:
    """Parse all charts in one SSC. Raises on files with no extractable chart."""
    path = Path(path)
    text = _decode(path)
    markers = list(NOTEDATA_RE.finditer(text))
    if markers:
        global_text = text[:markers[0].start()]
        blocks = [text[m.start():(markers[i + 1].start() if i + 1 < len(markers) else len(text))]
                  for i, m in enumerate(markers)]
    else:
        notes_tags = list(re.finditer(r"(?im)^[ \t]*#NOTES[ \t]*:", text))
        if not notes_tags:
            raise ValueError(f"no se encontró #NOTEDATA ni #NOTES en {path}")
        # Legacy SSC variant: one or more #NOTES sections, each stays intact.
        global_text = text[:notes_tags[0].start()]
        blocks = [text[m.start():(notes_tags[i + 1].start() if i + 1 < len(notes_tags) else len(text))]
                  for i, m in enumerate(notes_tags)]
    song_tags = _tag_map(global_text)
    charts = []
    for ordinal, block in enumerate(blocks, 1):
        chart_tags = _tag_map(block)
        merged_timing = dict(song_tags)
        merged_timing.update(chart_tags)
        metadata = _chart_metadata(song_tags, chart_tags)
        chart_id = f"{chart_id_prefix}_C{ordinal:03d}"
        events, timing_status, timing_notes = _parse_events(
            chart_tags.get("NOTES", ""), merged_timing, song_id, chart_id)
        charts.append(SSCChart(str(path), ordinal, chart_id, block, song_tags,
                               chart_tags, metadata, events,
                               timing_status, timing_notes))
    return charts


def write_single_chart(chart: SSCChart, header: str, output_path: str | Path) -> Path:
    """Write one chart with its original song-level header."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = header.rstrip() + "\n\n" + chart.raw_block.strip() + "\n"
    out.write_text(payload, encoding="utf-8", newline="\n")
    parsed_markers = len(list(NOTEDATA_RE.finditer(payload)))
    if parsed_markers not in (0, 1):
        raise ValueError(f"el SSC derivado tiene {parsed_markers} bloques NOTEDATA: {out}")
    return out


def get_header(path: str | Path) -> str:
    text = _decode(Path(path))
    marker = NOTEDATA_RE.search(text)
    if marker:
        return text[:marker.start()]
    notes = re.search(r"(?im)^[ \t]*#NOTES[ \t]*:", text)
    return text[:notes.start()] if notes else text


def chart_output_relative(metadata: dict, chart_id: str) -> Path:
    """Mode/type/difficulty layout while retaining a deterministic file name."""
    song_type = _safe_token(metadata.get("song_type"), "UNKNOWN_TYPE")
    stepstype = _safe_token(metadata.get("stepstype"), "UNKNOWN_MODE")
    difficulty = _safe_token(metadata.get("difficulty"), "UNKNOWN_DIFFICULTY")
    meter = metadata.get("meter")
    level = f"LV{meter:g}" if isinstance(meter, (int, float)) else "LV_UNKNOWN"
    return Path("charts") / song_type / stepstype / difficulty / level / f"{chart_id}.ssc"

