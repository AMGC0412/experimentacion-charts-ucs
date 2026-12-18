"""Reproducible descriptive EDA for Chapter 4 from the frozen v3 manifest.

The script uses one row per song for continuous correlations (n=108), and
chart rows for categorical association (n=537). It never changes the model
inputs or the frozen training/evaluation data.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, shapiro


LABELS = {
    "duration_s": "Duración de la canción (s)",
    "rms_mean": "RMS medio (escala logarítmica)",
    "spectral_flux_mean": "Flujo espectral medio",
    "tempo_bpm_median": "Tempo mediano (BPM)",
    "pose_activity": "Actividad cinemática 2D",
    "mean_meter": "Nivel numérico medio",
    "heads_per_min": "Cabezas por minuto (promedio por chart)",
}


def _v_cramer(table: pd.DataFrame) -> float:
    observed = table.to_numpy(dtype=float)
    n = observed.sum()
    r, k = observed.shape
    if n <= 1 or min(r, k) < 2:
        return float("nan")
    chi2 = chi2_contingency(observed, correction=False)[0]
    phi2 = chi2 / n
    phi2_corr = max(0.0, phi2 - ((k - 1) * (r - 1)) / (n - 1))
    r_corr = r - ((r - 1) ** 2) / (n - 1)
    k_corr = k - ((k - 1) ** 2) / (n - 1)
    denom = min(k_corr - 1, r_corr - 1)
    return float(np.sqrt(phi2_corr / denom)) if denom > 0 else float("nan")


def _vif_matrix(frame: pd.DataFrame) -> pd.DataFrame:
    x = frame.astype(float).to_numpy()
    x = (x - x.mean(axis=0)) / x.std(axis=0, ddof=0)
    rows = []
    for i, name in enumerate(frame.columns):
        y = x[:, i]
        other = np.delete(x, i, axis=1)
        design = np.column_stack([np.ones(len(x)), other])
        pred = design @ np.linalg.lstsq(design, y, rcond=None)[0]
        ss_res = float(np.sum((y - pred) ** 2))
        ss_tot = float(np.sum((y - y.mean()) ** 2))
        r2 = 1.0 - ss_res / ss_tot if ss_tot else 1.0
        vif = float("inf") if 1.0 - r2 <= 1e-12 else 1.0 / (1.0 - r2)
        rows.append({"variable": name, "vif": vif, "r_squared_auxiliary": r2})
    return pd.DataFrame(rows)


def _load_song_table(root: Path, manifest: dict) -> pd.DataFrame:
    chart_rows: dict[str, list[dict]] = {}
    for chart in manifest["charts"]:
        with (root / chart["truth_path"].replace("\\", "/")).open(encoding="utf-8") as f:
            events = json.load(f)
        chart_rows.setdefault(chart["song_id"], []).append(
            {"meter": float(chart["meter"]), "heads": len(events)}
        )

    rows = []
    for song in manifest["songs"]:
        with np.load(root / song["feature_path"].replace("\\", "/"), allow_pickle=False) as z:
            audio = z["audio"]
            pose = z["pose"]
            times = z["times"].astype(float)
            beats = z["beats"].astype(float)
        # Audio columns 240:244 are the preserved RMS and three flux channels.
        # Pose layout: 60:70 are joint speeds; 107:117 are availability flags.
        rms = audio[:, 240]
        flux = audio[:, 241:244]
        valid = pose[:, 107:117] > 0.5
        speed = pose[:, 60:70]
        usable_speed = speed[valid]
        bpm = np.diff(beats) / np.maximum(np.diff(times), 1e-8) * 60.0
        charts = chart_rows.get(song["song_id"], [])
        duration = float(song["duration_s"])
        per_chart_density = [c["heads"] / duration * 60.0 for c in charts] if duration > 0 else []
        rows.append({
            "song_id": song["song_id"],
            "artist_group": song["artist_group"],
            "duration_s": duration,
            "rms_mean": float(np.mean(rms)),
            "spectral_flux_mean": float(np.mean(flux)),
            "tempo_bpm_median": float(np.median(bpm[np.isfinite(bpm)])),
            "pose_activity": float(np.mean(usable_speed)) if usable_speed.size else 0.0,
            "mean_meter": float(np.mean([c["meter"] for c in charts])) if charts else np.nan,
            "heads_per_min": float(np.mean(per_chart_density)) if per_chart_density else np.nan,
            "chart_count": len(charts),
        })
    return pd.DataFrame(rows)


def _save_figures(song: pd.DataFrame, charts: pd.DataFrame, out: Path) -> None:
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 9})
    variables = list(LABELS)
    fig, axes = plt.subplots(4, 4, figsize=(12, 9))
    for i, var in enumerate(variables):
        r, c = divmod(i, 2)
        axh, axb = axes[r, c * 2], axes[r, c * 2 + 1]
        vals = song[var].dropna().to_numpy()
        axh.hist(vals, bins="auto", color="#3979A8", edgecolor="white", alpha=.9)
        axh.set_title(LABELS[var])
        axh.set_ylabel("Canciones" if i == 0 else "")
        axb.boxplot(vals, orientation="horizontal", widths=.55, patch_artist=True,
                    boxprops={"facecolor": "#8BB8D6", "edgecolor": "#31566F"},
                    medianprops={"color": "#A83232", "linewidth": 1.5},
                    flierprops={"marker": "o", "markersize": 2.5, "alpha": .45})
        axb.set_title(f"Caja · n={len(vals)}")
        axb.set_yticks([])
        axb.set_xlabel("Valor")
    for j in range(len(variables), 8):
        r, c = divmod(j, 2)
        axes[r, c * 2].axis("off")
        axes[r, c * 2 + 1].axis("off")
    fig.suptitle("Distribución de resúmenes por canción y del nivel medio", y=.995, fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, .975))
    fig.savefig(out / "eda_univariada_v3.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    corr_vars = ["duration_s", "rms_mean", "spectral_flux_mean", "tempo_bpm_median",
                 "pose_activity", "mean_meter", "heads_per_min"]
    labels = [LABELS[x] for x in corr_vars]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2))
    short_labels = ["Duración", "RMS", "Flujo", "Tempo", "Movimiento", "Nivel", "Cabezas/min"]
    for ax, method in zip(axes, ("pearson", "spearman")):
        corr = song[corr_vars].corr(method=method).to_numpy()
        im = ax.imshow(corr, vmin=-1, vmax=1, cmap="RdBu_r", aspect="auto")
        ax.set_xticks(range(len(labels)), short_labels, rotation=45, ha="right")
        ax.set_yticks(range(len(labels)), short_labels)
        ax.set_title("Pearson" if method == "pearson" else "Spearman")
        for y in range(corr.shape[0]):
            for x in range(corr.shape[1]):
                ax.text(x, y, f"{corr[y, x]:.2f}", ha="center", va="center",
                        fontsize=7, color="black")
        ax.tick_params(axis="both", labelsize=8)
    fig.subplots_adjust(left=.14, right=.91, bottom=.25, top=.84, wspace=.42)
    cax = fig.add_axes([.935, .29, .018, .48])
    fig.colorbar(im, cax=cax, label="Coeficiente")
    fig.suptitle("Asociaciones exploratorias entre resúmenes por canción (n = 108)", y=.99)
    fig.savefig(out / "correlacion_pearson_spearman_v3.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    cat_vars = ["difficulty", "song_type", "has_hold"]
    cat_labels = ["Categoría de dificultad", "Formato SSC", "Incluye hold"]
    matrix = np.eye(len(cat_vars))
    for i in range(len(cat_vars)):
        for j in range(i + 1, len(cat_vars)):
            table = pd.crosstab(charts[cat_vars[i]], charts[cat_vars[j]])
            matrix[i, j] = matrix[j, i] = _v_cramer(table)
    fig, ax = plt.subplots(figsize=(6.4, 5.2), layout="constrained")
    im = ax.imshow(matrix, vmin=0, vmax=1, cmap="YlGnBu", aspect="auto")
    ax.set_xticks(range(len(cat_labels)), cat_labels, rotation=35, ha="right")
    ax.set_yticks(range(len(cat_labels)), cat_labels)
    for y in range(matrix.shape[0]):
        for x in range(matrix.shape[1]):
            ax.text(x, y, "—" if x == y else f"{matrix[y, x]:.2f}",
                    ha="center", va="center", color="black")
    fig.colorbar(im, ax=ax, shrink=.78, label="V de Cramér corregido")
    ax.set_title("Asociación entre metadatos categóricos de charts (n = 537)")
    fig.savefig(out / "cramers_v_v3.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def run(root: str | Path | None = None) -> dict:
    root = Path(root) if root else Path(__file__).resolve().parents[1]
    manifest = json.loads((root / "data/manifest.json").read_text(encoding="utf-8"))
    summary = json.loads((root / "data/preparation_summary.json").read_text(encoding="utf-8"))
    songs_meta = pd.DataFrame(manifest["songs"])
    charts = pd.DataFrame(manifest["charts"])
    song = _load_song_table(root, manifest)
    chart_truth = {}
    all_events = []
    for chart in manifest["charts"]:
        with (root / chart["truth_path"].replace("\\", "/")).open(encoding="utf-8") as f:
            events = json.load(f)
        chart_truth[chart["chart_id"]] = events
        all_events.extend((chart["song_id"], chart["chart_id"], e) for e in events)
    charts["has_hold"] = charts["chart_id"].map(
        lambda cid: any(bool(e.get("hold")) for e in chart_truth[cid])
    )

    out = root / "results/analysis_chapter4"
    assets = root / "tesis/assets/experimento_v3"
    out.mkdir(parents=True, exist_ok=True)
    assets.mkdir(parents=True, exist_ok=True)

    continuous = list(LABELS)
    descriptives = song[continuous].describe(percentiles=[.25, .5, .75]).T
    descriptives["iqr"] = descriptives["75%"] - descriptives["25%"]
    outlier_counts = {}
    for var in continuous:
        q1, q3 = song[var].quantile([.25, .75])
        lo, hi = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
        outlier_counts[var] = int(((song[var] < lo) | (song[var] > hi)).sum())
    descriptives["iqr_outliers_retained"] = pd.Series(outlier_counts)
    descriptives.index.name = "variable"
    descriptives.to_csv(out / "univariate_descriptives.csv", encoding="utf-8-sig")

    pearson = song[continuous].corr(method="pearson")
    spearman = song[continuous].corr(method="spearman")
    pearson.to_csv(out / "correlation_pearson.csv", encoding="utf-8-sig")
    spearman.to_csv(out / "correlation_spearman.csv", encoding="utf-8-sig")

    categorical = ["difficulty", "song_type", "has_hold"]
    categorical_tables = {}
    cramers = pd.DataFrame(np.eye(len(categorical)), index=categorical, columns=categorical)
    for i, a in enumerate(categorical):
        for b in categorical[i + 1:]:
            tab = pd.crosstab(charts[a], charts[b], dropna=False)
            cramers.loc[a, b] = cramers.loc[b, a] = _v_cramer(tab)
            categorical_tables[f"{a}_by_{b}"] = tab.to_dict()
    cramers.to_csv(out / "cramers_v_corrected.csv", encoding="utf-8-sig")

    normality = []
    for var in continuous:
        vals = song[var].dropna().to_numpy(dtype=float)
        stat, pvalue = shapiro(vals)
        normality.append({"variable": var, "n": len(vals), "shapiro_w": float(stat),
                          "p_value": float(pvalue), "reject_normality_alpha_0_05": bool(pvalue < .05)})
    normality = pd.DataFrame(normality)
    normality.to_csv(out / "normality_shapiro.csv", index=False, encoding="utf-8-sig")

    predictors = ["duration_s", "rms_mean", "spectral_flux_mean", "tempo_bpm_median", "pose_activity", "mean_meter"]
    vif = _vif_matrix(song[predictors].dropna())
    vif.to_csv(out / "vif_summary_features.csv", index=False, encoding="utf-8-sig")

    exclusions = manifest.get("exclusions", [])
    duplicate_audio = int(songs_meta["source_hashes"].map(lambda h: h["audio"]).duplicated().sum())
    duplicate_pose = int(songs_meta["source_hashes"].map(lambda h: h["pose"]).duplicated().sum())
    event_hashes = charts["source_events_sha256"]
    label_hashes = charts["label_sha256"]
    quality = pd.read_csv(root / "data/quality.csv")
    finite_feature_files = 0
    nonfinite_values = 0
    for entry in manifest["songs"]:
        with np.load(root / entry["feature_path"].replace("\\", "/"), allow_pickle=False) as z:
            ok = all(np.isfinite(z[k]).all() for k in ("audio", "pose", "rhythm", "times", "beats"))
            finite_feature_files += int(ok)
            nonfinite_values += sum(int((~np.isfinite(z[k])).sum()) for k in ("audio", "pose", "rhythm", "times", "beats"))
    issue_totals: dict[str, int] = {}
    for chart in manifest["charts"]:
        for name, count in (chart.get("issues") or {}).items():
            issue_totals[name] = issue_totals.get(name, 0) + int(count)

    trace = pd.DataFrame([
        {"incidencia": "Candidatos sin fuentes completas", "detectados": sum(e["reason"] == "pending_source" for e in exclusions),
         "tratamiento": "Excluidos de la población elegible; conservados en el registro de exclusiones."},
        {"incidencia": "Cobertura de pose original < 0.90", "detectados": sum(e["reason"] == "original_pose_coverage_below_0.90" for e in exclusions),
         "tratamiento": "Canción excluida antes de fijar la muestra; cobertura 0.8334."},
        {"incidencia": "Audios con SHA-256 duplicado", "detectados": duplicate_audio,
         "tratamiento": "Comprobados por hash; no se removieron duplicados."},
        {"incidencia": "Poses con SHA-256 duplicado", "detectados": duplicate_pose,
         "tratamiento": "Comprobados por hash; no se removieron duplicados."},
        {"incidencia": "Valores no finitos en rasgos derivados", "detectados": nonfinite_values,
         "tratamiento": "Se verificaron 108 archivos de rasgos; no se imputaron valores no finitos."},
        {"incidencia": "Formato SSC etiquetado UNKNOWN", "detectados": int((charts.song_type == "UNKNOWN").sum()),
         "tratamiento": "Se conserva como categoría explícita; no se infiere ni usa como entrada del modelo."},
        {"incidencia": "Atípicos IQR por resumen", "detectados": int(sum(outlier_counts.values())),
         "tratamiento": "Conteo con posible solapamiento entre variables; marcados para inspección y retenidos."},
    ])
    trace.to_csv(out / "cleaning_traceability.csv", index=False, encoding="utf-8-sig")

    profile = {
        "candidate_songs": len(manifest["songs"]) + len(exclusions),
        "source_complete_before_pose_filter": len(manifest["songs"]) + sum(e["reason"] == "original_pose_coverage_below_0.90" for e in exclusions),
        "eligible_songs": len(manifest["songs"]),
        "charts_pump_single": len(charts),
        "artist_groups": songs_meta["artist_group"].nunique(),
        "charts_by_song_type": charts["song_type"].value_counts().to_dict(),
        "charts_by_difficulty": charts["difficulty"].value_counts().to_dict(),
        "meter_min": float(charts["meter"].min()), "meter_max": float(charts["meter"].max()),
        "meter_median": float(charts["meter"].median()), "meter_iqr": float(charts["meter"].quantile(.75)-charts["meter"].quantile(.25)),
        "duration_median_s": float(songs_meta["duration_s"].median()),
        "duration_iqr_s": float(songs_meta["duration_s"].quantile(.75)-songs_meta["duration_s"].quantile(.25)),
        "audio_hash_duplicates": duplicate_audio,
        "pose_hash_duplicates": duplicate_pose,
        "chart_event_hash_duplicates": int(event_hashes.duplicated().sum()),
        "chart_label_hash_duplicates": int(label_hashes.duplicated().sum()),
        "nonfinite_feature_values": nonfinite_values,
        "finite_feature_files": finite_feature_files,
        "quality_mean": quality.mean(numeric_only=True).to_dict(),
        "annotation_issue_totals": issue_totals,
        "categorical_contingencies": categorical_tables,
        "summary_metrics_note": summary.get("issues", {}),
    }
    (out / "profile_summary.json").write_text(json.dumps(profile, ensure_ascii=False, indent=2), encoding="utf-8")
    song.to_csv(out / "song_level_eda.csv", index=False, encoding="utf-8-sig")
    _save_figures(song, charts, assets)

    console = [
        f"Auditoría del manifiesto: {profile['candidate_songs']} candidatos, {profile['source_complete_before_pose_filter']} con fuentes completas, {len(exclusions)} exclusiones registradas.",
        f"Muestra congelada: {profile['eligible_songs']} canciones, {profile['charts_pump_single']} charts y {profile['artist_groups']} grupos de artista.",
        f"Nivel numérico: {profile['meter_min']:.0f}–{profile['meter_max']:.0f}; mediana={profile['meter_median']:.1f}; IQR={profile['meter_iqr']:.1f}.",
        f"Formato SSC: {profile['charts_by_song_type']}; etiquetas de dificultad descriptivas (no usadas como entrada categórica).",
        f"Duplicados audio/pose/eventos/labels: {duplicate_audio}/{duplicate_pose}/{profile['chart_event_hash_duplicates']}/{profile['chart_label_hash_duplicates']}; valores no finitos={nonfinite_values}.",
        f"Fuentes de audio/pose: {profile['finite_feature_files']} archivos de rasgos finitos de {len(manifest['songs'])}; problemas de etiqueta contabilizados={issue_totals}.",
        "Correlaciones Pearson/Spearman calculadas sobre resúmenes de canción (n=108); Cramér sobre charts (n=537), descriptivo y con agrupación por canción.",
        "VIF usa seis resúmenes continuos por canción (incluido nivel medio); no se aplica a los 244 canales acústicos ni a los 127 canales de pose.",
        f"IQR 1.5×: conteos por resumen={outlier_counts}; extremos retenidos.",
        f"Resultados: {out}; figuras: {assets}.",
    ]
    return {"profile": profile, "song_table": song, "trace": trace, "normality": normality,
            "vif": vif, "cramers": cramers, "console": "\n".join(console)}


if __name__ == "__main__":
    print(run()["console"])
