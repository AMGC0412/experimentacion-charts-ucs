// Informe: Mejora del modelo con el arsenal técnico (features v2) — DATASET2
// Salida: ./download/Informe_Mejora_Modelo_Arsenal_Tecnico.docx
const {
  Document, Packer, Paragraph, TextRun, Table, TableRow, TableCell,
  ImageRun, PageBreak, Header, Footer, PageNumber, NumberFormat,
  AlignmentType, HeadingLevel, WidthType, BorderStyle, ShadingType,
  TableOfContents, SectionType, TableLayoutType,
} = require("docx");
const fs = require("fs");
const path = require("path");

const BASE = "work/dataset2_2026-12-03";
const SALIDA = "download/Informe_Mejora_Modelo_Arsenal_Tecnico.docx";

const res = JSON.parse(fs.readFileSync(path.join(BASE, "resultados_mejora_v2.json"), "utf8"));
const nps = JSON.parse(fs.readFileSync(path.join(BASE, "resultados_nps_condicionado.json"), "utf8"));

const OBJ = ["dens_z", "rep_score", "espejo_score"];
const NOMBRES = { dens_z: "Densidad (z)", rep_score: "Repetición", espejo_score: "Espejo" };
const f3 = (x) => (x >= 0 ? "+" : "") + x.toFixed(3);
const f4 = (x) => (x >= 0 ? "+" : "") + x.toFixed(4);
const fN = (x) => x.toLocaleString("es-PE");

// paleta DM-1 (Deep Cyan)
const P = {
  bg: "162235", accent: "37DCF2",
  cover: { titleColor: "FFFFFF", subtitleColor: "B0B8C0", metaColor: "90989F", footerColor: "687078" },
  table: { headerBg: "1B6B7A", headerText: "FFFFFF", innerLine: "C8DDE2", surface: "EDF3F5" },
};
const NB = { style: BorderStyle.NONE, size: 0, color: "FFFFFF" };
const noBorders = { top: NB, bottom: NB, left: NB, right: NB };
const allNoBorders = { top: NB, bottom: NB, left: NB, right: NB, insideHorizontal: NB, insideVertical: NB };

function splitTitleLines(title, charsPerLine) {
  if (title.length <= charsPerLine) return [title];
  const breakAfter = new Set([..."\uFF0C\u3002\u3001\uFF1B\uFF1A\uFF01\uFF1F", ..."-_\u2014\u2013\u00B7/", ..." \t"]);
  const lines = []; let remaining = title;
  while (remaining.length > charsPerLine) {
    let breakAt = -1;
    for (let i = charsPerLine; i >= Math.floor(charsPerLine * 0.6); i--) {
      if (i < remaining.length && breakAfter.has(remaining[i - 1])) { breakAt = i; break; }
    }
    if (breakAt === -1) breakAt = charsPerLine;
    lines.push(remaining.slice(0, breakAt).trim());
    remaining = remaining.slice(breakAt).trim();
  }
  if (remaining) lines.push(remaining);
  if (lines.length > 1 && lines[lines.length - 1].length <= 2) {
    const last = lines.pop(); lines[lines.length - 1] += last;
  }
  return lines;
}
function calcTitleLayout(title, maxWidthTwips, preferredPt = 40, minPt = 24) {
  const charsPerLine = (pt) => Math.floor(maxWidthTwips / (pt * 20));
  let titlePt = preferredPt, lines;
  while (titlePt >= minPt) {
    const cpl = charsPerLine(titlePt);
    if (cpl < 2) { titlePt -= 2; continue; }
    lines = splitTitleLines(title, cpl);
    if (lines.length <= 3) break;
    titlePt -= 2;
  }
  if (!lines || lines.length > 3) { lines = splitTitleLines(title, charsPerLine(minPt)); titlePt = minPt; }
  return { titlePt, titleLines: lines };
}
function calcCoverSpacing(params) {
  const { titleLineCount = 1, titlePt = 36, hasSubtitle = false, hasEnglishLabel = false,
    metaLineCount = 0, fixedHeight = 800, pageHeight = 16838 } = params;
  const SAFETY = 1200;
  const usable = pageHeight - SAFETY;
  const contentH = titleLineCount * (titlePt * 23 + 200) + (hasSubtitle ? 876 : 0) +
    (hasEnglishLabel ? 807 : 0) + metaLineCount * 330 + fixedHeight + 900;
  const rem = Math.max(usable - contentH, 400);
  const bottom = Math.max(Math.floor(rem * 0.45), 800);
  const top = Math.max(Math.floor(rem * 0.45) - Math.max(0, 800 - bottom), 400);
  return { topSpacing: top, midSpacing: Math.max(rem - top - bottom, 0), bottomSpacing: bottom };
}
function buildCoverR1(config) {
  const Pc = config.palette;
  const padL = 1200, padR = 800;
  const { titlePt, titleLines } = calcTitleLayout(config.title, 11906 - padL - padR - 300, 40, 24);
  const spacing = calcCoverSpacing({
    titleLineCount: titleLines.length, titlePt, hasSubtitle: !!config.subtitle,
    hasEnglishLabel: !!config.englishLabel, metaLineCount: (config.metaLines || []).length, fixedHeight: 400,
  });
  const children = [new Paragraph({ spacing: { before: spacing.topSpacing } })];
  if (config.englishLabel) {
    children.push(new Paragraph({
      indent: { left: padL, right: padR }, spacing: { after: 500 },
      border: { bottom: { style: BorderStyle.SINGLE, size: 6, color: Pc.accent, space: 8 } },
      children: [new TextRun({ text: config.englishLabel.split("").join("  "), size: 18,
        color: Pc.accent, font: { ascii: "Calibri", eastAsia: "SimHei" }, characterSpacing: 40 })],
    }));
  }
  for (let i = 0; i < titleLines.length; i++) {
    children.push(new Paragraph({
      indent: { left: padL },
      spacing: { after: i < titleLines.length - 1 ? 100 : 300, line: Math.ceil(titlePt * 23), lineRule: "atLeast" },
      children: [new TextRun({ text: titleLines[i], size: titlePt * 2, bold: true,
        color: Pc.titleColor, font: { eastAsia: "SimHei", ascii: "Arial" } })],
    }));
  }
  if (config.subtitle) {
    children.push(new Paragraph({
      indent: { left: padL, right: padR }, spacing: { after: 800 },
      children: [new TextRun({ text: config.subtitle, size: 24, color: Pc.subtitleColor,
        font: { eastAsia: "Microsoft YaHei", ascii: "Arial" } })],
    }));
  }
  for (const line of (config.metaLines || [])) {
    children.push(new Paragraph({
      indent: { left: padL + 200, right: padR }, spacing: { after: 80 },
      border: { left: { style: BorderStyle.SINGLE, size: 8, color: Pc.accent, space: 12 } },
      children: [new TextRun({ text: line, size: 24, color: Pc.metaColor,
        font: { eastAsia: "Microsoft YaHei", ascii: "Arial" } })],
    }));
  }
  children.push(new Paragraph({ spacing: { before: spacing.bottomSpacing } }));
  children.push(new Paragraph({
    indent: { left: padL, right: padR },
    border: { top: { style: BorderStyle.SINGLE, size: 2, color: Pc.accent, space: 8 } },
    spacing: { before: 200 },
    children: [
      new TextRun({ text: config.footerLeft || "", size: 16, color: Pc.footerColor, font: { ascii: "Arial" } }),
      new TextRun({ text: "                                        " }),
      new TextRun({ text: config.footerRight || "", size: 16, color: Pc.footerColor, font: { ascii: "Arial" } }),
    ],
  }));
  return [new Table({
    width: { size: 100, type: WidthType.PERCENTAGE }, layout: TableLayoutType.FIXED, borders: allNoBorders,
    rows: [new TableRow({
      height: { value: 16838, rule: "exact" },
      children: [new TableCell({ shading: { type: ShadingType.CLEAR, fill: Pc.bg }, borders: noBorders, children })],
    })],
  })];
}

function h1(text) {
  return new Paragraph({
    heading: HeadingLevel.HEADING_1, alignment: AlignmentType.CENTER,
    spacing: { before: 360, after: 160, line: 312 },
    children: [new TextRun({ text, bold: true, size: 32, color: "000000",
      font: { ascii: "Times New Roman", eastAsia: "SimHei" } })],
  });
}
function h2(text) {
  return new Paragraph({
    heading: HeadingLevel.HEADING_2, spacing: { before: 240, after: 120, line: 312 },
    children: [new TextRun({ text, bold: true, size: 30, color: "000000",
      font: { ascii: "Times New Roman", eastAsia: "SimHei" } })],
  });
}
function p(texto) {
  return new Paragraph({
    alignment: AlignmentType.LEFT, spacing: { line: 312, after: 120 },
    children: [new TextRun({ text: texto, size: 24, color: "000000",
      font: { ascii: "Times New Roman", eastAsia: "SimSun" } })],
  });
}
function pRuns(runs) {
  return new Paragraph({
    alignment: AlignmentType.LEFT, spacing: { line: 312, after: 120 },
    children: runs.map(([text, bold]) => new TextRun({ text, bold: !!bold, size: 24,
      color: "000000", font: { ascii: "Times New Roman", eastAsia: "SimSun" } })),
  });
}
function caption(texto) {
  return new Paragraph({
    alignment: AlignmentType.CENTER, spacing: { before: 60, after: 240, line: 312 },
    children: [new TextRun({ text: texto, size: 21, color: "404040", italics: true,
      font: { ascii: "Times New Roman", eastAsia: "SimSun" } })],
  });
}
function tituloTabla(texto) {
  return new Paragraph({
    keepNext: true, spacing: { before: 200, after: 80, line: 312 },
    children: [new TextRun({ text: texto, bold: true, size: 21, color: "000000",
      font: { ascii: "Times New Roman", eastAsia: "SimSun" } })],
  });
}
function celda(texto, opts = {}) {
  return new TableCell({
    children: [new Paragraph({
      alignment: opts.align || AlignmentType.LEFT, spacing: { line: 276 },
      children: [new TextRun({ text: String(texto), size: 20, bold: !!opts.bold,
        color: opts.color || "000000", font: { ascii: "Times New Roman", eastAsia: "SimSun" } })],
    })],
    shading: opts.fill ? { type: ShadingType.CLEAR, fill: opts.fill } : undefined,
    margins: { top: 60, bottom: 60, left: 120, right: 120 },
    width: opts.width ? { size: opts.width, type: WidthType.PERCENTAGE } : undefined,
  });
}
function tabla(headers, filas, anchos, boldUltimaCol = false) {
  return new Table({
    width: { size: 100, type: WidthType.PERCENTAGE },
    borders: {
      top: { style: BorderStyle.SINGLE, size: 2, color: P.table.headerBg },
      bottom: { style: BorderStyle.SINGLE, size: 2, color: P.table.headerBg },
      left: NB, right: NB,
      insideHorizontal: { style: BorderStyle.SINGLE, size: 1, color: P.table.innerLine },
      insideVertical: NB,
    },
    rows: [
      new TableRow({
        tableHeader: true, cantSplit: true,
        children: headers.map((t, i) => celda(t, { bold: true, color: P.table.headerText, fill: P.table.headerBg, width: anchos ? anchos[i] : undefined })),
      }),
      ...filas.map((f, fi) => new TableRow({
        cantSplit: true,
        children: f.map((t, i) => celda(t, {
          width: anchos ? anchos[i] : undefined,
          fill: fi % 2 === 0 ? P.table.surface : "FFFFFF",
          align: i === 0 ? AlignmentType.LEFT : AlignmentType.RIGHT,
          bold: boldUltimaCol && i === f.length - 1,
        })),
      })),
    ],
  });
}
function pngSize(buf) { return { width: buf.readUInt32BE(16), height: buf.readUInt32BE(20) }; }
function figura(archivo, pie, anchoPx = 560) {
  const buf = fs.readFileSync(path.join(BASE, "figuras", archivo));
  const dim = pngSize(buf);
  const alto = Math.round(anchoPx * (dim.height / dim.width));
  return [
    new Paragraph({
      alignment: AlignmentType.CENTER, spacing: { before: 200, after: 60 },
      children: [new ImageRun({ data: buf, transformation: { width: anchoPx, height: alto }, type: "png" })],
    }),
    caption(pie),
  ];
}

const r = res.objetivos;
const cuerpo = [];

// 1. Resumen
cuerpo.push(h1("1. Resumen ejecutivo"));
cuerpo.push(pRuns([
  ["Este informe traduce la investigación de trabajos previos en una mejora ejecutada del modelo. ", true],
  [`Sobre la base del experimento de compases (35 canciones, ${fN(res.n_filas)} compases de ${res.n_charts} charts pump-single de niveles 9-20), se construyeron 39 rasgos de audio nuevos inspirados en el arsenal del dominio ---bandas pseudo-stems (Demucs/smlab), estadísticas de onset y picos (librosa/madmom), alineación a beats y downbeats (madmom/BeatNet), autosemejanza estructural (Paulus et al.), secciones estructurales y contexto temporal (DDC)--- y se re-entrenó el modelo con validación leave-one-song-out. `, false],
]));
cuerpo.push(pRuns([
  ["Resultado principal: con gradient boosting, el presupuesto de densidad por compás pasa de ρ = " + f3(r.dens_z.hgb.Base_A.rho_pooled) + " a ρ = " + f3(r.dens_z.hgb.BaseV2.rho_pooled) + " ", true],
  [`(mejora por canción de media +${r.dens_z.hgb.prueba_mejora.delta_media.toFixed(3)}, IC 95 % [${f4(r.dens_z.hgb.prueba_mejora.ic95[0])}, ${f4(r.dens_z.hgb.prueba_mejora.ic95[1])}], p = ${r.dens_z.hgb.prueba_mejora.p_perm.toFixed(3)}), con lo que la línea base de audio alcanza y supera el ρ = 0.45 del piloto original con más del doble de canciones. El espejo mejora de ${f3(r.espejo_score.hgb.Base_A.rho_pooled)} a ${f3(r.espejo_score.hgb.BaseV2.rho_pooled)} (p = ${r.espejo_score.hgb.prueba_mejora.p_perm.toFixed(3)}) y la repetición de ${f3(r.rep_score.hgb.Base_A.rho_pooled)} a ${f3(r.rep_score.hgb.BaseV2.rho_pooled)} (IC 95 % positivo, p = ${r.rep_score.hgb.prueba_mejora.p_perm.toFixed(3)}). El ridge lineal no aprovecha los 56 rasgos con 35 canciones: la mejora exige el modelo no lineal, consistente con la evidencia de que en tabular el boosting es el modelo a batir.`, false],
]));
cuerpo.push(pRuns([
  ["El presupuesto global por chart confirma una lección de diseño de DDC: ", true],
  [`la dificultad es una entrada del compositor, no algo derivable del audio. Las notas por segundo reales se explican por el nivel declarado del chart (ρ = ${nps.solo_nivel_ridge.rho.toFixed(3)}, R² = ${nps.solo_nivel_ridge.r2.toFixed(3)} con el nivel solo) y el audio apenas refina (nivel + audio con boosting: ρ = ${nps.nivel_audio_hgb.rho.toFixed(3)}, MAE = ${nps.nivel_audio_hgb.mae.toFixed(2)} notas/s), mientras que el audio por sí solo no predice nada (ρ = ${nps.solo_audio_hgb.rho.toFixed(3)}).`, false],
]));

// 2. Propósito
cuerpo.push(h1("2. Propósito: la investigación como instrumento"));
cuerpo.push(p("La revisión de trabajos previos no era un fin bibliográfico: era la vía para encontrar herramientas, estrategias y algoritmos concretos con los que ejecutar mejor el modelo del plan (audio y coreografía → partitura → pasos). Este informe hace dos cosas con esa investigación. Primera, la mapea a los componentes del modelo: qué herramienta se aplica a cada etapa, con qué respaldo y en qué estado quedó. Segunda, ejecuta de inmediato lo ejecutable: los rasgos que el arsenal sugiere (bandas espectrales de stems, onsets, rejilla de beats, estructura, contexto) se implementaron sobre el corpus UCS alineado y se midió su efecto sobre el presupuesto de densidad y los descriptores de estructura con el mismo protocolo del experimento de compases."));

// 3. Arsenal
cuerpo.push(h1("3. El arsenal técnico y su mapeo al modelo"));
cuerpo.push(p("La Tabla 1 organiza el arsenal por estado: aplicado ya en esta ejecución, adoptado en el diseño del compositor (validado por la literatura, pendiente de corpus completo) y opcional para siguientes iteraciones. Cada fila indica la fuente verificada y qué aporta exactamente al componente correspondiente."));
cuerpo.push(tituloTabla("Tabla 1: Arsenal técnico mapeado a los componentes del modelo"));
cuerpo.push(tabla(
  ["Herramienta / estrategia", "Fuente", "Aporte al modelo", "Estado"],
  [
    ["Bandas pseudo-stems del log-mel", "Demucs (separación en fuentes); smlab (stems → chart)", "Rasgos espectrales por bandas para el presupuesto de densidad", "Aplicado (6 bandas)"],
    ["Estadísticas de onset y picos", "librosa; madmom (onsets)", "Densidad rítmica observable por compás", "Aplicado (6 rasgos)"],
    ["Rejilla de beats y downbeats", "madmom/BeatNet (vía análisis musical del corpus)", "Energía on-beat vs off-beat; énfasis de downbeat", "Aplicado (4 rasgos)"],
    ["Autosemejanza estructural (SSM)", "Paulus, Müller y Klapuri (análisis de estructura)", "Repetición y novedad del audio por compás", "Aplicado (7 rasgos)"],
    ["Secciones estructurales", "librosa aglomerativo (análisis musical del corpus)", "Posición, cambio y confianza de sección", "Aplicado (4 rasgos)"],
    ["Contexto temporal vecino", "DDC (contexto rítmico); smlab (barras)", "Onset/RMS del compás previo y siguiente, deltas", "Aplicado (9 rasgos)"],
    ["Gradient boosting tabular", "Grinsztajn et al. (tabular: árboles a batir)", "Modelo no lineal que explota los 56 rasgos", "Aplicado (HGB)"],
    ["Dificultad como entrada + ordinal", "DDC (condición); Franks et al. (ordinal)", "El nivel condiciona el presupuesto global", "Adoptado en el diseño"],
    ["Capa simbólica con restricciones", "Sprockeels et al. (IJCAI 2024); IP de armonización", "Validación de la vía CP-SAT del compositor", "Adoptado en el diseño"],
    ["F1 de eventos con tolerancia ±50 ms", "MIREX (onsets); An et al. 2026 (event F1)", "Métrica principal del compositor completo", "Adoptado en el diseño"],
    ["Líneas base n-grama / ventana fija", "DDC", "Referencia de la selección de paneles", "Adoptado en el diseño"],
    ["Batallas a ciegas contra charts humanos", "DDC", "Evaluación perceptual del compositor", "Adoptado en el diseño"],
    ["Stems reales con Demucs", "Defossez et al. (hybrid Demucs, 9.0 dB SDR)", "Separación real de batería/bajo/voz en el pipeline", "Opcional (siguiente iteración)"],
    ["Pose 3D real desde el video", "GVHMR; WHAM (levantamiento 2D → 3D)", "Reemplazar la 3D estimada por IK del corpus", "Opcional (ablación 3D)"],
    ["Transformer / infilling simbólico", "Nested Music Transformer; NotaGen; osuT5/Mapperatorinator", "Modelo 2 con vocabulario de motivos", "Opcional (diseño)"],
    ["Tarea MIREX de generación de charts", "MIREX 2026 (Rhythm Game Chart Generation)", "Protocolo externo de comparación futura", "Opcional (evaluación)"],
  ],
  [24, 26, 32, 18]
));

// 4. Ejecución
cuerpo.push(h1("4. Ejecución: los 39 rasgos del arsenal"));
cuerpo.push(p("Los rasgos v2 se computan por compás sobre la misma rejilla temporal de 30 fps del corpus UCS, sin nueva alineación. Las bandas pseudo-stems dividen el log-mel de 80 bandas en seis regiones (bajo, graves, medios, medios-altos, agudos, brillo) y añaden un contraste percusivo (bajo + agudos frente a medios); la estrategia proviene de Demucs y de smlab, que separan fuentes porque los charts siguen a la batería y a la voz. Las estadísticas de onset cubren media, máximo, desviación, percentil 90 y picos por segundo; la alineación a la rejilla de beats (ya presente en el análisis musical del corpus) produce la proporción de energía on-beat, el énfasis de downbeat y el conteo de beats del compás; la autosemejanza estructural calcula la similitud del compás frente a los compases 1, 2, 4 y 8 previos, más novedad, repetitividad y recencia; las secciones estructurales (librosa aglomerativo) aportan índice, cambio, posición dentro de la sección y confianza; y el contexto temporal añade los agregados del compás previo y siguiente con sus deltas, la estrategia de contexto rítmico que en el piloto elevó el presupuesto de densidad de 0.28-0.29 a 0.45-0.47. El protocolo es idéntico al del experimento de compases: banda 9-20, " + fN(res.n_filas) + " compases usables de " + res.n_charts + " charts y " + res.n_canciones + " canciones, validación leave-one-song-out y comparación pareada por canción."));

// 5. Resultados
cuerpo.push(h1("5. Resultados"));
cuerpo.push(pRuns([
  ["La mejora es real, significativa y exige el modelo no lineal. ", true],
  [`La Tabla 2 muestra la correlación de Spearman fuera de muestra por descriptor, condición y familia de modelo. Con ridge, añadir los 39 rasgos del arsenal a los 17 de la base no mejora de forma apreciable (densidad ${f3(r.dens_z.ridge.Base_A.rho_pooled)} → ${f3(r.dens_z.ridge.BaseV2.rho_pooled)}, n.s.): con 35 canciones, el modelo lineal no puede explotar 56 rasgos. Con gradient boosting sí: la densidad pasa de ${f3(r.dens_z.hgb.Base_A.rho_pooled)} a ${f3(r.dens_z.hgb.BaseV2.rho_pooled)} y la mejora pareada por canción es +${r.dens_z.hgb.prueba_mejora.delta_media.toFixed(3)} (IC 95 % [${f4(r.dens_z.hgb.prueba_mejora.ic95[0])}, ${f4(r.dens_z.hgb.prueba_mejora.ic95[1])}], p = ${r.dens_z.hgb.prueba_mejora.p_perm.toFixed(3)}); el R² fuera de muestra sube de ${(r.dens_z.hgb.Base_A.r2_pooled).toFixed(3)} a ${(r.dens_z.hgb.BaseV2.r2_pooled).toFixed(3)}.`, false],
]));
cuerpo.push(tituloTabla("Tabla 2: ρ de Spearman fuera de muestra (LOO por canción, banda 9-20)"));
cuerpo.push(tabla(
  ["Descriptor", "Ridge base", "Ridge v2", "Ridge base+v2", "HGB base", "HGB v2", "HGB base+v2"],
  OBJ.map(o => [
    NOMBRES[o],
    f3(r[o].ridge.Base_A.rho_pooled), f3(r[o].ridge.V2_A.rho_pooled), f3(r[o].ridge.BaseV2.rho_pooled),
    f3(r[o].hgb.Base_A.rho_pooled), f3(r[o].hgb.V2_A.rho_pooled), f3(r[o].hgb.BaseV2.rho_pooled),
  ]),
  [20, 13, 13, 14, 13, 13, 14],
  false
));
cuerpo.push(...figura("figv2_1_rho_por_condicion.png",
  "Figura 1: ρ por descriptor y condición. La mejora del arsenal (azul) sobre la base (gris) aparece con gradient boosting; con ridge, los 56 rasgos no ayudan."));
cuerpo.push(pRuns([
  ["Las pruebas pareadas por canción separan lo sólido de lo prometedor. ", true],
  [`En densidad, la mejora con boosting es estadísticamente sólida (p = ${r.dens_z.hgb.prueba_mejora.p_perm.toFixed(3)}; IC 95 % excluye el cero). En espejo también (${f3(r.espejo_score.hgb.Base_A.rho_pooled)} → ${f3(r.espejo_score.hgb.BaseV2.rho_pooled)}, Δ media +${r.espejo_score.hgb.prueba_mejora.delta_media.toFixed(3)}, p = ${r.espejo_score.hgb.prueba_mejora.p_perm.toFixed(3)}). En repetición el intervalo es positivo pero la prueba de permutación no alcanza (Δ media +${r.rep_score.hgb.prueba_mejora.delta_media.toFixed(3)}, IC [${f4(r.rep_score.hgb.prueba_mejora.ic95[0])}, ${f4(r.rep_score.hgb.prueba_mejora.ic95[1])}], p = ${r.rep_score.hgb.prueba_mejora.p_perm.toFixed(3)}). Nota de honestidad: los rasgos v2 solos (sin la base) no superan a la base en repetición y espejo con ridge; el arsenal complementa a los rasgos rítmicos originales, no los reemplaza.`, false],
]));
cuerpo.push(tituloTabla("Tabla 3: Mejora pareada por canción (base+v2 menos base, gradient boosting)"));
cuerpo.push(tabla(
  ["Descriptor", "Δ media", "IC 95 %", "p (permutación)", "n canciones"],
  OBJ.map(o => [
    NOMBRES[o],
    f4(r[o].hgb.prueba_mejora.delta_media),
    `[${f4(r[o].hgb.prueba_mejora.ic95[0])}, ${f4(r[o].hgb.prueba_mejora.ic95[1])}]`,
    r[o].hgb.prueba_mejora.p_perm.toFixed(4),
    String(r[o].hgb.prueba_mejora.n),
  ]),
  [24, 18, 24, 20, 14]
));
cuerpo.push(...figura("figv2_2_mejora_por_cancion.png",
  "Figura 2: mejora por canción del arsenal sobre la base (media con IC 95 % bootstrap). Densidad y espejo se separan del cero; repetición queda positiva pero sin significancia."));
cuerpo.push(...figura("figv2_3_densidad_base_vs_v2.png",
  "Figura 3: densidad relativa predicha contra real con gradient boosting: base (izquierda) frente a base + arsenal (derecha)."));

cuerpo.push(h2("5.1 Presupuesto global por chart: la dificultad es entrada, no predicción"));
cuerpo.push(pRuns([
  ["El experimento de presupuesto global enseña dónde no está la señal. ", true],
  [`Predecir las notas por segundo de un chart desde los rasgos de la canción fracasa (ρ = ${nps.solo_audio_hgb.rho.toFixed(3)}): el nivel del chart es una decisión del autor comunitario, no una propiedad del audio. El nivel declarado solo ya explica el presupuesto (ρ = ${nps.solo_nivel_ridge.rho.toFixed(3)}, R² = ${nps.solo_nivel_ridge.r2.toFixed(3)}, MAE = ${nps.solo_nivel_ridge.mae.toFixed(2)} notas/s), y el audio lo refina marginalmente (nivel + audio con boosting: ρ = ${nps.nivel_audio_hgb.rho.toFixed(3)}, R² = ${nps.nivel_audio_hgb.r2.toFixed(3)}, MAE = ${nps.nivel_audio_hgb.mae.toFixed(2)}). La lección de diseño replica la de DDC: la dificultad condiciona el modelo como entrada (y se formaliza como ordinal, como en la estimación de dificultad de StepMania); el audio ajusta el presupuesto dentro del nivel.`, false],
]));

// 6. Lectura
cuerpo.push(h1("6. Lectura y siguientes pasos"));
cuerpo.push(pRuns([
  ["La mejora ejecutada deja la línea base de audio en su mejor forma hasta la fecha. ", true],
  [`El presupuesto de densidad por compás con arsenal y boosting (ρ = ${f3(r.dens_z.hgb.BaseV2.rho_pooled)}) alcanza y supera el del piloto original (0.45 sobre 16 canciones) ahora con ${res.n_canciones} canciones y un protocolo más estricto (LOO por canción, banda 9-20), y el espejo (${f3(r.espejo_score.hgb.BaseV2.rho_pooled)}) y la repetición (${f3(r.rep_score.hgb.BaseV2.rho_pooled)}) también suben. Con ello, el contraste preregistrado del plan (S frente a B con y sin la partitura condicionada por danza) parte de una línea base de audio más fuerte, lo que hace más conservador cualquier hallazgo a favor de la danza: una barra más alta es más difícil de superar y más creíble si se supera.`, false],
]));
cuerpo.push(p("Los siguientes pasos del arsenal siguen el orden de costo-beneficio. Primero, stems reales con Demucs en el pipeline (las bandas pseudo-stems son su aproximación barata; la separación real suele separar mejor la batería que el filtrado por bandas de mel). Segundo, repetir la HE0 formal con el corpus completo (75 canciones con fuentes) usando el modelo de audio mejorado como base. Tercero, el modelo 2 de selección de paneles con las líneas base n-grama de DDC y, si el corpus lo soporta, un decodificador con vocabulario de motivos estilo Transformer de la literatura simbólica. Cuarto, la ablación de pose 3D real con GVHMR o WHAM sobre los videos editados, que el plan ya contempla como vía opcional."));

// 7. Artefactos
cuerpo.push(h1("7. Artefactos y reproducibilidad"));
cuerpo.push(p("La mejora es reproducible con los scripts del proyecto: construir_features_v2.py (los 39 rasgos del arsenal sobre la tabla por compás), mejora_modelo_v2.py (las condiciones base/v2/base+v2 con ridge y boosting, LOO por canción y pruebas pareadas), nps_condicionado.py (el presupuesto global condicionado) y figuras_mejora_v2.py (las figuras de este informe). Los resultados crudos se entregan en JSON (resultados_mejora_v2.json con las correlaciones por canción, y resultados_nps_condicionado.json), la tabla ampliada en dataset_compas_v2.parquet y las predicciones fuera de muestra en predicciones_mejora_v2.parquet, dentro del paquete de resultados de download/."));

const doc = new Document({
  styles: {
    default: {
      document: { run: { font: { ascii: "Times New Roman", eastAsia: "SimSun" }, size: 24, color: "000000" }, paragraph: { spacing: { line: 312 } } },
      heading1: { run: { font: { ascii: "Times New Roman", eastAsia: "SimHei" }, size: 32, bold: true, color: "000000" }, paragraph: { spacing: { before: 360, after: 160, line: 312 }, outlineLevel: 0 } },
      heading2: { run: { font: { ascii: "Times New Roman", eastAsia: "SimHei" }, size: 30, bold: true, color: "000000" }, paragraph: { spacing: { before: 240, after: 120, line: 312 }, outlineLevel: 1 } },
    },
  },
  sections: [
    {
      properties: { page: { size: { width: 11906, height: 16838 }, margin: { top: 0, bottom: 0, left: 0, right: 0 } } },
      children: buildCoverR1({
        title: "Mejora del modelo con el arsenal técnico",
        subtitle: "Herramientas, estrategias y algoritmos aplicados al presupuesto de densidad y a la estructura",
        englishLabel: "MODEL IMPROVEMENT REPORT",
        metaLines: [
          "Línea base del experimento de compases + 39 rasgos del dominio",
          "Corpus UCS K-pop (DATASET2): 35 canciones · 92 charts · banda 9-20",
          "Validación leave-one-song-out · ridge y gradient boosting",
          "3 de diciembre de 2026",
        ],
        footerLeft: "Proyecto de tesis PIU",
        footerRight: "2026-12-03",
        palette: { bg: P.bg, accent: P.accent, ...P.cover },
      }),
    },
    {
      properties: {
        type: SectionType.NEXT_PAGE,
        page: { size: { width: 11906, height: 16838 }, margin: { top: 1440, bottom: 1440, left: 1701, right: 1417 },
                pageNumbers: { start: 1, formatType: NumberFormat.UPPER_ROMAN } },
      },
      footers: { default: new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER,
        children: [new TextRun({ children: [PageNumber.CURRENT], size: 18, color: "808080" })] })] }) },
      children: [
        new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 480, after: 360 },
          children: [new TextRun({ text: "Índice", bold: true, size: 32, font: { ascii: "Times New Roman", eastAsia: "SimHei" } })] }),
        new TableOfContents("Índice", { hyperlink: true, headingStyleRange: "1-2" }),
        new Paragraph({ spacing: { before: 200 },
          children: [new TextRun({ text: "Nota: este índice se genera mediante códigos de campo. Para actualizar los números de página, haga clic derecho sobre el índice y elija «Actualizar campos».",
            italics: true, size: 18, color: "888888" })] }),
      ],
    },
    {
      properties: {
        type: SectionType.NEXT_PAGE,
        page: { size: { width: 11906, height: 16838 }, margin: { top: 1440, bottom: 1440, left: 1701, right: 1417 },
                pageNumbers: { start: 1, formatType: NumberFormat.DECIMAL } },
      },
      headers: { default: new Header({ children: [new Paragraph({ alignment: AlignmentType.RIGHT,
        children: [new TextRun({ text: "Mejora del modelo con el arsenal técnico · DATASET2",
          size: 18, color: "808080", font: { ascii: "Times New Roman" } })] })] }) },
      footers: { default: new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER,
        children: [new TextRun({ children: [PageNumber.CURRENT], size: 18, color: "808080" })] })] }) },
      children: cuerpo,
    },
  ],
});

Packer.toBuffer(doc).then((buf) => {
  fs.writeFileSync(SALIDA, buf);
  console.log("Informe generado:", SALIDA, (buf.length / 1024).toFixed(0) + " KB");
});
