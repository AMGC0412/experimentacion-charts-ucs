// Informe del experimento HE0 — Prueba de premisa a escala de compás (DATASET2)
// Genera: ./download/Informe_HE0_aporte_coreografico.docx
// Sección de datos: work/dataset2_2026-12-03/ (resultados_he0*.json + figuras/)
const {
  Document, Packer, Paragraph, TextRun, Table, TableRow, TableCell,
  ImageRun, PageBreak, Header, Footer, PageNumber, NumberFormat,
  AlignmentType, HeadingLevel, WidthType, BorderStyle, ShadingType,
  TabStopType, TabStopPosition, TableOfContents, SectionType, TableLayoutType,
} = require("docx");
const fs = require("fs");
const path = require("path");

const BASE = "work/dataset2_2026-12-03";
const SALIDA = "download/Informe_HE0_aporte_coreografico_DATASET2.docx";

// ── resultados ──
const res = JSON.parse(fs.readFileSync(path.join(BASE, "resultados_he0.json"), "utf8"));
const resTodos = JSON.parse(fs.readFileSync(path.join(BASE, "resultados_he0_todos.json"), "utf8"));
const hgbPath = path.join(BASE, "resultados_he0_hgb.json");
const hgb = fs.existsSync(hgbPath) ? JSON.parse(fs.readFileSync(hgbPath, "utf8")) : null;

const OBJ = ["dens_z", "rep_score", "espejo_score", "balance_izq_der", "entropia_carriles"];
const NOMBRES_OBJ = {
  dens_z: "Densidad (z por chart)",
  rep_score: "Repetición (similitud máx. 8 compases)",
  espejo_score: "Espejo (similitud reflejada)",
  balance_izq_der: "Balance izquierda-derecha",
  entropia_carriles: "Entropía de carriles",
};
const CONDS = ["A", "D2", "D3", "A+D2", "A+D3", "A+D2+D3", "A+D2ajena"];
const NOMBRES_COND = {
  A: "Audio", D2: "Danza 2D", D3: "Danza 3D", "A+D2": "Audio+danza 2D",
  "A+D3": "Audio+danza 3D", "A+D2+D3": "Audio+2D+3D", "A+D2ajena": "Audio+danza ajena (control)",
};
const f3 = (x) => (x >= 0 ? "+" : "") + x.toFixed(3);
const f4 = (x) => (x >= 0 ? "+" : "") + x.toFixed(4);
const fN = (x) => x.toLocaleString("es-PE");

// ── paleta DM-1 (Deep Cyan: tecnología / IA) ──
const P = {
  bg: "162235", accent: "37DCF2",
  cover: { titleColor: "FFFFFF", subtitleColor: "B0B8C0", metaColor: "90989F", footerColor: "687078" },
  table: { headerBg: "1B6B7A", headerText: "FFFFFF", innerLine: "C8DDE2", surface: "EDF3F5" },
};
const NB = { style: BorderStyle.NONE, size: 0, color: "FFFFFF" };
const noBorders = { top: NB, bottom: NB, left: NB, right: NB };
const allNoBorders = { top: NB, bottom: NB, left: NB, right: NB, insideHorizontal: NB, insideVertical: NB };

// ── recetas de portada (design-system.md) ──
function splitTitleLines(title, charsPerLine) {
  if (title.length <= charsPerLine) return [title];
  const breakAfter = new Set([..."，。、；：！？", ..."的与和及之在于为", ..."-_—–·/", ..." \t"]);
  const lines = [];
  let remaining = title;
  while (remaining.length > charsPerLine) {
    let breakAt = -1;
    for (let i = charsPerLine; i >= Math.floor(charsPerLine * 0.6); i--) {
      if (i < remaining.length && breakAfter.has(remaining[i - 1])) { breakAt = i; break; }
    }
    if (breakAt === -1) {
      const limit = Math.min(remaining.length, Math.ceil(charsPerLine * 1.3));
      for (let i = charsPerLine + 1; i < limit; i++) {
        if (breakAfter.has(remaining[i - 1])) { breakAt = i; break; }
      }
    }
    if (breakAt === -1) breakAt = charsPerLine;
    lines.push(remaining.slice(0, breakAt).trim());
    remaining = remaining.slice(breakAt).trim();
  }
  if (remaining) lines.push(remaining);
  if (lines.length > 1 && lines[lines.length - 1].length <= 2) {
    const last = lines.pop();
    lines[lines.length - 1] += last;
  }
  return lines;
}
function calcTitleLayout(title, maxWidthTwips, preferredPt = 40, minPt = 24) {
  const charWidth = (pt) => pt * 20;
  const charsPerLine = (pt) => Math.floor(maxWidthTwips / charWidth(pt));
  let titlePt = preferredPt, lines;
  while (titlePt >= minPt) {
    const cpl = charsPerLine(titlePt);
    if (cpl < 2) { titlePt -= 2; continue; }
    lines = splitTitleLines(title, cpl);
    if (lines.length <= 3) break;
    titlePt -= 2;
  }
  if (!lines || lines.length > 3) {
    lines = splitTitleLines(title, charsPerLine(minPt));
    titlePt = minPt;
  }
  return { titlePt, titleLines: lines };
}
function calcCoverSpacing(params) {
  const { titleLineCount = 1, titlePt = 36, hasSubtitle = false, hasEnglishLabel = false,
    metaLineCount = 0, fixedHeight = 800, pageHeight = 16838, marginTop = 0, marginBottom = 0 } = params;
  const SAFETY = 1200;
  const usableHeight = pageHeight - marginTop - marginBottom - SAFETY;
  const titleHeight = titleLineCount * (titlePt * 23 + 200);
  const subtitleHeight = hasSubtitle ? (12 * 23 + 600) : 0;
  const englishLabelHeight = hasEnglishLabel ? (9 * 23 + 600) : 0;
  const metaHeight = metaLineCount * (10 * 23 + 100);
  const implicitParaHeight = 3 * 300;
  const contentHeight = titleHeight + subtitleHeight + englishLabelHeight + metaHeight + fixedHeight + implicitParaHeight;
  const safeRemaining = Math.max(usableHeight - contentHeight, 400);
  const FOOTER_MIN = 800;
  const rawTop = Math.floor(safeRemaining * 0.45);
  const rawBottom = Math.floor(safeRemaining * 0.45);
  const bottomSpacing = Math.max(rawBottom, FOOTER_MIN);
  const topSpacing = Math.max(rawTop - Math.max(0, FOOTER_MIN - rawBottom), 400);
  const midSpacing = Math.max(safeRemaining - topSpacing - bottomSpacing, 0);
  return { topSpacing, midSpacing, bottomSpacing };
}
function buildCoverR1(config) {
  const Pc = config.palette;
  const padL = 1200, padR = 800;
  const availableWidth = 11906 - padL - padR - 300;
  const { titlePt, titleLines } = calcTitleLayout(config.title, availableWidth, 40, 24);
  const titleSize = titlePt * 2;
  const spacing = calcCoverSpacing({
    titleLineCount: titleLines.length, titlePt,
    hasSubtitle: !!config.subtitle, hasEnglishLabel: !!config.englishLabel,
    metaLineCount: (config.metaLines || []).length, fixedHeight: 400,
  });
  const accentLeft = { style: BorderStyle.SINGLE, size: 8, color: Pc.accent, space: 12 };
  const children = [];
  children.push(new Paragraph({ spacing: { before: spacing.topSpacing } }));
  if (config.englishLabel) {
    children.push(new Paragraph({
      indent: { left: padL, right: padR }, spacing: { after: 500 },
      border: { bottom: { style: BorderStyle.SINGLE, size: 6, color: Pc.accent, space: 8 } },
      children: [new TextRun({ text: config.englishLabel.split("").join("  "),
        size: 18, color: Pc.accent, font: { ascii: "Calibri", eastAsia: "SimHei" }, characterSpacing: 40 })],
    }));
  }
  for (let i = 0; i < titleLines.length; i++) {
    children.push(new Paragraph({
      indent: { left: padL },
      spacing: { after: i < titleLines.length - 1 ? 100 : 300, line: Math.ceil(titlePt * 23), lineRule: "atLeast" },
      children: [new TextRun({ text: titleLines[i], size: titleSize, bold: true,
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
      border: { left: accentLeft },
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
    width: { size: 100, type: WidthType.PERCENTAGE },
    layout: TableLayoutType.FIXED,
    borders: allNoBorders,
    rows: [new TableRow({
      height: { value: 16838, rule: "exact" },
      children: [new TableCell({
        shading: { type: ShadingType.CLEAR, fill: Pc.bg }, borders: noBorders,
        children,
      })],
    })],
  })];
}

// ── componentes de cuerpo (Perfil A, documento en español: Times New Roman) ──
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
    heading: HeadingLevel.HEADING_2,
    spacing: { before: 240, after: 120, line: 312 },
    children: [new TextRun({ text, bold: true, size: 30, color: "000000",
      font: { ascii: "Times New Roman", eastAsia: "SimHei" } })],
  });
}
function p(texto, opts = {}) {
  return new Paragraph({
    alignment: AlignmentType.LEFT,
    spacing: { line: 312, after: 120 },
    children: [new TextRun({ text: texto, size: 24, color: "000000",
      font: { ascii: "Times New Roman", eastAsia: "SimSun" }, bold: !!opts.bold })],
  });
}
function pRuns(runs) {
  return new Paragraph({
    alignment: AlignmentType.LEFT,
    spacing: { line: 312, after: 120 },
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
      alignment: opts.align || AlignmentType.LEFT,
      spacing: { line: 276 },
      children: [new TextRun({ text: String(texto), size: 20, bold: !!opts.bold,
        color: opts.color || "000000", font: { ascii: "Times New Roman", eastAsia: "SimSun" } })],
    })],
    shading: opts.fill ? { type: ShadingType.CLEAR, fill: opts.fill } : undefined,
    margins: { top: 60, bottom: 60, left: 120, right: 120 },
    width: opts.width ? { size: opts.width, type: WidthType.PERCENTAGE } : undefined,
  });
}
function tabla(headers, filas, anchos) {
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
        })),
      })),
    ],
  });
}
function pngSize(buf) {
  return { width: buf.readUInt32BE(16), height: buf.readUInt32BE(20) };
}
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

// ── contenido ──
const cuerpo = [];
const rA = res.objetivos, rT = resTodos.objetivos;

// 1. Resumen ejecutivo
cuerpo.push(h1("1. Resumen ejecutivo"));
cuerpo.push(pRuns([[
  "Este informe documenta la prueba de premisa (HE0) del plan de tesis «Evaluación del aporte coreográfico en la generación de charts para Pump It Up», ejecutada sobre el corpus UCS K-pop (DATASET2) recopilado por el pipeline ucs-training-v1. ", false]]));
cuerpo.push(pRuns([
  ["La pregunta fue: ¿la coreografía de una canción mejora la predicción de la estructura de sus charts más allá del análisis del audio? ", true],
  [`Con ${res.n_canciones} canciones alineadas (${fN(res.n_filas)} compases de ${res.n_charts} charts pump-single de niveles 9–20), modelos ridge con validación leave-one-song-out y control de danza ajena, la respuesta es negativa: añadir la danza (2D o 3D) al modelo de audio no mejora la correlación fuera de muestra en ninguno de los cinco descriptores de estructura evaluados (Δρ mediano entre ${f4(rA.dens_z.pruebas.propia_2d.delta_mediana)} y ${f4(rA.balance_izq_der.pruebas.propia_2d.delta_mediana)}; todas las pruebas p ≥ 0.24). El modelo de audio por sí solo predice la densidad relativa del compás con ρ = ${f3(rA.dens_z.A.rho_pooled)}, lo que replica el resultado del piloto del capítulo 4 (ρ = 0.45 sobre 16 canciones). La conclusión operativa es que, en este corpus y con rasgos cinemáticos por compás, la información de estructura que porta la danza está ya contenida en el audio.`, false],
]));

// 2. Objetivo e hipótesis
cuerpo.push(h1("2. Objetivo e hipótesis"));
cuerpo.push(p("El objetivo general del plan es determinar en qué medida la estructura derivada de la coreografía de una canción mejora la utilidad de los charts generados automáticamente, en comparación con la estructura derivada del propio audio. Antes de comprometer el diseño del compositor, el plan exige una prueba de premisa (hipótesis HE0, asociada al problema específico PE1 de diagnóstico): si la danza no aporta información de estructura incremental sobre el audio, la partitura condicionada por danza no puede superar a la línea base de audio. El enunciado de HE0 en la matriz de consistencia es: «la danza propia mejora la predicción de la estructura de charts más allá del audio y de la danza ajena», con indicador de mejora por validación leave-one-out y criterio Δ > 0 y Δ > control negativo."));
cuerpo.push(p("PE1 pregunta qué parte de la organización estructural de los charts reales queda sin explicar por el análisis del audio y es observable en la coreografía. Esta experimentación lo operacionaliza en cinco descriptores de estructura por compás: densidad de notas (normalizada dentro de cada chart), repetición del patrón frente a los ocho compases previos, semejanza especular (patrón reflejado izquierda-derecha), balance de uso entre carriles izquierdos y derechos, y entropía de la distribución de carriles."));

// 3. Datos
cuerpo.push(h1("3. Datos: corpus UCS K-pop (DATASET2)"));
cuerpo.push(p("DATASET2 es un corpus de canciones de K-pop con charts comunitarios UCS convertidos a SSC, organizado por el pipeline ucs-training-v1 (esquema ucs-training-v1, tres corridas del 3 de diciembre de 2026). Cada canción aporta cuatro modalidades alineadas al eje temporal del audio: audio de referencia, video de baile editado (recortado a la duración del audio), pose 2D extraída con DWPose (RTMPose wholebody, 33 articulaciones a 30 fps, rejilla unificada con el audio) y pose 3D estimada por cinemática inversa (estimated_ik, altura de referencia 1.70 m; los manifiestos marcan las 35 canciones como no elegibles para 3D real, por lo que el brazo 3D se trata como ablación secundaria derivada del 2D). Los artefactos por canción incluyen el NPZ de entrenamiento alineado (pose 2D/3D, log-mel de 80 bandas, energía y fuerza de onset por frame a 30 fps), el análisis musical (tempo, beats) y los eventos de cada chart en JSONL con tiempo en segundos, compás, fila y carril de cada nota."));
cuerpo.push(p("El inventario declara 130 canciones (75 con fuentes completas audio+video+SSC); la subida a Drive estaba en curso al momento del análisis. Se verificó el árbol completo de Drive (740 carpetas listadas) y se descargaron los artefactos de las 35 canciones que tenían el conjunto completo (pose alineada, features de audio, análisis musical, manifiestos y eventos): 435 archivos, 294 MB. La Tabla 1 resume el alcance."));
cuerpo.push(tituloTabla("Tabla 1: Alcance del corpus usado"));
cuerpo.push(tabla(
  ["Indicador", "Valor"],
  [
    ["Canciones con artefactos completos descargadas", "35"],
    ["Charts con eventos JSONL (todas las modalidades)", "260"],
    ["Charts pump-single con suficientes notas (tabla)", "185"],
    ["Charts pump-single de niveles 9–20 (análisis primario)", String(res.n_charts)],
    ["Compases usables, banda 9–20 (sin valores faltantes)", fN(res.n_filas)],
    ["Compases usables, todos los pump-single (robustez)", fN(resTodos.n_filas)],
    ["Cobertura 2D de pose (mínimo–mediana)", "0.973–1.000"],
    ["Canciones elegibles 2D / 3D real", "35 / 0 (3D = estimated_ik)"],
  ],
  [70, 30]
));
cuerpo.push(p("La unidad de análisis es el compás de un chart (cuatro tiempos de la rejilla del propio SSC; la ventana temporal se interpola desde los pares beat-tiempo de los eventos, lo que absorbe cambios de BPM). Las filas del análisis primario cubren la banda de dificultad media-alta del plan (niveles 9–20); la verificación de robustez usa todos los charts pump-single."));

// 4. Método
cuerpo.push(h1("4. Método"));
cuerpo.push(h2("4.1 Objetivos y predictores"));
cuerpo.push(p("Los cinco descriptores de estructura del chart se calculan por compás a partir de los eventos: densidad (número de impactos, convertida a puntuación z dentro de cada chart para separar la estructura relativa del nivel de dificultad), repetición (coseno máximo entre el descriptor de patrón del compás, histograma de carriles más perfil de filas, y los de los ocho compases previos), espejo (igual, contra los patrones reflejados 1↔5, 2↔4), balance izquierda-derecha y entropía de carriles. Los predictores de audio (17 rasgos) resumen la ventana del compás en el log-mel de 80 bandas: energía global, desviación, medias de ocho bandas espectrales, flujo interno, fuerza y energía de onset, más autosemejanza acústica frente a los compases previos. Los predictores de danza (40 rasgos por modalidad) resumen la pose en la misma ventana: velocidad media y máxima por articulación (muñecas, codos, tobillos, rodillas, caderas), dispersión por eje del punto medio de cadera (rebote vertical), correlación de trayectorias espejadas izquierda-derecha, asimetría de velocidades, autosemejanza de movimiento frente a compases previos, confianza media y fracción de frames válidos. Ambas modalidades usan la misma rejilla de 30 fps, de modo que no hay desalineación temporal."));
cuerpo.push(h2("4.2 Condiciones, validación y pruebas"));
cuerpo.push(p("Se comparan siete condiciones de rasgos: audio (A), danza 2D (D2), danza 3D estimada (D3), audio+danza 2D, audio+danza 3D, audio+2D+3D, y el control negativo audio+danza ajena, en el que cada canción recibe la danza de otra canción emparejada por posición relativa dentro de la pieza. El modelo es ridge estandarizado con selección de alpha por RidgeCV dentro de cada pliegue; la validación es leave-one-song-out (toda canción sale junta: ningún rasgo de una canción participa en el entrenamiento de su propia predicción). La métrica primaria es la correlación de Spearman fuera de muestra, agregada por canción para las pruebas pareadas: Δ propio = ρ(A+danza) − ρ(A) por canción, contrastado contra cero (permutación de signos unilateral) y contra el Δ del control ajena, con corrección de Holm sobre los cinco descriptores. Como verificación contra la objeción de linealidad, se repitieron las condiciones clave con gradient boosting (HistGradientBoostingRegressor, 250 iteraciones), y como robustez, todo el análisis con la banda completa de charts pump-single."));

// 5. Resultados
cuerpo.push(h1("5. Resultados"));
cuerpo.push(pRuns([
  ["El audio predice la estructura mejor que la danza en los cinco descriptores, y añadir la danza no lo mejora. ", true],
  [`En la banda 9–20, el modelo de audio alcanza ρ = ${f3(rA.dens_z.A.rho_pooled)} en densidad, ${f3(rA.rep_score.A.rho_pooled)} en repetición, ${f3(rA.espejo_score.A.rho_pooled)} en espejo, ${f3(rA.entropia_carriles.A.rho_pooled)} en entropía de carriles y ${f3(rA.balance_izq_der.A.rho_pooled)} en balance. La danza 2D sola queda entre ${f3(rA.dens_z.D2.rho_pooled)} (densidad) y ${f3(rA.balance_izq_der.D2.rho_pooled)} (balance); la 3D estimada es equivalente a la 2D. Al añadirlas al audio, ningún descriptor mejora y la densidad incluso cae (${f3(rA.dens_z["A+D2"].rho_pooled)} frente a ${f3(rA.dens_z.A.rho_pooled)} con 2D). La Tabla 2 y la Figura 1 muestran el patrón completo.`, false],
]));
cuerpo.push(tituloTabla("Tabla 2: Correlación de Spearman fuera de muestra por descriptor y condición (banda 9–20, ridge, LOO por canción)"));
cuerpo.push(tabla(
  ["Descriptor", ...CONDS.map(c => NOMBRES_COND[c])],
  OBJ.map(o => [NOMBRES_OBJ[o], ...CONDS.map(c => f3(rA[o][c].rho_pooled))]),
  [25, 11, 11, 11, 12, 12, 18]
));
cuerpo.push(...figura("fig1_rho_objetivo_condicion.png",
  "Figura 1: ρ fuera de muestra por descriptor y condición. Las columnas de audio+danza no superan a la de audio en ningún descriptor."));
cuerpo.push(pRuns([
  ["Las pruebas pareadas por canción descartan el criterio de HE0. ", true],
  [`El Δ del aporte propio (mediana por canción de ρ(A+danza 2D) − ρ(A)) es ${f4(rA.dens_z.pruebas.propia_2d.delta_mediana)} en densidad, ${f4(rA.rep_score.pruebas.propia_2d.delta_mediana)} en repetición, ${f4(rA.espejo_score.pruebas.propia_2d.delta_mediana)} en espejo, ${f4(rA.balance_izq_der.pruebas.propia_2d.delta_mediana)} en balance y ${f4(rA.entropia_carriles.pruebas.propia_2d.delta_mediana)} en entropía, con p de permutación entre 0.24 y 1.00 (Holm ≥ 0.98 en los cuatro descriptores con Δ negativo). El contraste directo propio contra ajena tampoco favorece a la danza propia en ningún descriptor (Tabla 3): donde el Δ propio es positivo (balance), el control ajena es estadísticamente indistinguible.`, false],
]));
cuerpo.push(tituloTabla("Tabla 3: Pruebas pareadas HE0 por canción (banda 9–20, ridge)"));
cuerpo.push(tabla(
  ["Descriptor", "Δ propio 2D", "p (perm.)", "p (Holm)", "Δ propio−ajena", "p (perm.)"],
  OBJ.map(o => [
    NOMBRES_OBJ[o],
    f4(rA[o].pruebas.propia_2d.delta_mediana),
    rA[o].pruebas.propia_2d.p_perm.toFixed(4),
    rA[o].pruebas.propia_2d.p_holm.toFixed(4),
    f4(rA[o].pruebas.propia_mayor_que_ajena.delta_mediana),
    rA[o].pruebas.propia_mayor_que_ajena.p_perm.toFixed(4),
  ]),
  [30, 14, 14, 14, 14, 14]
));
cuerpo.push(...figura("fig2_delta_propia_vs_ajena.png",
  "Figura 2: incremento de ρ al añadir la danza al modelo de audio (media por canción, IC 95 % bootstrap). El propio (azul) es indistinguible del control ajena (gris) y no supera de forma consistente el cero."));
cuerpo.push(...figura("fig3_densidad_predicho_real.png",
  "Figura 3: densidad relativa predicha contra real (fuera de muestra) para audio (izquierda) y audio+danza 2D (derecha). Las nubes son prácticamente idénticas."));
cuerpo.push(...figura("fig4_distribucion_delta.png",
  "Figura 4: distribución por canción del Δ propio para densidad y repetición. Las medianas (línea punteada) caen sobre o bajo el cero."));
cuerpo.push(h2("5.1 Verificaciones"));
const filasVerif = [];
for (const o of OBJ) {
  filasVerif.push(["Todos los pump-single (" + resTodos.n_charts + " charts)", NOMBRES_OBJ[o],
    f3(rT[o].A.rho_pooled), f3(rT[o]["A+D2"].rho_pooled),
    f4(rT[o].pruebas.propia_2d.delta_mediana), rT[o].pruebas.propia_2d.p_perm.toFixed(4)]);
}
if (hgb) {
  for (const o of OBJ) {
    filasVerif.push(["Gradient boosting (banda 9–20)", NOMBRES_OBJ[o],
      f3(hgb[o].A.rho_pooled), f3(hgb[o]["A+D2"].rho_pooled),
      f4(hgb[o].prueba_A_mas_D2.delta_mediana), hgb[o].prueba_A_mas_D2.p_perm.toFixed(4)]);
  }
}
cuerpo.push(p("Dos verificaciones cierran las objeciones obvias. Primera, la robustez: con los " + resTodos.n_charts + " charts pump-single de todos los niveles (" + fN(resTodos.n_filas) + " compases) el patrón no cambia. Segunda, la no linealidad: " + (hgb
  ? "con gradient boosting, el orden de los resultados es el mismo y el Δ del aporte de la danza sigue sin ser positivo (Tabla 4)."
  : "la réplica con gradient boosting estaba en ejecución al cierre de este informe y se anexará; la evidencia lineal y de robustez es, no obstante, convergente.")));
cuerpo.push(tituloTabla("Tabla 4: Verificaciones (ρ de audio, ρ de audio+danza 2D, Δ propio y su p)"));
cuerpo.push(tabla(
  ["Verificación", "Descriptor", "ρ(A)", "ρ(A+D2)", "Δ propio", "p (perm.)"],
  filasVerif,
  [26, 28, 11, 11, 12, 12]
));

// 6. Análisis y discusión
cuerpo.push(h1("6. Análisis y discusión"));
cuerpo.push(pRuns([
  ["Tres lecturas se desprenden de los resultados. ", false],
  ["Primera: la estructura de los charts sí es predecible, pero el audio ya contiene la mayor parte de lo predecible. ", true],
  [`La densidad relativa por compás se predice con ρ = ${f3(rA.dens_z.A.rho_pooled)} fuera de muestra con un modelo lineal sobre rasgos de audio por compás, un resultado que replica y extiende el del piloto del capítulo 4 (ρ = 0.45 en 16 canciones, ahora 35 canciones y 92 charts) y que confirma al compás como la escala donde vive la señal. La repetición, el espejo y la entropía de carriles también son parcialmente predecibles desde el audio (${f3(rA.rep_score.A.rho_pooled)}, ${f3(rA.espejo_score.A.rho_pooled)} y ${f3(rA.entropia_carriles.A.rho_pooled)}).`, false],
]));
cuerpo.push(pRuns([
  ["Segunda: la danza refleja la estructura, pero no añade nada sobre el audio. ", true],
  [`La danza 2D sola predice densidad con ρ = ${f3(rA.dens_z.D2.rho_pooled)} y los demás descriptores entre ${f3(rA.entropia_carriles.D2.rho_pooled)} y ${f3(rA.rep_score.D2.rho_pooled)}: la coreografía efectivamente se sincroniza con la música y hereda su organización. Pero ese contenido es redundante con el audio: al agregarlo, la predicción no mejora en ningún descriptor, y donde la correlación de la danza con la estructura es más alta (densidad), el efecto conjunto es incluso levemente peor por el ruido añadido en 35 canciones. El control de danza ajena se comporta igual que la propia, como corresponde a un portador de información redundante con el audio.`, false],
]));
cuerpo.push(pRuns([
  ["Tercera: lo que queda sin explicar tampoco lo explica la danza. ", true],
  [`El balance izquierda-derecha es esencialmente impredecible desde ambas modalidades (ρ entre ${f3(rA.balance_izq_der.D2.rho_pooled)} y ${f3(rA.balance_izq_der.A.rho_pooled)} con audio, negativo con 3D): la elección de qué mitad del pad usar parece una decisión de autoría del chart, no de la música ni del baile. Este es precisamente el tipo de estructura que PE1 buscaba rastrear, y en este corpus no es observable ni en el audio ni en la coreografía.`, false],
]));

// 7. Veredicto
cuerpo.push(h1("7. Veredicto HE0 y respuesta a PE1"));
cuerpo.push(pRuns([
  ["HE0 no se sostiene en este corpus con estos rasgos. ", true],
  ["El criterio de la matriz de consistencia exigía Δ > 0 y Δ > control negativo; el Δ propio es nulo o negativo en cuatro de cinco descriptores (con p de permutación ≥ 0.98 tras Holm en densidad y repetición) y el único positivo (balance, " + f4(rA.balance_izq_der.pruebas.propia_2d.delta_mediana) + ") no supera al control ajena (p = " + rA.balance_izq_der.pruebas.propia_mayor_que_ajena.p_perm.toFixed(4) + "). Debe registrarse como resultado nulo, no como fallo metodológico: el plan definió la premisa como empíricamente falsable y anticipó esta rama de degradación."],
]));
cuerpo.push(p("La respuesta a PE1 en los términos del diagnóstico: la organización estructural de los charts reales que queda sin explicar por el audio (el residuo de densidad, el balance de carriles, buena parte de la entropía) no es observable en la coreografía de este corpus mediante rasgos cinemáticos por compás, ni de forma incremental ni de forma exclusiva. En la medida en que la danza refleja estructura, refleja la estructura que el audio ya explica."));

// 8. Implicaciones para el plan
cuerpo.push(h1("8. Implicaciones para el plan"));
cuerpo.push(p("Este resultado condiciona el diseño en tres direcciones, ninguna de las cuales invalida el objetivo general. Primera: la línea base de audio queda consolidada como el comparador fuerte del contraste preregistrado; el plan ya la trataba como primaria, y ahora tiene una réplica adicional a escala de compás. Segunda: la justificación de la partitura condicionada por danza no puede apoyarse en información incremental de estructura a escala de compás; el valor del brazo de danza, si existe, debe buscarse donde este experimento no mira: rasgos de movimiento más finos que la cinemática agregada (motivos, formaciones, pausas marcadas), o una función distinta de la predecibilidad, como la coherencia de estilo con el video del artista o la novedad frente a la línea base. Tercera: el resultado nulo es en sí mismo un hallazgo defendible ante el problema general: determinar en qué medida la estructura derivada de la coreografía mejora la utilidad de los charts es una pregunta con respuesta posible «en ninguna medida apreciable», y el corpus de 130 canciones del inventario (75 con fuentes completas) permite cerrarla con más potencia cuando el pipeline termine de subir las canciones restantes."));
cuerpo.push(p("Recomendaciones concretas: ejecutar la HE0 formal preregistrada (PR0) cuando el corpus esté completo (las 75 canciones con fuentes) y antes del congelamiento del diseño; registrar este experimento como evidencia previa de dirección nula en el preregistro; y si se desea dar a la danza una última oportunidad informativa, hacerla con rasgos de motivo (no de compás) y con la muestra completa, declarando de antemano que un segundo nulo cierra esa rama."));

// 9. Limitaciones
cuerpo.push(h1("9. Limitaciones"));
cuerpo.push(p("Cuatro limitaciones acotan la generalización. Primera, los rasgos de danza son cinemática agregada por compás (velocidades, simetrías, autosemejanza); no capturan motivos ni formaciones, y la conclusión vale para esta representación, no para toda la información de la coreografía. Segunda, la pose 3D es estimada por cinemática inversa desde la 2D (estimated_ik) sin elegibilidad declarada para 3D real, por lo que el brazo 3D es una ablación derivada, no una modalidad independiente. Tercera, la cobertura temporal es la de las 35 canciones completas subidas a Drive al momento del análisis (de 130 en inventario y 75 con fuentes completas); el patrón es estable en las dos bandas de dificultad, pero la potencia final depende del corpus completo. Cuarta, los charts provienen de la comunidad UCS (K-pop), no del catálogo oficial de Pump It Up; las convenciones de autoría comunitarias pueden diferir de las oficiales en justamente lo que este diagnóstico mide (repetición, espejo, balance)."));

// 10. Artefactos
cuerpo.push(h1("10. Artefactos y reproducibilidad"));
cuerpo.push(p("Todo el pipeline es reproducible desde los scripts del proyecto: crawl_dataset2_bfs.py (mapa del árbol de Drive), descargar_dataset2_curl.py (descarga con validación), construir_dataset_compas.py (tabla por compás: dataset_compas.parquet), experimento_he0.py (condiciones ridge, LOO, pruebas), experimento_he0_hgb.py (verificación no lineal) y figuras_he0.py (figuras). Los resultados crudos se entregan en JSON (resultados_he0.json y resultados_he0_todos.json, con las correlaciones por canción para auditoría) y las predicciones fuera de muestra en predicciones_oof.parquet. El paquete entregado en download/ incluye este informe, las cuatro figuras y los resultados en JSON y CSV."));

// ── documento ──
const doc = new Document({
  styles: {
    default: {
      document: {
        run: { font: { ascii: "Times New Roman", eastAsia: "SimSun" }, size: 24, color: "000000" },
        paragraph: { spacing: { line: 312 } },
      },
      heading1: {
        run: { font: { ascii: "Times New Roman", eastAsia: "SimHei" }, size: 32, bold: true, color: "000000" },
        paragraph: { spacing: { before: 360, after: 160, line: 312 }, outlineLevel: 0 },
      },
      heading2: {
        run: { font: { ascii: "Times New Roman", eastAsia: "SimHei" }, size: 30, bold: true, color: "000000" },
        paragraph: { spacing: { before: 240, after: 120, line: 312 }, outlineLevel: 1 },
      },
    },
  },
  sections: [
    { // Portada
      properties: {
        page: { size: { width: 11906, height: 16838 }, margin: { top: 0, bottom: 0, left: 0, right: 0 } },
      },
      children: buildCoverR1({
        title: "Prueba de premisa a escala de compás",
        subtitle: "¿Aporta la coreografía información de estructura de charts más allá del audio?",
        englishLabel: "PREMISE TEST REPORT",
        metaLines: [
          "Hipótesis HE0 · Problema específico PE1 (diagnóstico)",
          "Plan de tesis: Evaluación del aporte coreográfico en la generación de charts para Pump It Up",
          "Corpus UCS K-pop (DATASET2): 35 canciones · 260 charts · 12 306 compases alineados",
          "3 de diciembre de 2026",
        ],
        footerLeft: "Proyecto de tesis PIU",
        footerRight: "2026-12-03",
        palette: { bg: P.bg, accent: P.accent, ...P.cover },
      }),
    },
    { // Índice (números romanos)
      properties: {
        type: SectionType.NEXT_PAGE,
        page: {
          size: { width: 11906, height: 16838 },
          margin: { top: 1440, bottom: 1440, left: 1701, right: 1417 },
          pageNumbers: { start: 1, formatType: NumberFormat.UPPER_ROMAN },
        },
      },
      footers: {
        default: new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER,
          children: [new TextRun({ children: [PageNumber.CURRENT], size: 18, color: "808080" })] })] }),
      },
      children: [
        new Paragraph({
          alignment: AlignmentType.CENTER, spacing: { before: 480, after: 360 },
          children: [new TextRun({ text: "Índice", bold: true, size: 32,
            font: { ascii: "Times New Roman", eastAsia: "SimHei" } })],
        }),
        new TableOfContents("Índice", { hyperlink: true, headingStyleRange: "1-2" }),
        new Paragraph({
          spacing: { before: 200 },
          children: [new TextRun({
            text: "Nota: este índice se genera mediante códigos de campo. Para actualizar los números de página, haga clic derecho sobre el índice y elija «Actualizar campos».",
            italics: true, size: 18, color: "888888" })],
        }),
      ],
    },
    { // Cuerpo (números arábigos desde 1)
      properties: {
        type: SectionType.NEXT_PAGE,
        page: {
          size: { width: 11906, height: 16838 },
          margin: { top: 1440, bottom: 1440, left: 1701, right: 1417 },
          pageNumbers: { start: 1, formatType: NumberFormat.DECIMAL },
        },
      },
      headers: {
        default: new Header({ children: [new Paragraph({ alignment: AlignmentType.RIGHT,
          children: [new TextRun({ text: "Prueba de premisa HE0 · Corpus UCS K-pop (DATASET2)",
            size: 18, color: "808080", font: { ascii: "Times New Roman" } })] })] }),
      },
      footers: {
        default: new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER,
          children: [new TextRun({ children: [PageNumber.CURRENT], size: 18, color: "808080" })] })] }),
      },
      children: cuerpo,
    },
  ],
});

Packer.toBuffer(doc).then((buf) => {
  fs.writeFileSync(SALIDA, buf);
  console.log("Informe generado:", SALIDA, (buf.length / 1024).toFixed(0) + " KB");
});
