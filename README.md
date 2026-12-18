# Generación de charts de Pump It Up con condicionamiento audio–coreografía

> **Versión vigente de la experimentación (v3, diciembre de 2026):** el paquete reproducible actualizado está en [`04_experimentacion_v3/`](04_experimentacion_v3/README.md). Incluye las fuentes, protocolos, cuaderno de limpieza/EDA, descargador y verificador del conjunto procesado, y la guía de ejecución. El corpus no se publica aquí.
>
> Esta fase evaluó 108 canciones, 537 charts y 53 grupos de artista con cinco particiones externas agrupadas por artista. El F1 macro de cabeza y panel a 50 ms fue 0.1706 con audio, 0.1690 con audio y pose 2D, y 0.1406 con pulso y dificultad. La diferencia multimodal–audio fue −0.0016 (IC descriptivo del 95 % [−0.0047, 0.0022]); no se demostró mejora al añadir pose. Es una evaluación retrospectiva, no una prueba confirmatoria independiente.
>
> Los apartados históricos de este README describen experimentos anteriores y se conservan como registro de desarrollo.


Código experimental completo, desde la primera etapa (adquisición del corpus)
hasta la última (generador neuronal por posición sobre 75 canciones), de la
experimentación de la tesis sobre generación de charts de Pump It Up a partir
de audio y coreografía 2D. Repositorio anónimo para revisión: no contiene
datos personales ni material protegido; el corpus no se redistribuye y se
descarga desde el Drive del proyecto con los scripts de la etapa 1.

La pregunta experimental global: **¿aporta la coreografía (pose 2D del video)
algo a la generación del chart, más allá del audio?** El código la responde en
tres granularidades crecientes (compás → posición de rejilla → selección de
panel) y documenta también los resultados negativos, que son parte del
hallazgo: ni la prueba de premisa por compás (HE0), ni el generador por
posición (condiciones B frente a A), ni la sonda de selección encuentran señal
utilizable de la pose más allá del audio en este corpus.

## Estructura

```
├── 01_corpus_drive/           Etapa 1: adquisición del corpus UCS (Drive)
│   ├── crawl_dataset2_bfs.py    rastreo recursivo del árbol de carpetas
│   ├── analizar_tree_map.py     resumen del árbol (canciones, artefactos)
│   ├── dump_indice.py           vuelco del índice de control (xlsx)
│   ├── seleccionar_canciones.py criterios de elegibilidad del corpus
│   ├── descargar_dataset2*.py   descarga (gdown y curl) de los artefactos
│   └── inspeccionar_*.py        inspección de estado/control/artefactos
├── 02_experimentos_compas/    Etapa 2: prueba de premisa HE0 + mejora de línea base
│   ├── construir_dataset_compas.py  tabla canción × chart × compás
│   ├── construir_features_v2.py     39 rasgos del arsenal del dominio
│   ├── experimento_he0.py           HE0: ridge LOO por canción (7 condiciones)
│   ├── experimento_he0_hgb.py       verificación con gradient boosting
│   ├── mejora_modelo_v2.py          mejora de la línea base de audio
│   ├── nps_condicionado.py          presupuesto global por nivel (NPS)
│   ├── figuras_*.py, verificar_tabla.py, numeros_capitulo.py
│   └── informe_*.js                informes .docx (Node, paquete docx)
├── 03_pipeline_generador/     Etapa 3: generador neuronal por posición (fases 1–5)
│   ├── ssc_parser.py               parser .ssc propio (calibrado 0 ms vs toolchain)
│   ├── fase1_auditoria.py …        auditoría del corpus (40 canciones)
│   ├── extraer_audio10ms.py        log-mel 80 + onsets + RMS + percusivos HPSS
│   ├── fase1b_verificacion.py      adjudicación del timing jsonl vs parser por audio
│   ├── fase3a_build_dataset.py     dataset por posición (24 pos/pulso, 75 canciones)
│   ├── fase3b_train.py             entrenamiento v1 (A–E) + línea base
│   ├── fase3c_infer_eval.py        inferencia y evaluación (F1 de eventos)
│   ├── fase3d_gen_ssc.py           generación de .ssc verificables
│   ├── fase4a_diagnostico.py       oráculos de presupuesto, panel, acordes
│   ├── fase4b_train_v2.py          v2: correcciones (logits, E*, percusivos)
│   ├── fase4c/4d_*.py              evaluación v2 + figuras + .ssc
│   ├── fase5a/5b/5b2_*.py          re-rastreo y descarga del corpus ampliado (75)
│   ├── fase5c_probe_seleccion.py   sonda: ¿dónde podría aportar la pose?
│   ├── fase5d_train_v3.py          entrenador v3 (todas las canciones)
│   ├── fase5e_infer_eval_v3.py     evaluación v3 (15 corridas finales)
│   └── correr_todos.sh             corrida completa v1 (5 condiciones × 3 semillas)
└── registro_experimentos.md    bitácora completa (34 entradas: qué, resultado, decisión)
```

## Requisitos

Python 3.12 con: `numpy pandas scipy scikit-learn librosa soundfile torch
matplotlib gdown openpyxl pyarrow` (ver `requirements.txt`; torch CPU es
suficiente: todo el entrenamiento se diseñó y ejecutó en CPU, 2 hilos).
Los informes `.docx` de la etapa 2 usan Node con el paquete `docx`.

Instalación:

```bash
python3 -m pip install -r requirements.txt   # torch CPU: --index-url https://download.pytorch.org/whl/cpu
```

## Datos (no incluidos)

El código espera el corpus en `work/` bajo la raíz del repositorio:

```
work/dataset2_2026-12-03/   # etapa 2: dataset por canción del primer corpus (40)
work/piu_2026_12_03/raw/    # etapa 3: audio mp3, .ssc fuente, events jsonl,
                           #         pose alineada (npz) y manifiestos por canción
work/piu_2026_12_03/features/   # extraídos por extraer_audio10ms.py
work/piu_2026_12_03/dataset/    # construidos por fase3a_build_dataset.py
```

El corpus completo (75 canciones K-pop con video, pose 2D/3D y charts UCS)
se obtiene con los scripts de la etapa 1; los videos no se descargan (el
pipeline usa la pose ya alineada del toolchain). Los identificadores de
carpeta de Drive están en los propios scripts de rastreo.

## Orden de ejecución

Etapa 1 (corpus, primera versión de 40 canciones):

```bash
cd 01_corpus_drive
python3 -I crawl_dataset2_bfs.py          # árbol completo → tree_map_full.json
python3 -I analizar_tree_map.py            # resumen por canción y artefacto
python3 -I seleccionar_canciones.py        # elegibilidad
python3 -I descargar_dataset2_curl.py      # descarga de artefactos (sin videos)
```

Etapa 2 (prueba de premisa por compás y mejora de línea base):

```bash
cd 02_experimentos_compas
python3 -I construir_dataset_compas.py     # tabla por compás (35 canciones)
python3 -I experimento_he0.py              # HE0: ridge LOO, 7 condiciones
python3 -I experimento_he0_hgb.py           # verificación no lineal
python3 -I construir_features_v2.py        # 39 rasgos del arsenal
python3 -I mejora_modelo_v2.py             # línea base mejorada (boosting)
python3 -I nps_condicionado.py             # dificultad como condición, no predicción
python3 -I figuras_he0.py && python3 -I figuras_mejora_v2.py
python3 -I verificar_tabla.py              # comprobación de las cifras del informe
```

Etapa 3 (generador por posición; fases en orden):

```bash
cd 03_pipeline_generador
python3 -I fase1_auditoria.py              # conteos jsonl vs .ssc
python3 -I extraer_audio10ms.py            # features de audio a 100 fps
python3 -I fase1b_verificacion.py          # timing adjudicado por audio
python3 -I fase3a_build_dataset.py          # dataset v1 (37 canciones)
./correr_todos.sh                          # v1: A–E × 3 semillas
python3 -I fase3c_infer_eval.py            # evaluación v1
python3 -I fase4a_diagnostico.py           # oráculos + defectos de v1
python3 -I fase4b_train_v2.py A 0 pilot 26 # piloto de épocas (E* = 10)
python3 -I fase4b_train_v2.py <cond> <sem> final 10   # 15 corridas v2
python3 -I fase4c_infer_eval_v2.py         # evaluación v2 + contrastes pareados
python3 -I fase4d_figuras_ssc_v2.py        # figuras y .ssc del mejor modelo
# ampliación del corpus a 75 canciones:
python3 -I fase5a_crawl_drive.py           # árbol nuevo (75 UCS)
python3 -I fase5b_descargar_nuevo.py        # descarga (gdown + curl de respaldo)
python3 -I fase5b2_retry_curl.py            # recuperación de rebeldes
python3 -I fase1b_verificacion.py          # re-auditoría con 75
python3 -I fase3a_build_dataset.py          # dataset v3 (75 canciones)
python3 -I fase5c_probe_seleccion.py        # sonda de selección (pose vs audio)
python3 -I fase5d_train_v3.py A 0 pilot 26  # piloto v3 (E* = 12)
python3 -I fase5d_train_v3.py <cond> <sem> final 12     # 15 corridas v3
python3 -I fase5e_infer_eval_v3.py         # evaluación v3 + v1↔v2↔v3
```

## Resultados clave (test nunca visto, agrupado por canción)

| Experimento | Métrica | Audio | Audio + pose | Lectura |
|---|---|---|---|---|
| HE0 por compás (LOO, 35 canc.) | $\rho$ densidad | 0.420 | 0.410 | la danza no mejora al audio |
| Generador v2 (4 canc. test, F1 ±25 ms) | F1 | 0.610 | 0.615 | B−A +0.010, IC 95 % [−0.016, +0.040] |
| Control de uso (pose ajena) | F1 | — | 0.584 | B−C +0.034 [0.023, 0.046]: la red usa la pose propia |
| Destilación (E: entrena con pose, genera sin) | F1 | 0.610 | 0.501 (E) | sin pose en generación cuesta −0.104 |
| Sonda de selección (panel top-1) | acierto | 0.402 | 0.379 (solo pose) | la pose no predice mejor el panel |
| Presupuesto por nivel (NPS) | $\rho$ | nivel solo: 0.815 | nivel + audio: 0.831 | la dificultad es condición, no predicción |

La bitácora completa (34 entradas, éxitos y fallos con su corrección) está en
`registro_experimentos.md`.

## Reproducibilidad

Todas las corridas fijan semillas (0, 1, 2 por condición); el protocolo
iguala rejilla, ventanas, decodificador y presupuesto entre condiciones y solo
cambia la información de entrada; el split por canción lo trae el propio
corpus (`song_manifest.json`); el test no participa de ninguna decisión. El
entrenamiento completo (15 corridas) cabe en CPU en menos de una hora.

## Licencia

MIT (ver `LICENSE`). El corpus y los charts originales no se redistribuyen;
este repositorio contiene solo código propio y resultados agregados.

