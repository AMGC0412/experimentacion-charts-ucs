# Registro de experimentos — corpus PIU (Drive DATASET2), 3-12-2026

Convención: cada entrada registra qué se corrió, qué pasó y qué se decidió.
Los fallos se documentan igual que los éxitos. Todos los scripts están en
`scripts/piu_2026_12_03/` y se ejecutan con `python3 -I`.

## Infraestructura y datos

| # | Experimento | Resultado | Decisión/corrección |
|---|-------------|-----------|---------------------|
| 0 | Auditoría de entorno (GPU/disco/paquetes) | Sin GPU (solo CPU, 2 hilos); 6,6 GB libres; librosa 0.10.2 OK; sin torch | Se instala torch 2.15 CPU; se diseña para CPU (modelo compacto, rejilla 24 pos/beat) |
| 1 | Descarga del Drive (40 carpetas UCS × 3 raíces) | 256/256 archivos OK (mp3 fuente, .ssc fuente, events, manifests, skeleton, quality) | UCS_000047/48 anidadas bajo ssc/UCS_000017 (raro pero manejado); 08_Videos editados NO se tocó |
| 2 | Extracción de audio a 10 ms (log-mel 80 + onset + rms + beats) | **FALLO 1**: `librosa.beat.beat_track` SEGFAULT en este entorno (numba/llvmlite), incluso con datos aleatorios | Se elimina beat_track; rejilla de beats y tempo se toman de `music_analysis.json` (toolchain, 37/40 canciones) |
| 3 | Extracción con ProcessPool (2 workers) | **FALLO 2**: BrokenProcessPool (trabajador muerto por el SIGSEGV) | Se pasa a secuencial (~1,5 s/canción) |
| 4 | Extracción v3 | OK 40/40 (37 con beats de music_analysis; UCS_000037/46/48 sin music_analysis — tempo 0) | Documentado; esas 3 canciones quedan fuera de los experimentos (también sin pose) |
| 5 | Construcción del dataset (48 pos/beat) | **FALLO 3**: log-mel guardado transpuesto (80, T) → indexado de frames roto (archivo de 2 GB por canción) | Se corrige la transposición → (T, 80); se reduce la rejilla a 24 pos/beat por presupuesto CPU |
| 6 | Dataset final (24 pos/beat) | OK: 37 canciones, 197 charts pump-single, 550 MB; split oficial train 32 / val 1 / test 4 | UCS_000037/46/48 excluidas (sin pose y sin song_manifest: el toolchain nunca las procesó); documentado |

## Auditoría (Fase 1)

| # | Comprobación | Resultado | Decisión |
|---|--------------|-----------|----------|
| 7 | Conteo jsonl vs .ssc fuente | 198/198 charts pump-single: conteo EXACTO (taps + hold_start = notas del .ssc; el jsonl añade hold_end) | Los .jsonl son fieles al .ssc fuente en notas |
| 8 | Tiempos jsonl vs parser (semántica StepMania) | 158 charts coinciden (≤5 ms); 40 divergen; mediana de medianas ≈ 0 | Divergencia concentrada en STOPS/DELAYS y compases raros |
| 9 | Causa de la divergencia | Compases de 192/32/48 filas: el jsonl sigue la fórmula de beats por compás (verificado en 744/744 eventos) pero su mapa beat→tiempo inserta huecos (p. ej. 9,697 s = 16 beats en UCS_000003) | El bug del toolchain está en beat→tiempo, no en los beats |
| 10 | UCS_000002 C007/C008 | Todos los eventos con time_s=None (el chart excede el audio) | Se usan con el mapa del parser (corrección documentada) |
| 11 | **Adjudicación por audio** (envolvente de onset a 10 ms) | De los 40 divergentes: 33 alinean mejor con jsonl, 7 con parser (los casos extremos: UCS_000015 +103 s y UCS_000032 favorecen al parser) | Mapa por chart elegido por audio (el árbitro); guardado en `audit_timing_audio.csv` |
| 12 | Sincronía visual/auditiva | 3 figuras de sincronía + 2 pistas de clic (26 s) generadas | `auditoria/fig_sincronia_*.png`, `auditoria/clic_*.wav` |
| 13 | Split oficial | train 32 / validation 1 / test 4 canciones; split_group = 1 canción (37 grupos); test con niveles 2-21 | No se cambia el split (regla del proyecto); la validación interna usa la canción oficial |

## Entrenamiento (Fase 3)

| # | Experimento | Resultado | Decisión |
|---|-------------|-----------|----------|
| 14 | Piloto A s0 | OK: ~10 s/época, val 2.93, 77 k parámetros, parada temprana ep 5 | Presupuesto viable: 15 corridas ≈ 15 min |
| 15 | Primera corrida B-E | **FALLO 4**: val=NaN desde la época 1 en todas las condiciones con pose | Causa: 10 canciones con NaN en f_pose (articulaciones no detectadas → velocidad/aceleración NaN) |
| 16 | Saneo de pose (NaN→0; la máscara de validez viaja como canal) | Dataset reconstruido; 0 NaN | Reentrenamiento de B/C/D/E |
| 17 | Corrida completa A/B/C/D/E × 3 semillas | (ver `eval/resumen_experimentos.json` y `registro_experimentos.csv`) | Métricas en el informe |

## Convenciones del protocolo

- Misma rejilla (24 pos/beat), ventanas de 8 beats, mismo decodificador (umbral 0.5 + NMS ±1), mismo presupuesto (máx 12 épocas, paciencia 3 sobre la canción de validación oficial) y mismas semillas (0,1,2) para TODAS las condiciones.
- Normalización: medias/desviaciones SOLO de train; espejo L/R (paneles + pose juntos) con p=0.5 solo al entrenar.
- El test (4 canciones, 25 charts) no se usa para entrenar, ajustar ni elegir modelos.
- Línea base simple: picos de la envolvente de onset con densidad ajustada al nivel medio de train + rotación de paneles (sin red).

## Diagnóstico v1 y v2 (3-12-2026, 2.ª sesión)

| # | Experimento | Resultado | Decisión |
|---|-------------|-----------|----------|
| 18 | Oráculos de presupuesto sobre v1 (A, 3 semillas) | Presupuesto N* 0.430 vs oráculo por canción (N=\|GT\|) 0.426 → **el número de notas NO es el problema**; oráculo por bloques de 4 beats 0.453 (+0.023) | Cabeza de densidad local DESCARTADA (no compensa); la pérdida está en el ORDENAMIENTO de posiciones |
| 19 | Panel vs mayoría | Mayoría de train: «C» (p=0.297); acierto esperado por mayoría en test: 0.209; cabeza v1: 0.22-0.24 → apenas por encima de predecir siempre C | v2: pos_weight 3 en paneles y embedding de nivel (los acordes suben con el nivel) |
| 20 | Acordes | GT de train: filas con ≥2 paneles ≈ 29 % (ver resumen v2); v1 predecía ~0.1 % | v2: pérdida de paneles con pos_weight 3 para reactivar acordes |
| 21 | Curvas de parada v1 | A paró en ép. media 2.8; **B/C/E en ép. 1-4** (val de 1 canción + paciencia 3) → **la comparación v1 de pose estaba invalidada por infradestrenamiento** | v2: presupuesto fijo de épocas E* elegido con validación interna estable |
| 22 | **BUG v1 encontrado** | `Red.forward` devolvía probabilidades (sigmoid) y la pérdida era `BCEWithLogitsLoss` → **sigmoid doble**: gradientes amortiguados (≤1/16) | v2: el modelo devuelve logits; sigmoid solo en inferencia |
| 23 | Piloto v2 (A, 26 épocas, val interna de 5 canciones agrupadas por canción) | val mínima en ép. 6 (0.944); meseta 6-12; sobreadjuste desde ép. 13 (→1.38) | **E* = 10** épocas fijas para TODAS las condiciones y semillas |
| 24 | v2 cambios de features | +2 canales percusivos HPSS (perc_onset, perc_rms) → 84 canales de audio | Reextracción 40/40 OK |
| 25 | v2 cambios de modelo | 3.ª conv dilatada (contexto ~6 beats), embedding de nivel (5 cubos × 8), muestreo balanceado por nivel, pérdida balanceada por ventana (clip 5-200), cosine LR | 96k parámetros (A) / 119k (B-E) |
| 26 | Corrida final v2 | A/B/C/D/E × 3 semillas, 10 épocas fijas, todo train+val (33 canciones) | Resultados en `eval_v2/resumen_v2.json` |
| 27 | **Resultados v2 (test, ±25 ms)** | A 0.610 · B 0.615 · C 0.584 · E 0.501 · D 0.214 (v1: 0.432/0.408/0.393/0.404/0.212) | Barrera rota: +0.18 en A. Pareadas: B−C +0.034 IC[0.023,0.046] 12/12 (la pose SÍ se usa); B−A +0.010 IC[−0.016,0.040] 5W/7L (redundante con el audio); E−A −0.104 (sin destilación gratuita). Panel 0.27 vs mayoría 0.21; acordes 3 % vs 13 % GT; Spearman densidad por bloques 0.16-0.19. Timing estimado desde audio: 0.26 (la rejilla de beats de music_analysis deriva; reporte separado) |

## Sesión 3-12-2026 (3.ª): datos nuevos del Drive + búsqueda dirigida de aporte de pose

| # | Experimento | Resultado | Decisión |
|---|-------------|-----------|----------|
| 28 | Re-rastreo del Drive del usuario (carpeta 1NF0oXMaF3GLxau7) | **75 UCS** (40 antes): 35 nuevas (049-091); 4 raíces: 08_Audios, 08_Coreografias 3D, 08_SSC, 08_Videos editados | Descargar todo menos videos (1283 archivos) |
| 29 | Descarga (gdown + curl fallback) | 1177 con gdown, 106 persistentes recuperados con `drive.usercontent.google.com` + curl | Corpus completo: 75/75 canciones con pose, audio, ssc, events, manifests |
| 30 | Split del corpus nuevo (song_manifest) | **53 train / 9 validation / 13 test**; los 4 test viejos (008/011/038/039) siguen en test → comparación v2↔v3 sin contaminación | Usar el split del dataset (agrupado por canción) |
| 31 | **Probe de selección: ¿dónde podría aportar la pose?** | En posiciones de nota GT, predecir panel/acorde/tipo desde POSE vs AUDIO vs AMBAS (37 canciones, test 4, 3 semillas): panel top1 POSE 0.379 < AUDIO 0.402 = AMBAS 0.402; acorde F1 POSE 0.169 < AUDIO 0.244 ≈ AMBAS 0.227; hold POSE 0.822 > AUDIO 0.801 (marginal); GT test: acordes 13,2 %, holds 14,8 %, mayoría panel 0.299 | **Ni en la selección (donde la biomecánica del pie debería importar) supera la pose al audio**; solo holds muestran +0,02 marginal |
| 32 | Rebuild v3 | features 10ms (75), re-auditoría jsonl-vs-parser (75), dataset v3 (fase3a) | dataset/ (75) nuevo; dataset_v2_40/ respaldado para reproducibilidad |
| 33 | Pipeline v3 con todos los datos | features 75/75; ssc_parser.py RECONSTRUIDO (calibrado contra jsonl: 0,0 ms en 12/15 charts; UCS_000091 fuente desfasada 2,9 s — la auditoría elige jsonl); auditoría re-hecha; dataset 75/75 (53 train / 9 val / 13 test) | dataset/ = v3; dataset_v2_40/ respaldado |
| 34 | Piloto A v3 (26 épocas, val interna 5 canciones, TAM 4000) | mejor época 10; meseta 10-16 (val 0,80-0,82); sube suave después | **E\* = 12** épocas fijas para las 15 corridas finales v3 |
