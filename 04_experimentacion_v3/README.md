# Experimentación v3 — Pump It Up

Este ZIP contiene fuentes de entrenamiento y evaluación, protocolos fijados, descargador y verificador de datos, ejecutor de PowerShell, y un cuaderno de limpieza/EDA reproducible sobre el paquete procesado. No incluye medios crudos, características, etiquetas, checkpoints ni resultados externos de v3.

## Datos

La carpeta Drive indicada es [https://drive.google.com/drive/u/0/folders/1OiWmQDiMsshynrAgR-3A1DdoMfZw1lcj](https://drive.google.com/drive/u/0/folders/1OiWmQDiMsshynrAgR-3A1DdoMfZw1lcj). La entrada exacta del entrenamiento es el ZIP procesado de **108 canciones, 537 charts y 53 grupos de artista**, ubicado aparte en `datos_para_Drive/` de esta entrega. Súbelo a Drive, configura su identificador en `data_source.json` o pásalo al descargador. El corpus crudo sirve para preservar y rehacer fuentes; el entrenamiento reproducible descarga los derivados exactos que consumió v3.

```powershell
python download_dataset.py --file-id ID_DEL_ZIP_EN_DRIVE
```

La descarga valida SHA-256 del archivo, manifiesto, hashes de características/etiquetas, dimensiones, valores finitos y separación de grupos antes de instalar `data/`.

## Entorno y ejecución completa

La corrida de referencia usó Python 3.12, PyTorch 2.8.0+cu128, CUDA 12.8 y NVIDIA RTX 4060 Ti. Instala y ejecuta desde PowerShell en esta carpeta:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements-cuda.txt
python download_dataset.py --file-id ID_DEL_ZIP_EN_DRIVE
python src/verify_dataset.py
.\run_experiment.ps1
```

El lanzador procesa secuencialmente los cinco folds, entrena la condición base y la candidata híbrida, evalúa cada fold externo y reajusta los modelos de despliegue. Conserva checkpoints parciales y registros locales en `models/`, `candidates/` y `results/`. Para ejecutar solo análisis y gráficos instala `requirements-analysis.txt` y abre `Auditoria_limpieza_EDA_v3.ipynb` después de descargar los datos.

## Configuración por defecto

La especificación íntegra está en `protocol.json`, `search_protocol.json`, `evaluation_protocol.json` y `deployment_protocol.json`: cinco folds agrupados por artista; semillas 11, 23 y 37; 244 rasgos de audio, 127 de pose y 12 de ritmo; colocador temporal multirresolución más selector GRU condicional; AdamW, tasa inicial 0.0006, weight decay 0.001, hasta 64 épocas con mínimo 16 y paciencia 12; umbrales y decodificadores seleccionados solo en validación interna. Se comparan audio, audio con pose y pulso con dificultad. La métrica primaria es F1 macro por canción de coincidencia temporal y panel a 50 ms.

El evaluador también puede calcular contrastes pareados v3–v2 si se proporcionan las métricas agregadas v2 en `reference/v2/results/`. El repositorio público de código no distribuye esos resultados; sin ellos, la evaluación v3 y sus comparaciones internas se ejecutan normalmente y se omiten solo las diferencias históricas.

## Alcance

La evaluación es retrospectiva y comparte la población histórica con v2; no constituye una prueba confirmatoria prístina. Los resultados automáticos no sustituyen la revisión de charts por anotadores, ni una validación perceptual o biomecánica.
