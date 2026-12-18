$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$Python = Join-Path $Root '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $Python)) { throw 'Falta .venv. Consulta README.md para instalar el entorno.' }
if (-not (Test-Path -LiteralPath (Join-Path $Root 'data\manifest.json'))) { throw 'Faltan los datos v3. Ejecuta primero: python download_dataset.py --file-id ID_DEL_ARCHIVO' }
$env:OMP_NUM_THREADS = '2'; $env:OPENBLAS_NUM_THREADS = '2'; $env:CUBLAS_WORKSPACE_CONFIG = ':4096:8'; $env:PYTHONUTF8 = '1'
Set-Location -LiteralPath $Root
& $Python -c "import torch; print('PyTorch',torch.__version__,'CUDA',torch.version.cuda); assert torch.cuda.is_available(), 'Se requiere una GPU NVIDIA con CUDA'; print('GPU',torch.cuda.get_device_name())"
if ($LASTEXITCODE -ne 0) { throw 'Verificación PyTorch/CUDA fallida.' }
& $Python 'src\verify_dataset.py'; if ($LASTEXITCODE -ne 0) { throw 'Falló la verificación de datos.' }
$HybridSrc = Join-Path $Root 'candidates\hybrid\src'
New-Item -ItemType Directory -Force -Path $HybridSrc | Out-Null
foreach ($Name in @('common.py','dataset.py','networks.py','timing.py','train.py')) { Copy-Item -LiteralPath (Join-Path $Root "src\$Name") -Destination $HybridSrc -Force }
for ($Fold = 0; $Fold -lt 5; $Fold++) {
  Write-Host "=== Fold ${Fold}: modelo base ===" -ForegroundColor Cyan
  & $Python 'src\train.py' '--fold' "$Fold"; if ($LASTEXITCODE -ne 0) { throw "Falló train.py en fold ${Fold}." }
  Write-Host "=== Fold ${Fold}: candidato híbrido ===" -ForegroundColor Cyan
  & $Python 'src\train_hybrid.py' '--fold' "$Fold"; if ($LASTEXITCODE -ne 0) { throw "Falló train_hybrid.py en fold ${Fold}." }
  Write-Host "=== Fold ${Fold}: evaluación externa ===" -ForegroundColor Cyan
  & $Python 'src\evaluate.py' '--fold' "$Fold"; if ($LASTEXITCODE -ne 0) { throw "Falló evaluate.py en fold ${Fold}." }
}
Write-Host '=== Reajuste de despliegue ===' -ForegroundColor Cyan
& $Python 'src\refit.py'; if ($LASTEXITCODE -ne 0) { throw 'Falló el reajuste de despliegue.' }
& $Python 'src\verify_checkpoints.py'; if ($LASTEXITCODE -ne 0) { throw 'Falló la verificación de checkpoints.' }
Write-Host "Ejecución completa. Resultados: $Root\results; modelos: $Root\models" -ForegroundColor Green
