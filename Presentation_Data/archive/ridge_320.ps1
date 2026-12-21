# Train and test by default. Also accepts --cv, --train-only, --evaluate-only or --predict WAV ...
$ErrorActionPreference = 'Stop'
$python = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $python -PathType Leaf)) { throw "Missing project Python at $python" }
& $python -B -u (Join-Path $PSScriptRoot 'ridge_320.py') @args
exit $LASTEXITCODE
