# Train and evaluate the winning setup. Forward --cv, --train-only, --force or --workers N.
$ErrorActionPreference = 'Stop'
$python = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $python -PathType Leaf)) { throw "Missing project Python at $python" }
& $python -B -u (Join-Path $PSScriptRoot 'final_model_566.py') @args
exit $LASTEXITCODE
