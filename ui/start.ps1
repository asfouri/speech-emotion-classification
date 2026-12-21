# Run from the project root with .\ui\start.ps1
$ErrorActionPreference = 'Stop'
$python = Join-Path (Split-Path -Parent $PSScriptRoot) '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $python -PathType Leaf)) { throw "Missing project Python at $python" }
& $python -B -u (Join-Path $PSScriptRoot 'app.py') --open @args
exit $LASTEXITCODE
