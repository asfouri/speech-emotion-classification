# Example: .\predict_new.ps1 "C:\Recordings\my voice.wav" ".\second.wav"
$ErrorActionPreference = 'Stop'
$python = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
$model = Join-Path $PSScriptRoot 'models\emotion_svc_566.joblib'
if (-not (Test-Path -LiteralPath $python -PathType Leaf)) { throw "Missing project Python at $python" }
if (-not (Test-Path -LiteralPath $model -PathType Leaf)) { throw "Missing trained model at $model" }

if ($args.Count -eq 0) { throw 'Supply one or more WAV files, e.g. .\predict_new.ps1 "my voice.wav"' }
$files = foreach ($path in $args) {
    if (-not (Test-Path -LiteralPath $path -PathType Leaf)) { throw "Audio file not found: $path" }
    (Get-Item -LiteralPath $path).FullName
}
$files = @($files)
& $python -B -u (Join-Path $PSScriptRoot 'predict_566.py') -- @files
exit $LASTEXITCODE
