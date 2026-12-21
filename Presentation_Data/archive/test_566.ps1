# Evaluate the saved 566-feature SVM on the fixed test split. Refreshes results\final_566.
$ErrorActionPreference = 'Stop'
$python = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
$model = Join-Path $PSScriptRoot 'models\emotion_svc_566.joblib'
if (-not (Test-Path -LiteralPath $python -PathType Leaf)) { throw "Missing project Python at $python" }
if (-not (Test-Path -LiteralPath $model -PathType Leaf)) { throw "Missing trained model at $model" }

& $python -B -u (Join-Path $PSScriptRoot 'final_model_566.py') --evaluate-only
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

$results = Join-Path $PSScriptRoot 'results\final_566'
$metrics = Get-Content -LiteralPath (Join-Path $results 'metrics.json') -Raw | ConvertFrom-Json
'Accuracy {0:F2}% ({1}/{2} recordings, {3} held-out actors)' -f ($metrics.accuracy * 100), $metrics.correct, $metrics.test_recordings, $metrics.test_actors
"Reports saved in $results"
