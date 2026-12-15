$ErrorActionPreference = "Stop"

$bundledOllama = Join-Path $PSScriptRoot "tools\ollama\ollama.exe"
if (Test-Path $bundledOllama) {
    $ollamaPath = $bundledOllama
}
else {
    $ollamaPath = (Get-Command ollama -ErrorAction Stop).Source
}
$modelDirectory = Join-Path $PSScriptRoot "models\ollama"
New-Item -ItemType Directory -Path $modelDirectory -Force | Out-Null

$env:OLLAMA_MODELS = $modelDirectory
$env:OLLAMA_HOST = "127.0.0.1:11435"

Write-Host "Ollama executable: $ollamaPath"
Write-Host "Ollama model directory: $modelDirectory"
Write-Host "Ollama server address: http://$env:OLLAMA_HOST"
Write-Host "Keep this window open while downloading or evaluating."

& $ollamaPath serve
if ($LASTEXITCODE -ne 0) {
    throw "Ollama server exited with code $LASTEXITCODE."
}
