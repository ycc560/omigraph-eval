param(
    [string]$Model = "qwen3.5:4b"
)

$ErrorActionPreference = "Stop"
$bundledOllama = Join-Path $PSScriptRoot "tools\ollama\ollama.exe"
if (Test-Path $bundledOllama) {
    $ollamaPath = $bundledOllama
}
else {
    $ollamaPath = (Get-Command ollama -ErrorAction Stop).Source
}
$env:OLLAMA_HOST = "127.0.0.1:11435"

try {
    Invoke-RestMethod -Uri "http://$env:OLLAMA_HOST/api/tags" -TimeoutSec 5 | Out-Null
}
catch {
    throw "Cannot reach the dedicated D: Ollama server at http://$env:OLLAMA_HOST. Start it first with .\start_ollama_d_drive.ps1. Details: $($_.Exception.Message)"
}

Write-Host "Pulling $Model through the dedicated D: server."
& $ollamaPath pull $Model
if ($LASTEXITCODE -ne 0) {
    throw "Ollama model download failed with exit code $LASTEXITCODE."
}
