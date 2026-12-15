$ErrorActionPreference = "Stop"

$version = "v0.40.22"
$downloadUrl = "https://github.com/ollama/ollama/releases/download/$version/ollama-windows-amd64.zip"
$expectedHash = "8c07d3b7cdc20d8d5a5e129b44f2001e1bd55a06623c448ddcfa91673103f0a8"
$toolsDirectory = Join-Path $PSScriptRoot "tools"
$runtimeDirectory = Join-Path $toolsDirectory "ollama"
$archivePath = Join-Path $toolsDirectory "ollama-windows-amd64.zip"
$ollamaExecutable = Join-Path $runtimeDirectory "ollama.exe"

if (Test-Path $ollamaExecutable) {
    Write-Host "Portable Ollama is already installed at $ollamaExecutable"
    exit 0
}

New-Item -ItemType Directory -Path $toolsDirectory -Force | Out-Null
if (-not (Test-Path $archivePath)) {
    Write-Host "Downloading official Ollama $version archive to D: project storage."
    Invoke-WebRequest -Uri $downloadUrl -OutFile $archivePath -TimeoutSec 1800
}

$actualHash = (Get-FileHash -LiteralPath $archivePath -Algorithm SHA256).Hash.ToLowerInvariant()
if ($actualHash -ne $expectedHash) {
    throw "Ollama archive SHA-256 mismatch. Expected $expectedHash, got $actualHash."
}

Write-Host "Archive checksum verified. Extracting portable runtime."
Expand-Archive -LiteralPath $archivePath -DestinationPath $runtimeDirectory -Force
if (-not (Test-Path $ollamaExecutable)) {
    throw "The verified archive did not contain the expected ollama.exe."
}

Remove-Item -LiteralPath $archivePath
Write-Host "Portable Ollama installed at $ollamaExecutable"
& $ollamaExecutable --version
if ($LASTEXITCODE -ne 0) {
    throw "The portable Ollama executable failed its version check."
}
