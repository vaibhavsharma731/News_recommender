param(
    [string]$AllowedOrigin = "https://news-recommender-0j44.onrender.com"
)

$ErrorActionPreference = "Stop"
$repoRoot = $PSScriptRoot
$python = Join-Path $repoRoot "venv\Scripts\python.exe"

if (-not (Test-Path -LiteralPath $python)) {
    throw "Repository virtual environment not found at $python"
}

$env:ALLOWED_ORIGINS = $AllowedOrigin
$env:NEWSREC_NEURAL = "1"

Write-Host "Starting the full local NewsRec backend on http://localhost:5000"
Write-Host "Allowed frontend: $AllowedOrigin"
& $python (Join-Path $repoRoot "api\server.py")
