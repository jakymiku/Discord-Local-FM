$ErrorActionPreference = "Stop"
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new()
$env:PYTHONUTF8 = "1"
Push-Location -LiteralPath (Split-Path -Parent $PSScriptRoot)
try {
    & ".\.venv\Scripts\dlfm.exe" --launcher
    exit $LASTEXITCODE
} finally {
    Pop-Location
}
