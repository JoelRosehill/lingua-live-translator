# Lingua launcher — starts the server if needed and opens the home page.
$ErrorActionPreference = "Stop"

$Root = Split-Path -Parent $PSScriptRoot
$Backend = Join-Path $Root "backend"
$Python = Join-Path $Backend ".venv\Scripts\python.exe"
$LogDir = Join-Path $Root "logs"
$OutLog = Join-Path $LogDir "server.out.log"
$ErrLog = Join-Path $LogDir "server.err.log"
$Url = "http://127.0.0.1:8000/home"

function Show-Error($message) {
    Add-Type -AssemblyName System.Windows.Forms
    [System.Windows.Forms.MessageBox]::Show($message, "Lingua", "OK", "Error") | Out-Null
}

function Test-Lingua {
    try {
        $response = Invoke-WebRequest -UseBasicParsing -Uri "http://127.0.0.1:8000/healthz" -TimeoutSec 2
        return $response.StatusCode -eq 200
    } catch {
        return $false
    }
}

if (-not (Test-Path $Python)) {
    Show-Error "Python environment not found.`n`nExpected: $Python`n`nRun setup first."
    exit 1
}

New-Item -ItemType Directory -Force -Path $LogDir | Out-Null

if (-not (Test-Lingua)) {
    $env:PYTHONUTF8 = "1"
    $env:PYTHONIOENCODING = "utf-8"
    Start-Process -FilePath $Python `
        -ArgumentList "-m", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000" `
        -WorkingDirectory $Backend `
        -WindowStyle Hidden `
        -RedirectStandardOutput $OutLog `
        -RedirectStandardError $ErrLog | Out-Null
}

$ready = $false
for ($i = 0; $i -lt 120; $i++) {
    if (Test-Lingua) {
        $ready = $true
        break
    }
    Start-Sleep -Seconds 2
}

if (-not $ready) {
    Show-Error "The server did not become ready.`n`nCheck:`n$OutLog`n$ErrLog"
    exit 1
}

Start-Process $Url
