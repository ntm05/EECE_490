# Start SecureCorp: makes sure Ollama is running (GPU), then starts the web app and opens the browser.
#   START.bat          this PC only (http://127.0.0.1:8000)
#   START_LAN.bat      also lets other computers on the office network use this PC's GPU
param([switch]$Lan, [int]$Port = 8000)

$ErrorActionPreference = "Continue"
$Root = Split-Path $PSScriptRoot -Parent
Set-Location $Root
$vpy = Join-Path $Root ".venv\Scripts\python.exe"
if (-not (Test-Path $vpy)) {
    Write-Host "SecureCorp is not installed on this PC yet. Run SETUP.bat first." -ForegroundColor Red
    exit 1
}

function Ollama-Up {
    try { Invoke-RestMethod "http://127.0.0.1:11434/api/version" -TimeoutSec 2 | Out-Null; return $true } catch { return $false }
}
function Find-Ollama {
    $c = Get-Command ollama -ErrorAction SilentlyContinue
    if ($c) { return $c.Source }
    foreach ($p in @("$env:LOCALAPPDATA\Programs\Ollama\ollama.exe", "C:\Program Files\Ollama\ollama.exe")) {
        if (Test-Path $p) { return $p }
    }
    return $null
}

$env:OLLAMA_HOST = "127.0.0.1:11434"
$env:OLLAMA_FLASH_ATTENTION = "1"
$env:OLLAMA_KV_CACHE_TYPE = "q8_0"
$env:OLLAMA_KEEP_ALIVE = "60m"
$env:OLLAMA_MAX_LOADED_MODELS = "3"
$env:OLLAMA_NO_CLOUD = "1"

if (-not (Ollama-Up)) {
    $ollama = Find-Ollama
    if (-not $ollama) { Write-Host "Ollama is not installed. Run SETUP.bat." -ForegroundColor Red; exit 1 }
    Write-Host "Starting Ollama (GPU model server) ..."
    Start-Process $ollama -ArgumentList "serve" -WindowStyle Hidden
    for ($i = 0; $i -lt 40 -and -not (Ollama-Up); $i++) { Start-Sleep -Milliseconds 750 }
}
if (-not (Ollama-Up)) { Write-Host "Ollama did not start. Run DOCTOR.bat." -ForegroundColor Red; exit 1 }

$env:HOST = if ($Lan) { "0.0.0.0" } else { "127.0.0.1" }
$env:PORT = "$Port"
$env:OPEN_BROWSER = "1"
$env:PYTHONUTF8 = "1"

Write-Host ""
Write-Host "SecureCorp is starting - keep this window open. Close it to stop the app." -ForegroundColor Green
Write-Host "  On this PC:  http://127.0.0.1:$Port"
if ($Lan) {
    Get-NetIPAddress -AddressFamily IPv4 -ErrorAction SilentlyContinue |
        Where-Object { $_.IPAddress -notlike "127.*" -and $_.IPAddress -notlike "169.254.*" } |
        ForEach-Object { Write-Host "  Office network:  http://$($_.IPAddress):$Port" }
    Write-Host "  (Allow Python through Windows Firewall when asked - Private networks only.)"
    Write-Host "  Note: microphone recording needs http://127.0.0.1 or HTTPS; other PCs can still upload audio files."
}
& $vpy (Join-Path $Root "app\server.py")
