# SecureCorp one-click setup for Windows 10/11.
# Installs Python + Ollama if missing, creates the Python environment, picks and downloads the Qwen
# models that fit this PC's GPU, creates the demo accounts and loads the sample company documents.
# Internet is needed only while this script runs. Afterwards everything works offline.
param([switch]$NoSampleData, [switch]$SkipGpuSpeech, [string]$ChatModel = "")

$ErrorActionPreference = "Continue"
$ProgressPreference = "SilentlyContinue"
$Root = Split-Path $PSScriptRoot -Parent
Set-Location $Root

function Step($n, $t) { Write-Host ""; Write-Host "[$n/8] $t" -ForegroundColor Cyan }
function Ok($t) { Write-Host "      OK  $t" -ForegroundColor Green }
function Info($t) { Write-Host "      $t" }
function Fail($t) {
    Write-Host ""
    Write-Host "SETUP STOPPED: $t" -ForegroundColor Red
    Write-Host "Fix the problem above, then run SETUP.bat again (it skips steps that are already done)."
    exit 1
}
function Refresh-Path {
    $env:Path = [Environment]::GetEnvironmentVariable("Path", "Machine") + ";" + [Environment]::GetEnvironmentVariable("Path", "User")
}
function Has-Winget { [bool](Get-Command winget -ErrorAction SilentlyContinue) }

function Find-Python {
    if (Get-Command py -ErrorAction SilentlyContinue) {
        foreach ($v in "3.12", "3.11", "3.13", "3.10") {
            $exe = & py "-$v" -c "import sys;print(sys.executable)" 2>$null
            if ($LASTEXITCODE -eq 0 -and $exe) { return ($exe | Select-Object -First 1).Trim() }
        }
    }
    foreach ($p in @("$env:LOCALAPPDATA\Programs\Python\Python312\python.exe",
                     "$env:LOCALAPPDATA\Programs\Python\Python311\python.exe",
                     "$env:LOCALAPPDATA\Programs\Python\Python313\python.exe",
                     "C:\Program Files\Python312\python.exe", "C:\Program Files\Python311\python.exe")) {
        if (Test-Path $p) { return $p }
    }
    $cmd = Get-Command python -ErrorAction SilentlyContinue
    if ($cmd -and $cmd.Source -notlike "*WindowsApps*") {
        $v = & $cmd.Source -c "import sys;print('%d.%d' % sys.version_info[:2])" 2>$null
        if ($v -in @("3.10", "3.11", "3.12", "3.13")) { return $cmd.Source }
    }
    return $null
}

function Find-Ollama {
    $c = Get-Command ollama -ErrorAction SilentlyContinue
    if ($c) { return $c.Source }
    foreach ($p in @("$env:LOCALAPPDATA\Programs\Ollama\ollama.exe", "C:\Program Files\Ollama\ollama.exe")) {
        if (Test-Path $p) { return $p }
    }
    return $null
}

function Ollama-Up {
    try { Invoke-RestMethod "http://127.0.0.1:11434/api/version" -TimeoutSec 3 | Out-Null; return $true } catch { return $false }
}

function Download-File($url, $dest, $label) {
    # BITS survives sleep/network drops and resumes; fall back to Invoke-WebRequest.
    Info "Downloading $label ..."
    try {
        Import-Module BitsTransfer -ErrorAction Stop
        Start-BitsTransfer -Source $url -Destination $dest -DisplayName "SecureCorp: $label" -Priority Foreground -ErrorAction Stop
    } catch {
        Info "BITS unavailable ($($_.Exception.Message)); using a direct download."
        Invoke-WebRequest $url -OutFile $dest -UseBasicParsing
    }
    return (Test-Path $dest)
}

function Install-OllamaDirect {
    $installer = Join-Path $env:TEMP "OllamaSetup.exe"
    if (Download-File "https://ollama.com/download/OllamaSetup.exe" $installer "the Ollama installer (~1.2 GB)") {
        Info "Installing Ollama ..."
        # WaitForExit waits for the installer only; "Start-Process -Wait" would also wait for the Ollama app it launches
        $proc = Start-Process $installer -ArgumentList "/VERYSILENT /SUPPRESSMSGBOXES /NORESTART" -PassThru
        $proc.WaitForExit()
        Refresh-Path
    }
}

Write-Host "=================================================================" -ForegroundColor White
Write-Host " SecureCorp setup - private company AI that runs on this PC's GPU" -ForegroundColor White
Write-Host "=================================================================" -ForegroundColor White
Write-Host " Internet is needed only now (about 4-12 GB of downloads, depending on the GPU)."
Write-Host " Folder: $Root"

# ------------------------------------------------------------------ 1. Python
Step 1 "Python 3.10-3.13"
$py = Find-Python
if (-not $py) {
    Info "Python not found - installing Python 3.12 ..."
    if (Has-Winget) {
        winget install -e --id Python.Python.3.12 --scope user --silent --accept-package-agreements --accept-source-agreements --disable-interactivity | Out-Host
        Refresh-Path
        $py = Find-Python
    }
    if (-not $py) {
        $installer = Join-Path $env:TEMP "python-3.12-amd64.exe"
        Download-File "https://www.python.org/ftp/python/3.12.10/python-3.12.10-amd64.exe" $installer "Python 3.12" | Out-Null
        $proc = Start-Process $installer -ArgumentList "/quiet InstallAllUsers=0 PrependPath=1 Include_launcher=1 Include_test=0" -PassThru
        $proc.WaitForExit()
        Refresh-Path
        $py = Find-Python
    }
    if (-not $py) { Fail "Python could not be installed. Install Python 3.12 from https://www.python.org/downloads/ (tick 'Add python.exe to PATH')." }
}
Ok "Python: $py"

# ------------------------------------------------------------------ 2. Ollama (runs the LLM on the GPU)
Step 2 "Ollama (local GPU model runtime)"
$ollama = Find-Ollama
if (-not $ollama) {
    Info "Ollama not found - installing ..."
    Install-OllamaDirect
    $ollama = Find-Ollama
    if (-not $ollama -and (Has-Winget)) {
        winget install -e --id Ollama.Ollama --silent --accept-package-agreements --accept-source-agreements --disable-interactivity | Out-Host
        Refresh-Path
        $ollama = Find-Ollama
    }
    if (-not $ollama) { Fail "Ollama could not be installed. Download it from https://ollama.com/download and run SETUP.bat again." }
} else {
    $verText = (& $ollama --version 2>&1 | Out-String)
    if ($verText -match "(\d+)\.(\d+)\.(\d+)") {
        $major = [int]$Matches[1]; $minor = [int]$Matches[2]
        Info "Installed Ollama version $($Matches[0])"
        if ($major -eq 0 -and $minor -lt 17) {
            Info "Updating Ollama (Qwen3.5 needs a recent version) ..."
            Install-OllamaDirect
            $ollama = Find-Ollama
        }
    }
}
Ok "Ollama: $ollama"

# Speed + privacy settings for Ollama (user environment, picked up by the Ollama app too)
$ollamaEnv = @{
    "OLLAMA_HOST" = "127.0.0.1:11434";          # listen on this PC only, never on the network
    "OLLAMA_FLASH_ATTENTION" = "1";             # faster attention on the GPU
    "OLLAMA_KV_CACHE_TYPE" = "q8_0";            # half-size context cache -> more fits in VRAM
    "OLLAMA_KEEP_ALIVE" = "60m";                # keep the model loaded between questions
    "OLLAMA_MAX_LOADED_MODELS" = "3";           # chat + vision + embeddings
    "OLLAMA_NO_CLOUD" = "1"                     # never use cloud models
}
foreach ($k in $ollamaEnv.Keys) {
    [Environment]::SetEnvironmentVariable($k, $ollamaEnv[$k], "User")
    Set-Item -Path "Env:$k" -Value $ollamaEnv[$k]
}
Get-Process -Name "ollama app", "ollama" -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue
Start-Sleep -Seconds 2
Start-Process $ollama -ArgumentList "serve" -WindowStyle Hidden
for ($i = 0; $i -lt 40 -and -not (Ollama-Up); $i++) { Start-Sleep -Milliseconds 750 }
if (-not (Ollama-Up)) { Fail "Ollama did not start. Open the Ollama app once from the Start menu, then run SETUP.bat again." }
Ok "Ollama is running on 127.0.0.1:11434 (local only)"

# ------------------------------------------------------------------ 3. Python environment
Step 3 "Python packages"
$vpy = Join-Path $Root ".venv\Scripts\python.exe"
if (-not (Test-Path $vpy)) {
    & $py -m venv (Join-Path $Root ".venv")
    if (-not (Test-Path $vpy)) { Fail "Could not create the Python virtual environment." }
}
& $vpy -m pip install --upgrade pip --quiet --disable-pip-version-check
& $vpy -m pip install -r (Join-Path $Root "requirements.txt") --disable-pip-version-check
if ($LASTEXITCODE -ne 0) { Fail "pip could not install the packages (check the internet connection)." }
Ok "packages installed in .venv"

# ------------------------------------------------------------------ 4. GPU libraries for speech recognition
Step 4 "GPU acceleration for meeting transcription"
$nvsmi = Get-Command nvidia-smi -ErrorAction SilentlyContinue
if (-not $nvsmi -and (Test-Path "C:\Windows\System32\nvidia-smi.exe")) { $nvsmi = "C:\Windows\System32\nvidia-smi.exe" }
if ($nvsmi -and -not $SkipGpuSpeech) {
    & $nvsmi --query-gpu=name,memory.total --format=csv,noheader
    & $vpy -m pip install -r (Join-Path $Root "requirements-gpu.txt") --disable-pip-version-check --quiet
    if ($LASTEXITCODE -eq 0) { Ok "CUDA libraries for Whisper installed" } else { Info "Could not install CUDA libraries; Whisper will use the CPU." }
} else {
    Info "No NVIDIA GPU found (or skipped): Whisper will run on the CPU. The LLM still uses any supported GPU."
}

# ------------------------------------------------------------------ 5. Models
Step 5 "Choosing and downloading the AI models for this PC"
$modelArgs = @()
if ($ChatModel) { $modelArgs += @("--chat", $ChatModel) }
& $vpy (Join-Path $Root "scripts\setup_models.py") @modelArgs
if ($LASTEXITCODE -eq 1) { Fail "Model setup failed (see above)." }

# ------------------------------------------------------------------ 6. Accounts
Step 6 "Accounts and encryption keys"
& $vpy (Join-Path $Root "scripts\create_users.py")
if ($LASTEXITCODE -ne 0) { Fail "Could not create the accounts." }

# ------------------------------------------------------------------ 7. Company documents
Step 7 "Loading the sample company knowledge base (about 480 pages)"
if (-not $NoSampleData) {
    & powershell -NoProfile -ExecutionPolicy Bypass -File (Join-Path $Root "scripts\make_meeting_audio.ps1")
    & $vpy (Join-Path $Root "scripts\load_sample_data.py")
} else { Info "skipped (-NoSampleData)" }

# ------------------------------------------------------------------ 8. Check + shortcut
Step 8 "Final check"
& $vpy (Join-Path $Root "scripts\doctor.py")
try {
    $shell = New-Object -ComObject WScript.Shell
    $lnk = $shell.CreateShortcut((Join-Path ([Environment]::GetFolderPath("Desktop")) "SecureCorp.lnk"))
    $lnk.TargetPath = Join-Path $Root "START.bat"
    $lnk.WorkingDirectory = $Root
    $lnk.Description = "Start SecureCorp private AI"
    $lnk.Save()
    Ok "Desktop shortcut 'SecureCorp' created"
} catch { }

Write-Host ""
Write-Host "Setup complete. Start the app with START.bat (or the SecureCorp desktop shortcut)." -ForegroundColor Green
Write-Host "  admin    / 123456789012   (restricted clearance, can upload documents)"
Write-Host "  employee / 123456789021   (internal clearance)"
Write-Host "You can now disconnect from the internet."
