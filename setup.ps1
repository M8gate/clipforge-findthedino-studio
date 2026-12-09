# ClipForge Studio setup: a private Python environment, the packages, ffmpeg and Deno.
# Run it again any time to repair or update.
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

function Find-Python {
    foreach ($v in "3.11", "3.12", "3.10") {
        try {
            $p = (& py "-$v" -c "import sys; print(sys.executable)" 2>$null)
            if ($LASTEXITCODE -eq 0 -and $p) { return $p.Trim() }
        } catch {}
    }
    return $null
}

$python = Find-Python
if (-not $python) {
    Write-Host "Python 3.11 wasn't found. Installing it with winget..."
    winget install --id Python.Python.3.11 -e --accept-source-agreements --accept-package-agreements
    $python = Find-Python
}
if (-not $python) { throw "Python 3.10-3.12 is needed. Install Python 3.11 from python.org, then run setup again." }
Write-Host "Using $python"

if (-not (Test-Path ".venv\Scripts\python.exe")) { & $python -m venv .venv }
& ".venv\Scripts\python.exe" -m pip install --upgrade pip --quiet
Write-Host "Installing packages (the first time this downloads about 2 GB)..."
& ".venv\Scripts\python.exe" -m pip install -r requirements.txt
if ($LASTEXITCODE -ne 0) { throw "Package install failed. Check your connection and run setup again." }

if (-not (Get-Command ffmpeg -ErrorAction SilentlyContinue)) {
    Write-Host "Installing ffmpeg (video processing)..."
    winget install --id Gyan.FFmpeg -e --accept-source-agreements --accept-package-agreements
}
if (-not (Get-Command deno -ErrorAction SilentlyContinue)) {
    Write-Host "Installing Deno (the YouTube downloader needs it)..."
    winget install --id DenoLand.Deno -e --accept-source-agreements --accept-package-agreements
}
Write-Host ""
Write-Host "Done. Double-click 'Start ClipForge Studio.bat' to open the app."
