$ErrorActionPreference = "Stop"
$Repo = $PSScriptRoot
$Models = @("mediapipe-selfie", "pp-humanseg-v2", "sinet", "modnet", "rvm", "deeplabv3-mobilenet")

# The repository was tested with Python 3.10 on Windows 11.
$pyLauncher = Get-Command py -ErrorAction SilentlyContinue
if (-not $pyLauncher) { throw "Python Launcher 'py' not found. Install Python 3.10 and enable the Python Launcher." }
& py -3.10 --version
if ($LASTEXITCODE -ne 0) { throw "Python 3.10 is not available. Install Python 3.10 before continuing." }

foreach ($name in $Models) {
    $dir = Join-Path $Repo $name
    $venvPy = Join-Path $dir ".venv\Scripts\python.exe"
    $requirements = Join-Path $dir "requirements.txt"
    $download = Join-Path $dir "download_model.py"
    if (-not (Test-Path $venvPy)) {
        Write-Host "Creating Python 3.10 environment: $name" -ForegroundColor Cyan
        & py -3.10 -m venv (Join-Path $dir ".venv")
        if ($LASTEXITCODE -ne 0) { throw "Could not create venv for $name" }
    }
    Write-Host "Installing/checking dependencies: $name" -ForegroundColor Cyan
    & $venvPy -m pip install --upgrade pip
    if ($LASTEXITCODE -ne 0) { throw "pip upgrade failed for $name" }
    & $venvPy -m pip install -r $requirements
    if ($LASTEXITCODE -ne 0) { throw "Dependency installation failed for $name" }
    Write-Host "Downloading/checking model weights: $name" -ForegroundColor Cyan
    & $venvPy $download
    if ($LASTEXITCODE -ne 0) { throw "Model download failed for $name" }
}
Write-Host "All six model environments and weights have been prepared." -ForegroundColor Green
