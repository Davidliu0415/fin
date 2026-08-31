$ErrorActionPreference = "Stop"

$ProjectDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$PythonExe = if ($env:FIN_PYTHON) { $env:FIN_PYTHON } else { "D:\ANACONDA\python.exe" }
$Port = if ($env:WEB_PORT) { [int]$env:WEB_PORT } else { 5000 }
$Url = "http://127.0.0.1:$($Port)"
$NoOpen = $env:FIN_STARTUP_NO_OPEN -eq "1"
$NoPause = $env:FIN_STARTUP_NO_PAUSE -eq "1"

function Exit-WithPause {
    param([int]$Code)
    if (-not $NoPause) {
        Read-Host "Press Enter to exit" | Out-Null
    }
    exit $Code
}

function Open-Dashboard {
    if (-not $NoOpen) {
        Start-Process $Url
    }
}

[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new()
$env:PYTHONIOENCODING = "utf-8"
$env:WEB_PORT = [string]$Port

Write-Host ""
Write-Host "========================================"
Write-Host "  Fin Quant Personal Web Launcher"
Write-Host "========================================"
Write-Host "Project: $ProjectDir"
Write-Host "Python:  $PythonExe"
Write-Host "URL:     $Url"
Write-Host ""

if (-not (Test-Path -LiteralPath $PythonExe)) {
    Write-Host "[ERROR] Python not found: $PythonExe" -ForegroundColor Red
    Exit-WithPause 1
}

if (-not (Test-Path -LiteralPath $ProjectDir)) {
    Write-Host "[ERROR] Project directory not found: $ProjectDir" -ForegroundColor Red
    Exit-WithPause 1
}

Set-Location -LiteralPath $ProjectDir

if (-not (Test-Path -LiteralPath ".env")) {
    Write-Host "[WARN] .env not found. Copy .env.example and configure DB, Tushare, and DeepSeek first." -ForegroundColor Yellow
}

Write-Host "[1/3] Checking dependencies..."
& $PythonExe -c "import flask, flask_cors, langchain_deepseek, feedparser, vaderSentiment, tushare, mysql.connector" 2>$null
if ($LASTEXITCODE -ne 0) {
    Write-Host "Dependencies are missing. Installing requirements.txt..."
    & $PythonExe -m pip install -r requirements.txt
    if ($LASTEXITCODE -ne 0) {
        Write-Host "[ERROR] Dependency installation failed." -ForegroundColor Red
        Exit-WithPause 1
    }
}

Write-Host "[2/3] Checking port $Port..."
try {
    $Existing = Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue
} catch {
    $Existing = $null
}

if ($Existing) {
    if ($NoOpen) {
        Write-Host "[OK] Port $Port is already listening. Dashboard URL: $Url" -ForegroundColor Yellow
    } else {
        Write-Host "[OK] Port $Port is already listening. Opening dashboard: $Url" -ForegroundColor Yellow
    }
    Open-Dashboard
    Exit-WithPause 0
}

Write-Host "[3/3] Starting Web server..."
if (-not $NoOpen) {
    Start-Job -ScriptBlock {
        param($TargetUrl)
        Start-Sleep -Seconds 2
        Start-Process $TargetUrl
    } -ArgumentList $Url | Out-Null
}

& $PythonExe -u web_app.py

Write-Host ""
Write-Host "Web server exited."
Exit-WithPause $LASTEXITCODE
