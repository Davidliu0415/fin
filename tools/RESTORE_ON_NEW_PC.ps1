param(
    [string]$MysqlUser = "root",
    [string]$MysqlPassword = "123456",
    [string]$MysqlHost = "localhost",
    [int]$MysqlPort = 3306,
    [string]$PythonExe = "",
    [switch]$SkipPipInstall
)

$ErrorActionPreference = "Stop"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8

function Resolve-ToolPath {
    param([Parameter(Mandatory = $true)][string]$ToolName)

    $cmd = Get-Command $ToolName -ErrorAction SilentlyContinue
    if ($cmd -and $cmd.Source) {
        return $cmd.Source
    }

    $patterns = @(
        "C:\Program Files\MySQL\MySQL Server *\bin\$ToolName",
        "C:\Program Files (x86)\MySQL\MySQL Server *\bin\$ToolName"
    )

    foreach ($pattern in $patterns) {
        $match = Get-ChildItem -Path $pattern -ErrorAction SilentlyContinue |
            Sort-Object FullName -Descending |
            Select-Object -First 1
        if ($match) {
            return $match.FullName
        }
    }

    throw "Cannot find $ToolName. Install MySQL Server or add MySQL bin directory to PATH."
}

function Test-PythonExe {
    param([Parameter(Mandatory = $true)][string]$Candidate)

    try {
        & $Candidate -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)" *> $null
        return ($LASTEXITCODE -eq 0)
    }
    catch {
        return $false
    }
}

function Resolve-PythonExe {
    param([string]$Requested)

    if ($Requested -and (Test-PythonExe $Requested)) {
        return $Requested
    }

    $commands = @("python", "python3", "py")
    foreach ($command in $commands) {
        if (Test-PythonExe $command) {
            return $command
        }
    }

    $commonPaths = @(
        "D:\Anaconda\python.exe",
        "C:\ProgramData\anaconda3\python.exe",
        "$env:USERPROFILE\anaconda3\python.exe",
        "$env:USERPROFILE\miniconda3\python.exe",
        "C:\Program Files\Python312\python.exe",
        "C:\Program Files\Python311\python.exe"
    )
    foreach ($path in $commonPaths) {
        if ((Test-Path -LiteralPath $path) -and (Test-PythonExe $path)) {
            return $path
        }
    }

    throw "Cannot find Python 3.10+. Install Python 3.12 or pass -PythonExe 'C:\path\to\python.exe'."
}

function Invoke-MysqlFile {
    param(
        [Parameter(Mandatory = $true)][string]$MysqlExe,
        [Parameter(Mandatory = $true)][string]$SqlFile
    )

    Write-Host "      Importing $SqlFile"
    Get-Content -LiteralPath $SqlFile -Raw -Encoding UTF8 |
        & $MysqlExe `
            "--host=$MysqlHost" `
            "--port=$MysqlPort" `
            "--user=$MysqlUser" `
            "--password=$MysqlPassword" `
            "--default-character-set=utf8mb4" `
            "--binary-mode=1"

    if ($LASTEXITCODE -ne 0) {
        throw "mysql import failed for $SqlFile."
    }
}

$packageRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$appDir = Join-Path $packageRoot "app"
$dbDir = Join-Path $packageRoot "db"

if (-not (Test-Path -LiteralPath $appDir)) {
    throw "Cannot find app directory. Run this script from the extracted package root."
}
if (-not (Test-Path -LiteralPath $dbDir)) {
    throw "Cannot find db directory. Run this script from the extracted package root."
}

Write-Host "[1/4] Prepare Python environment..."
$python = Resolve-PythonExe $PythonExe
$venvDir = Join-Path $appDir ".venv"
$venvPython = Join-Path $venvDir "Scripts\python.exe"
if (-not (Test-Path -LiteralPath $venvPython)) {
    & $python -m venv $venvDir
    if ($LASTEXITCODE -ne 0) {
        throw "Failed to create virtual environment."
    }
}

if (-not $SkipPipInstall) {
    $requirements = Join-Path $appDir "requirements.txt"
    if (Test-Path -LiteralPath $requirements) {
        & $venvPython -m pip install --upgrade pip
        & $venvPython -m pip install -r $requirements
        if ($LASTEXITCODE -ne 0) {
            throw "pip install failed."
        }
    }
}

Write-Host "[2/4] Restore MySQL databases..."
$mysql = Resolve-ToolPath "mysql.exe"
Get-ChildItem -LiteralPath $dbDir -Filter "*.sql" |
    Sort-Object Name |
    ForEach-Object {
        Invoke-MysqlFile -MysqlExe $mysql -SqlFile $_.FullName
    }

Write-Host "[3/4] Show restored table counts..."
$countSql = @"
SELECT table_schema, table_name, table_rows
FROM information_schema.tables
WHERE table_schema IN ('fin_quant', 'fin_backtest')
ORDER BY table_schema, table_name;
"@
$countSql |
    & $mysql `
        "--host=$MysqlHost" `
        "--port=$MysqlPort" `
        "--user=$MysqlUser" `
        "--password=$MysqlPassword" `
        "--batch" `
        "--default-character-set=utf8mb4"

Write-Host "[4/4] Ready."
Write-Host ""
Write-Host "Main command:"
Write-Host "  cd `"$appDir`""
Write-Host "  .\.venv\Scripts\python.exe main.py"
Write-Host ""
Write-Host "Backtest command:"
Write-Host "  cd `"$appDir`""
Write-Host "  .\.venv\Scripts\python.exe -m backtest.run_backtest"
