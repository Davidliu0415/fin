param(
    [string]$MysqlUser = "root",
    [string]$MysqlPassword = "123456",
    [string]$MysqlHost = "localhost",
    [int]$MysqlPort = 3306,
    [string[]]$Databases = @("fin_quant", "fin_backtest")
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

function Copy-ProjectFiles {
    param(
        [Parameter(Mandatory = $true)][string]$ProjectRoot,
        [Parameter(Mandatory = $true)][string]$Destination
    )

    $topLevelExcludes = @(".git", ".idea", ".claude", "__pycache__", "transfer")
    New-Item -ItemType Directory -Force -Path $Destination | Out-Null

    Get-ChildItem -LiteralPath $ProjectRoot -Force |
        Where-Object { $topLevelExcludes -notcontains $_.Name } |
        ForEach-Object {
            Copy-Item -LiteralPath $_.FullName -Destination $Destination -Recurse -Force
        }

    Get-ChildItem -LiteralPath $Destination -Recurse -Directory -Force -Filter "__pycache__" |
        Remove-Item -Recurse -Force

    Get-ChildItem -LiteralPath $Destination -Recurse -File -Force |
        Where-Object { $_.Extension -in @(".pyc", ".pyo") } |
        Remove-Item -Force
}

$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$projectRoot = Resolve-Path (Join-Path $scriptDir "..")
$projectRoot = $projectRoot.Path

$timestamp = Get-Date -Format "yyyyMMdd_HHmmss"
$transferRoot = Join-Path $projectRoot "transfer"
$packageDir = Join-Path $transferRoot "fin_transfer_$timestamp"
$appDir = Join-Path $packageDir "app"
$dbDir = Join-Path $packageDir "db"

New-Item -ItemType Directory -Force -Path $dbDir | Out-Null

Write-Host "[1/4] Copy project files..."
Copy-ProjectFiles -ProjectRoot $projectRoot -Destination $appDir

Write-Host "[2/4] Export MySQL databases..."
$mysqldump = Resolve-ToolPath "mysqldump.exe"
foreach ($db in $Databases) {
    $dumpPath = Join-Path $dbDir "$db.sql"
    Write-Host "      Dumping $db -> $dumpPath"
    $dumpArgs = @(
        "--host=$MysqlHost",
        "--port=$MysqlPort",
        "--user=$MysqlUser",
        "--password=$MysqlPassword",
        "--default-character-set=utf8mb4",
        "--single-transaction",
        "--routines",
        "--triggers",
        "--column-statistics=0",
        "--set-gtid-purged=OFF",
        "--databases",
        $db,
        "--result-file=$dumpPath"
    )
    & $mysqldump @dumpArgs
    if ($LASTEXITCODE -ne 0) {
        throw "mysqldump failed for database $db."
    }
}

Write-Host "[3/4] Add restore helper..."
$restoreScript = Join-Path $scriptDir "RESTORE_ON_NEW_PC.ps1"
if (-not (Test-Path -LiteralPath $restoreScript)) {
    throw "Missing restore helper: $restoreScript"
}
Copy-Item -LiteralPath $restoreScript -Destination (Join-Path $packageDir "RESTORE_ON_NEW_PC.ps1") -Force

$readme = Join-Path $projectRoot "迁移说明.md"
if (Test-Path -LiteralPath $readme) {
    Copy-Item -LiteralPath $readme -Destination (Join-Path $packageDir "迁移说明.md") -Force
}

Write-Host "[4/4] Create zip..."
$zipPath = "$packageDir.zip"
if (Test-Path -LiteralPath $zipPath) {
    Remove-Item -LiteralPath $zipPath -Force
}
Compress-Archive -Path (Join-Path $packageDir "*") -DestinationPath $zipPath -Force

Write-Host ""
Write-Host "Done."
Write-Host "Package: $zipPath"
Write-Host "Copy this zip to the new computer, unzip it, then run RESTORE_ON_NEW_PC.ps1."
