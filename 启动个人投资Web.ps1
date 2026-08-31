$ScriptPath = Join-Path (Split-Path -Parent $MyInvocation.MyCommand.Path) "start_web.ps1"
& $ScriptPath
exit $LASTEXITCODE
