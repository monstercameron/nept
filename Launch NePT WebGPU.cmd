@echo off
setlocal
cd /d "%~dp0"
if not exist "node_modules\vite\bin\vite.js" (
  call npm.cmd ci
  if errorlevel 1 goto failed
)
powershell.exe -NoProfile -Command "$ErrorActionPreference='Stop'; $url='http://127.0.0.1:5177/'; function Test-NeptServer { try { $page=Invoke-WebRequest -UseBasicParsing -Uri $url -TimeoutSec 2; return $page.Content.Contains('<title>NePT') } catch {return $false} }; if (-not (Test-NeptServer)) { $server=Start-Process -FilePath node.exe -ArgumentList 'node_modules/vite/bin/vite.js demo --host 127.0.0.1 --port 5177 --strictPort' -WindowStyle Hidden -PassThru -RedirectStandardOutput 'launch.log' -RedirectStandardError 'launch-error.log'; for ($i=0; $i -lt 40; $i++) {Start-Sleep -Milliseconds 250; if ($server.HasExited) {throw 'Server failed. Check launch-error.log.'}; if (Test-NeptServer) {break}} }; if (-not (Test-NeptServer)) {throw 'NePT is unavailable on port 5177'}; if (-not $env:NEPT_CHECK_ONLY) {Start-Process $url}"
if errorlevel 1 goto failed
exit /b 0
:failed
echo Unable to launch NePT. Check Node.js and port 5177.
pause
exit /b 1
