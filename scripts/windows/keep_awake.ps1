# Keeps Windows awake (system, not display) for $Hours so a remote session stays reachable. No power-plan change;
# the request ends when this process ends. Writes its process id to -PidFile (default: keep_awake.pid in the
# current folder). Stop early: Stop-Process -Id (Get-Content <that file>)
param([double]$Hours = 16, [string]$PidFile = (Join-Path (Get-Location) 'keep_awake.pid'))
Set-Content $PidFile $PID
Add-Type -Namespace W -Name P -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint f);'
[W.P]::SetThreadExecutionState([uint32]'0x80000001') | Out-Null
Start-Sleep -Seconds ([int]($Hours * 3600))
