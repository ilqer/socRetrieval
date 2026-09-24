# Keeps Windows awake (system, not display) for $Hours so Remote Control stays reachable. No power-plan change;
# the request ends when this process ends. Stop early: Stop-Process -Id (Get-Content $HOME\bakeoff-data\pc\keep_awake.pid)
param([double]$Hours = 16)
Set-Content "$HOME\bakeoff-data\pc\keep_awake.pid" $PID
Add-Type -Namespace W -Name P -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint f);'
[W.P]::SetThreadExecutionState([uint32]'0x80000001') | Out-Null
Start-Sleep -Seconds ([int]($Hours * 3600))
