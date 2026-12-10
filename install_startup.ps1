# install_startup.ps1: make Jarvis start, with no window, every time you log in.
#
#   Install:  powershell -ExecutionPolicy Bypass -File install_startup.ps1
#   Remove:   powershell -ExecutionPolicy Bypass -File install_startup.ps1 -Remove
#
# How it works: Windows Task Scheduler runs a "task" when you log in. The
# task starts pythonw.exe (Python without a console window) on main.py.
# Everything Jarvis prints goes to data\jarvis.log instead of a window.
# It runs as YOU (not as an admin or system account), because it needs
# your microphone, your speakers and your desktop.

param([switch]$Remove)

$TaskName = "Jarvis"

if ($Remove) {
    Unregister-ScheduledTask -TaskName $TaskName -Confirm:$false
    Write-Output "Removed the '$TaskName' login task."
    return
}

$Project = $PSScriptRoot
# pythonw.exe sits next to python.exe. Ask the same Python that has
# Jarvis's packages installed, so we don't pick a different install.
$Python = (& python -c "import sys; print(sys.executable)").Trim()
$Pythonw = Join-Path (Split-Path $Python) "pythonw.exe"
if (-not (Test-Path $Pythonw)) { throw "pythonw.exe not found next to $Python" }

$Action = New-ScheduledTaskAction -Execute $Pythonw -Argument "main.py" -WorkingDirectory $Project
# Start 20 s after login, so Wi-Fi, Bluetooth (the Echo) and audio are up.
$Trigger = New-ScheduledTaskTrigger -AtLogOn -User $env:USERNAME
$Trigger.Delay = "PT20S"
$Settings = New-ScheduledTaskSettingsSet `
    -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries `
    -ExecutionTimeLimit ([TimeSpan]::Zero) `
    -RestartCount 3 -RestartInterval (New-TimeSpan -Minutes 1) `
    -MultipleInstances IgnoreNew -Priority 4
# ExecutionTimeLimit 0 = no limit (the default would kill Jarvis after 3 days).
# Priority 4 = Normal, like an app you start yourself. Task Scheduler's
# default is 7 (BelowNormal): whenever the laptop was busy, Windows served
# everything else first and Jarvis waited. Measured 2026-12-10: a startup
# at BelowNormal on a busy CPU did not finish in 10 minutes; at Normal, 19 s.
# It applies to answers too, not only startup.
# Restart: if Jarvis crashes, try again up to 3 times, a minute apart.
# IgnoreNew: never run two copies at once.
$Principal = New-ScheduledTaskPrincipal -UserId $env:USERNAME -LogonType Interactive -RunLevel Limited

Register-ScheduledTask -TaskName $TaskName -Action $Action -Trigger $Trigger `
    -Settings $Settings -Principal $Principal -Force | Out-Null
Write-Output "Installed: Jarvis starts 20 s after you log in ($Pythonw main.py)."
Write-Output "Start it now without logging out:  Start-ScheduledTask -TaskName $TaskName"
