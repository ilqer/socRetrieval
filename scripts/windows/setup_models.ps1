# Puts every model the study uses in place, once, before the run scripts (which work offline).
#   1. The Hugging Face models: scripts\download_models.py fetches each into the local cache.
#   2. The Ollama models: for each config\ollama\<name>-<n>k.Modelfile, pull its FROM model, create
#      <name> from the Modelfile, then check that <name> serves the Modelfile's num_ctx. Without the
#      Modelfile Ollama serves a 4,096-token context and cuts long prompts without a word.
# Needs a network connection and a running Ollama. Safe to run again: cached files are not fetched twice.
# -Python: default $env:UV_PROJECT_ENVIRONMENT\Scripts\python.exe, else the repo's .venv.
# Native commands go through cmd: PowerShell 5.1 turns redirected native stderr into a terminating
# error under ErrorActionPreference Stop.
param([string]$Python)
$ErrorActionPreference = 'Stop'
. "$PSScriptRoot\common.ps1"
$Repo   = (Resolve-Path "$PSScriptRoot\..\..").Path
$Py     = Resolve-Python $Python $Repo
$Ollama = Resolve-Ollama
Remove-Item Env:\HF_HUB_OFFLINE, Env:\TRANSFORMERS_OFFLINE -ErrorAction SilentlyContinue
$env:HF_HUB_DISABLE_SYMLINKS_WARNING = '1'; $env:PYTHONUNBUFFERED = '1'; $env:PYTHONIOENCODING = 'utf-8'

Write-Output '== Hugging Face models'
cmd /c "`"$Py`" `"$Repo\scripts\download_models.py`" 2>&1"
if ($LASTEXITCODE -ne 0) { throw "download_models.py exit $LASTEXITCODE" }

Write-Output '== Ollama models'
foreach ($file in Get-ChildItem "$Repo\config\ollama\*.Modelfile" | Sort-Object Name) {
    $name = $file.BaseName -replace '-\d+k$', ''
    $text = Get-Content $file.FullName -Raw
    $base = ([regex]::Match($text, '(?m)^FROM\s+(\S+)')).Groups[1].Value
    $context = ([regex]::Match($text, '(?m)^PARAMETER\s+num_ctx\s+(\d+)')).Groups[1].Value
    if (-not $base -or -not $context) { throw "$($file.Name) needs a FROM line and a num_ctx parameter" }

    Write-Output "pull $base"
    cmd /c "`"$Ollama`" pull $base 2>&1"
    if ($LASTEXITCODE -ne 0) { throw "ollama pull $base exit $LASTEXITCODE (is Ollama running?)" }
    Write-Output "create $name from $($file.Name)"
    cmd /c "`"$Ollama`" create $name -f `"$($file.FullName)`" 2>&1"
    if ($LASTEXITCODE -ne 0) { throw "ollama create $name exit $LASTEXITCODE" }

    $served = (cmd /c "`"$Ollama`" show $name --parameters 2>&1" | Select-String 'num_ctx\s+(\d+)').Matches.Groups[1].Value
    if ($served -ne $context) { throw "$name serves a $served-token context, not $context" }
    Write-Output "ok $name (num_ctx $served)"
}
Write-Output 'All models are in place.'
