# Unattended first part of the study: download -> verify -> build -> validate -> 3 sweeps.
#   01 download AIT-LDS (fetch_ait.ps1)   02 check the archives' digest   03 GPU preflight
#   04 build the 1k/10k/100k rungs        05 validate the test questions
#   06 embedding model sweep at 1k        07 mode R sweep at 1k           08 mode R sweep at 10k/100k
# Runs the code of this checkout. State in <data root>\pipeline\status.txt, narrative in
# pipeline.log, per-step output in logs\. Needs the models from setup_models.ps1.
# -StartAt N skips steps 01..N-1 (their outputs persist); the GPU preflight and step 08 always run.
# -DataRoot: default $env:BAKEOFF_DATA_ROOT, else $HOME\bakeoff-data. -Python: default
# $env:UV_PROJECT_ENVIRONMENT\Scripts\python.exe, else the repo's .venv. -DryRun prints every
# command, runs the bakeoff ones with --help only and writes nothing under the data root.
param([int]$StartAt = 1, [string]$DataRoot, [string]$Python, [switch]$DryRun)
$ErrorActionPreference = 'Stop'
. "$PSScriptRoot\common.ps1"
$Repo  = (Resolve-Path "$PSScriptRoot\..\..").Path
$Data  = Resolve-DataRoot $DataRoot
$Here  = "$Data\pipeline"
$Logs  = "$Here\logs"
$Py    = Resolve-Python $Python $Repo
$Q     = 'ground_truth/ait_lds_queries.jsonl'
$S     = 'ground_truth/ait_lds_split.json'
if ($DryRun) { $Logs = "$env:TEMP\socRetrieval-pipeline-dryrun\logs" }
New-Item -ItemType Directory -Force $Logs | Out-Null

$env:PYTHONPATH = "$Repo\src"
$env:HF_HUB_DISABLE_SYMLINKS_WARNING = '1'
# Every model is in the local cache. Online, each model load made an HTTPS call to the Hub, and on
# 2026-09-24 one of those reads never returned (no timeout) and hung step 08 for good.
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
$env:PYTHONUNBUFFERED = '1'
$env:PYTHONIOENCODING = 'utf-8'
$env:Path = [Environment]::GetEnvironmentVariable('Path','User') + ';' + [Environment]::GetEnvironmentVariable('Path','Machine')
Set-Location $Repo

# Keep Windows from sleeping while this process lives (no power-plan change).
Add-Type -Namespace W -Name P -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint f);'
if (-not $DryRun) { [W.P]::SetThreadExecutionState([uint32]'0x80000001') | Out-Null }

# A reader that holds the file without write sharing (Git Bash `tail -F`) must never kill the run:
# retry, then fall back to a side file. Watch these files with PowerShell `Get-Content`, not tail.
function Write-Shared($path, $text, [switch]$Append) {
    for ($i = 0; $i -lt 40; $i++) {
        try {
            if ($Append) { [IO.File]::AppendAllText($path, "$text`r`n") } else { [IO.File]::WriteAllText($path, "$text`r`n") }
            return
        } catch { Start-Sleep -Milliseconds 500 }
    }
    try { [IO.File]::AppendAllText("$path.unwritten", "$text`r`n") } catch { }
}
function Log($m) {
    $line = "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') $m"
    if ($DryRun) { Write-Output "dry-run: $line"; return }
    Write-Shared "$Here\pipeline.log" $line -Append; Write-Output $line
}
function Status($m) { if (-not $DryRun) { Write-Shared "$Here\status.txt" "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') $m" } }
function Gpu { if ($DryRun) { return 'n/a' }; (& nvidia-smi --query-gpu=utilization.gpu,memory.used,power.draw --format=csv,noheader) -join ' ' }

# The command line, run by the environment's Python on this checkout's code.
$Bakeoff = "`"$Py`" -c `"import sys; from bakeoff.entrypoints.cli import main; sys.exit(main())`""

function Step($name, $cmd, [switch]$Json) {
    Status "RUNNING $name"
    Log "START $name  | gpu $(Gpu)"
    if ($DryRun) {
        Write-Output "dry-run: $name -> $cmd"
        if (-not $cmd.StartsWith($Bakeoff)) { return }   # only the command line has a --help
        $cmd = "$cmd --help"
    }
    $out = "$Logs\$name.log"
    $t = Get-Date
    if ($Json) { cmd /c "$cmd > `"$Logs\$name.json`" 2> `"$out`"" }
    else       { cmd /c "$cmd > `"$out`" 2>&1" }
    $code = $LASTEXITCODE
    $mins = [math]::Round(((Get-Date) - $t).TotalMinutes, 1)
    if ($code -ne 0) { Log "FAIL  $name exit $code after $mins min (see logs\$name.log)"; Status "FAILED $name exit $code"; throw "step $name failed" }
    Log "DONE  $name in $mins min | gpu $(Gpu)"
}

$floors = '--minimum-cases-per-class PRECEDENT=96 --minimum-cases-per-class CHAIN=8 ' +
          '--minimum-null-cases-per-class PRECEDENT=8 --minimum-null-cases-per-class CHAIN=0 ' +
          '--minimum-answerable-malicious-cases-per-class PRECEDENT=96 ' +
          '--minimum-answerable-malicious-cases-per-class CHAIN=8 ' +
          '--null-case-share-target PRECEDENT=0.07 --null-case-share-target CHAIN=0'
$common = "--corpus ait_lds --data-root `"$Data`" --queries $Q"

$gpuLog = $null
if (-not $DryRun) {
    $gpuLog = Start-Process nvidia-smi -ArgumentList '--query-gpu=timestamp,utilization.gpu,memory.used,power.draw', '--format=csv', '-l', '15', '-f', "`"$Here\gpu.csv`"" -WindowStyle Hidden -PassThru
}
try {
    Log "=== pipeline start (pid $PID, from step $StartAt) ==="
    $missing = Test-ModelsCached $Py $Repo
    if ($missing) {
        if ($DryRun) { Write-Output "dry-run: note: $missing" }
        else { Status 'FAILED models not cached'; throw $missing }
    }
    # Steps before -StartAt are skipped, not rerun: their outputs (archives, store, split) persist on disk.
    if ($StartAt -le 1) {
        Status 'RUNNING download'
        if ($DryRun) { Write-Output "dry-run: 01_download -> $PSScriptRoot\fetch_ait.ps1 -DataRoot `"$Data`"" }
        else { & "$PSScriptRoot\fetch_ait.ps1" -DataRoot $Data *>> "$Logs\01_download.log" }
        Log "DONE  download (8 archives, MD5 verified)"
    }
    if ($StartAt -le 2) {
        Step '02_corpus_fetch' "$Bakeoff corpus fetch --corpus ait_lds --data-root `"$Data`""
        if (-not $DryRun -and -not (Select-String "$Logs\02_corpus_fetch.log" -Pattern 'match the pinned digest' -Quiet)) { Status 'FAILED digest'; throw 'archive digest not eee85816' }
    }

    # GPU guard: never let the dense and rerank arms fall back to the CPU. Always runs.
    Step '03_gpu_preflight' "`"$Py`" `"$PSScriptRoot\gpu_preflight.py`""

    if ($StartAt -le 4) { Step '04_corpus_build'   "$Bakeoff corpus build $common" }
    if ($StartAt -le 5) {
        Step '05_gold_validate'  "$Bakeoff gold validate $common --split $S $floors"
        if (-not $DryRun -and -not (Select-String "$Logs\05_gold_validate.log" -Pattern 'validation passed' -Quiet)) { Status 'FAILED validate'; throw 'validation did not pass' }
    }

    $sweep = "$Bakeoff run sweep $common --split $S --report --json --plan"
    if ($StartAt -le 6) {
        Step '06_sweep_embedding_1k' "$sweep config/sweeps/ait_lds_embedding_model_1k.toml" -Json
        if (-not $DryRun) {
            $raw = Get-Content "$Logs\06_sweep_embedding_1k.json" -Raw
            $raw = $raw.Substring($raw.IndexOf('{'))   # the JSON document, past any stray stdout lines
            $chosen = ($raw | ConvertFrom-Json).selected |
                      ForEach-Object { $_.options.embedding_model } | Select-Object -First 1
            Log "embedding model chosen at 1k: $chosen"
            if ($chosen -and $chosen -ne 'Qwen/Qwen3-Embedding-0.6B') {
                foreach ($p in 'config/sweeps/ait_lds_mode_r_1k.toml', 'config/sweeps/ait_lds_mode_r.toml') {
                    (Get-Content $p -Raw) -replace [regex]::Escape('"Qwen/Qwen3-Embedding-0.6B"'), "`"$chosen`"" | Set-Content $p -NoNewline -Encoding utf8
                }
                Log "plans switched to $chosen"
            }
        }
    }
    if ($StartAt -le 7) { Step '07_sweep_mode_r_1k' "$sweep config/sweeps/ait_lds_mode_r_1k.toml" -Json }
    Step '08_sweep_mode_r'    "$sweep config/sweeps/ait_lds_mode_r.toml" -Json
    Log "=== pipeline finished: results under $Data\runs ==="
    Status 'DONE all steps'
} catch {
    Log "ERROR $($_.Exception.Message)"
    if (-not $DryRun -and -not ((Get-Content "$Here\status.txt" -Raw) -match 'FAILED')) { Status "FAILED $($_.Exception.Message)" }
    if ($DryRun) { throw }
} finally {
    if ($gpuLog -and -not $gpuLog.HasExited) { Stop-Process $gpuLog.Id -Force }
}
