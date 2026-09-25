# Unattended mode-E run after run_pipeline.ps1, from a code snapshot so edits in the checkout cannot
# reach a running step.
#   15 GPU preflight and qwen3-8b's context  16 pinned mode-R selection at 1k
#   17 mode E, mode-R arms, 1k               18 mode E, A0/A5/A6, 1k
#   19 pinned mode-R selection 10k/100k      20 mode E, mode-R arms, 10k/100k 21 mode E, A5/A6, 10k/100k
#   22 mode E, A0/A5/A6, 1k again            23 pinned oracle (C0) selection at 10k
#   24-32 verdicts on C0's evidence at 10k: Qwen3-8B with prompts v2/v3/v4 and two stages, then
#         Qwen3.5-9B and Qwen3-14B, then all three with thinking on
#   33 embedding model sweep at 10k          34 extended mode-R sweep (rerankers, template rungs)
# Selection steps run with Ollama unloaded and the default embedding budget. Mode-E steps lower the
# embedding budget to 8,192 padded tokens, because Ollama holds 10 GB of the card at a 32k context.
# A failed mode-E step is resumed once from its generation trail. Restart from a step: -StartAt 19.
# -Snapshot: the commit to run, default the checkout's HEAD, exported with git archive into
# <data root>\pipeline\code\<commit>. Status in <data root>\pipeline\mode_e_status.txt, ending with
# DONE mode_e. Needs the models from setup_models.ps1.
# -DataRoot: default $env:BAKEOFF_DATA_ROOT, else $HOME\bakeoff-data. -Python: default
# $env:UV_PROJECT_ENVIRONMENT\Scripts\python.exe, else the repo's .venv. -DryRun prints every
# command, runs the bakeoff ones with --help only and writes nothing under the data root.
# Native commands go through cmd: PowerShell 5.1 turns redirected native stderr into a terminating
# error under ErrorActionPreference Stop.
param([int]$StartAt = 15, [int]$CasesPerCell = 40, [string]$Snapshot, [string]$DataRoot,
    [string]$Python, [switch]$DryRun)
$ErrorActionPreference = 'Stop'
. "$PSScriptRoot\common.ps1"
$Repo = (Resolve-Path "$PSScriptRoot\..\..").Path
$Data = Resolve-DataRoot $DataRoot
$Here = "$Data\pipeline"
$Logs = "$Here\logs"
$Py   = Resolve-Python $Python $Repo
$Ollama = Resolve-Ollama
$Server = 'http://127.0.0.1:11434'
if (-not $Snapshot) {
    $Snapshot = cmd /c "git -C `"$Repo`" rev-parse --short=7 HEAD 2>&1"
    if ($LASTEXITCODE -ne 0) { throw "git rev-parse HEAD failed: $Snapshot" }
}
$Code = "$Here\code\$Snapshot"
$StepLogs = $Logs   # where each step writes its output; the selections it reads stay in $Logs
if ($DryRun) {
    # Argument building only: every command runs with --help, nothing reaches the GPU or the runs.
    $Code = "$env:TEMP\socRetrieval-mode-e-dryrun\$Snapshot"
    $StepLogs = "$env:TEMP\socRetrieval-mode-e-dryrun\logs"
}
New-Item -ItemType Directory -Force $StepLogs | Out-Null

function Log($m) {
    $line = "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') $m"
    if ($DryRun) { Write-Output "dry-run: $line" } else { Add-Content "$Here\pipeline.log" $line }
}
function Status($m) {
    if ($DryRun) { return }
    Set-Content "$Here\mode_e_status.txt" "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') $m"
}
function Fail($m) { Status "FAILED $m"; Log "FAILED $m"; throw $m }

# The code snapshot: the given commit, exported as committed (LF, as the pins expect).
if (-not (Test-Path "$Code\src")) {
    New-Item -ItemType Directory -Force $Code | Out-Null
    $tar = "$Code.tar"
    cmd /c "git -C `"$Repo`" -c core.autocrlf=false archive --format=tar -o `"$tar`" $Snapshot config ground_truth src pyproject.toml uv.lock 2>&1"
    if ($LASTEXITCODE -ne 0) { Fail "git archive $Snapshot exit $LASTEXITCODE" }
    cmd /c "`"$env:SystemRoot\System32\tar.exe`" -xf `"$tar`" -C `"$Code`" 2>&1"
    if ($LASTEXITCODE -ne 0) { Fail "tar exit $LASTEXITCODE" }
    Remove-Item $tar
    Set-Content "$Code\SNAPSHOT_COMMIT.txt" "$Snapshot, exported by mode_e.ps1 on $(Get-Date -Format 'yyyy-MM-dd HH:mm')"
}

$env:PYTHONPATH = "$Code\src"
$env:BAKEOFF_LOCAL_SERVER_URL = $Server  # A5/A6's agent model reads the server from here, not --server-url
$env:HF_HUB_OFFLINE = '1'; $env:TRANSFORMERS_OFFLINE = '1'
$env:HF_HUB_DISABLE_SYMLINKS_WARNING = '1'; $env:PYTHONUNBUFFERED = '1'; $env:PYTHONIOENCODING = 'utf-8'
Set-Location $Code

# Every model must be in place before the first step: the Hugging Face ones in the cache, and the
# three Ollama models for the verdict steps (up to 32).
$missing = @(Test-ModelsCached $Py $Repo)
if ($StartAt -le 32) { $missing += Test-OllamaModels $Ollama @('qwen3-8b', 'qwen3.5-9b', 'qwen3-14b') }
$missing = $missing | Where-Object { $_ }
if ($missing) {
    if ($DryRun) { $missing | ForEach-Object { Write-Output "dry-run: note: $_" } }
    else { Fail ($missing -join "`n") }
}

function Unload-Generator {
    if ($DryRun) { return }
    try {
        Invoke-RestMethod -Method Post -Uri "$Server/api/generate" -ContentType 'application/json' `
            -Body '{"model":"qwen3-8b","keep_alive":0}' | Out-Null
    } catch { Log "note: could not unload qwen3-8b ($($_.Exception.Message))" }
}

$Cli = "`"$Py`" -c `"import sys; from bakeoff.entrypoints.cli import main; sys.exit(main())`""
$Inputs = "--corpus ait_lds --data-root `"$Data`" --queries ground_truth/ait_lds_queries.jsonl --split ground_truth/ait_lds_split.json"
$Verdicts = "run verdicts $Inputs --generator local-server --generator-model qwen3-8b --tokenizer-model Qwen/Qwen3-8B --server-url $Server --reasoning-effort none --cases-per-cell $CasesPerCell"

function Run($name, $arguments, [switch]$Json) {
    $out = if ($Json) { "$StepLogs\$name.json" } else { "$StepLogs\$name.out" }
    # Write-Host, not Write-Output: the caller reads this function's output as the exit code.
    if ($DryRun) { Write-Host "dry-run: $name -> $Cli $arguments"; $arguments = "$arguments --help" }
    cmd /c "$Cli $arguments > `"$out`" 2> `"$StepLogs\$name.log`""
    return $LASTEXITCODE
}

function Select-Step($name, $plan) {
    if ($StartAt -gt [int]$name.Substring(0, 2)) { return }
    Status "RUNNING $name"; $t = Get-Date
    Unload-Generator
    Remove-Item Env:\BAKEOFF_ENCODE_BATCH_PADDED_TOKENS -ErrorAction SilentlyContinue
    $code = Run $name "run sweep $Inputs --plan $plan --report --json" -Json
    if ($code -ne 0) { Fail "$name exit $code" }
    Log "DONE  $name in $([math]::Round(((Get-Date)-$t).TotalMinutes,1)) min"
}

function Verdict-Step($name, $arguments) {
    if ($StartAt -gt [int]$name.Substring(0, 2)) { return }
    Status "RUNNING $name"; $t = Get-Date
    $env:BAKEOFF_ENCODE_BATCH_PADDED_TOKENS = '8192'
    $code = Run $name "$Verdicts $arguments"
    if ($code -ne 0) {
        $trail = Select-String -Path "$StepLogs\$name.log" -Pattern 'generation trail: (.+)$' |
            Select-Object -First 1 | ForEach-Object { $_.Matches[0].Groups[1].Value.Trim() }
        if (-not $trail) { Fail "$name exit $code, no generation trail to resume from" }
        Log "RETRY $name exit $code, resuming from $trail"
        Copy-Item "$StepLogs\$name.log" "$StepLogs\$name.attempt1.log" -Force
        $code = Run $name "$Verdicts $arguments --resume-from `"$trail`""
        if ($code -ne 0) { Fail "$name exit $code after one resume" }
    }
    Log "DONE  $name in $([math]::Round(((Get-Date)-$t).TotalMinutes,1)) min"
}

if (-not $DryRun) {
    Start-Process powershell -WindowStyle Hidden -WorkingDirectory $Here -ArgumentList '-NoProfile', '-File',
        "`"$PSScriptRoot\keep_awake.ps1`"", '-Hours', '24', '-PidFile', "`"$Here\keep_awake.pid`""
}
Log "START mode_e.ps1 snapshot $Snapshot from step $StartAt, $CasesPerCell cases per cell"

if ($StartAt -le 15) {
    Status 'RUNNING 15_gpu_preflight'
    if ($DryRun) {
        Write-Output "dry-run: 15_gpu_preflight -> `"$Py`" `"$PSScriptRoot\gpu_preflight.py`""
        Write-Output "dry-run: 15_gpu_preflight -> `"$Ollama`" show qwen3-8b --parameters (num_ctx must be 32768)"
    } else {
        cmd /c "`"$Py`" `"$PSScriptRoot\gpu_preflight.py`" > `"$StepLogs\15_gpu_preflight.log`" 2>&1"
        if ($LASTEXITCODE -ne 0) { Fail "15_gpu_preflight exit $LASTEXITCODE" }
        $context = (& $Ollama show qwen3-8b --parameters | Select-String 'num_ctx\s+(\d+)').Matches.Groups[1].Value
        if ($context -ne '32768') { Fail "15_gpu_preflight: qwen3-8b serves a $context-token context, not 32768" }
        Log "DONE  15_gpu_preflight (qwen3-8b num_ctx $context)"
    }
}

Select-Step  '16_select_mode_r_1k' 'config/sweeps/ait_lds_mode_r_1k.toml'
Verdict-Step '17_verdicts_mode_r_1k' "--plan config/sweeps/ait_lds_mode_r_1k.toml --selection `"$Logs\16_select_mode_r_1k.json`" --query-classes POINT_LOOKUP"
Verdict-Step '18_verdicts_mode_e_1k' '--plan config/sweeps/ait_lds_mode_e_1k.toml'
Select-Step  '19_select_mode_r' 'config/sweeps/ait_lds_mode_r.toml'
Verdict-Step '20_verdicts_mode_r' "--plan config/sweeps/ait_lds_mode_r.toml --selection `"$Logs\19_select_mode_r.json`" --query-classes POINT_LOOKUP,PRECEDENT"
Verdict-Step '21_verdicts_mode_e' '--plan config/sweeps/ait_lds_mode_e.toml'

Verdict-Step '22_verdicts_mode_e_1k_fixed' '--plan config/sweeps/ait_lds_mode_e_1k.toml'

# --- Follow-up, added 2026-09-24: the verdict step on the oracle's evidence (C0) at 10k, where the
# 1k runs showed Qwen3-8B calling 8 of 10 attacks benign on the gold events. Thinking off: the whole
# reporting split (127 POINT_LOOKUP, 73 PRECEDENT). Thinking on: 40 cases a cell, about 50 s a case.
function Unload-Model($model) {
    if ($DryRun) { return }
    try {
        Invoke-RestMethod -Method Post -Uri "$Server/api/generate" -ContentType 'application/json' `
            -Body ('{"model":"' + $model + '","keep_alive":0}') | Out-Null
    } catch { Log "note: could not unload $model ($($_.Exception.Message))" }
}
function Oracle-Step($name, $model, $tokenizer, $effort, $extra) {
    if ($StartAt -gt [int]$name.Substring(0, 2)) { return }
    Status "RUNNING $name"; $t = Get-Date
    foreach ($m in 'qwen3-8b', 'qwen3.5-9b', 'qwen3-14b') { if ($m -ne $model) { Unload-Model $m } }
    $arguments = "run verdicts $Inputs --plan config/sweeps/ait_lds_oracle_mode_e_10k.toml " +
        "--selection `"$Logs\23_select_oracle_10k.json`" --generator local-server " +
        "--generator-model $model --tokenizer-model $tokenizer --server-url $Server " +
        "--reasoning-effort $effort --malicious-probability $extra"
    $code = Run $name $arguments
    if ($code -ne 0) {
        $trail = Select-String -Path "$StepLogs\$name.log" -Pattern 'generation trail: (.+)$' |
            Select-Object -First 1 | ForEach-Object { $_.Matches[0].Groups[1].Value.Trim() }
        if (-not $trail) { Log "FAILED $name exit $code, no trail; going on"; return }
        Log "RETRY $name exit $code, resuming from $trail"
        Copy-Item "$StepLogs\$name.log" "$StepLogs\$name.attempt1.log" -Force
        $code = Run $name "$arguments --resume-from `"$trail`""
        if ($code -ne 0) { Log "FAILED $name exit $code after one resume; going on"; return }
    }
    Log "DONE  $name in $([math]::Round(((Get-Date)-$t).TotalMinutes,1)) min"
}
Select-Step  '23_select_oracle_10k' 'config/sweeps/ait_lds_oracle_mode_e_10k.toml'
Oracle-Step '24_oracle_qwen3_8b_v2'        'qwen3-8b'   'Qwen/Qwen3-8B'   'none' ''
Oracle-Step '25_oracle_qwen3_8b_v3'        'qwen3-8b'   'Qwen/Qwen3-8B'   'none' '--prompt-template verdict-prompt-v3'
Oracle-Step '26_oracle_qwen3_8b_v4'        'qwen3-8b'   'Qwen/Qwen3-8B'   'none' '--prompt-template verdict-prompt-v4'
Oracle-Step '27_oracle_qwen3_8b_2stage'    'qwen3-8b'   'Qwen/Qwen3-8B'   'none' '--verdict-stages 2'
Oracle-Step '28_oracle_qwen3.5_9b_v2'      'qwen3.5-9b' 'Qwen/Qwen3.5-9B' 'none' ''
Oracle-Step '29_oracle_qwen3_14b_v2'       'qwen3-14b'  'Qwen/Qwen3-14B'  'none' ''
Oracle-Step '30_oracle_qwen3_8b_think'     'qwen3-8b'   'Qwen/Qwen3-8B'   'medium' '--cases-per-cell 40'
Oracle-Step '31_oracle_qwen3.5_9b_think'   'qwen3.5-9b' 'Qwen/Qwen3.5-9B' 'medium' '--cases-per-cell 40'
Oracle-Step '32_oracle_qwen3_14b_think'    'qwen3-14b'  'Qwen/Qwen3-14B'  'medium' '--cases-per-cell 40'

# Retrieval follow-ups: Qwen3-Embedding-4B against the 0.6B model at 10k, then the options mode R
# never swept (Qwen3 rerankers 0.6B and 4B, template rungs for A2 and A3), about 5-6 GPU hours.
Select-Step  '33_select_embedding_model_10k' 'config/sweeps/ait_lds_embedding_model_10k.toml'
Select-Step  '34_select_mode_r_extended' 'config/sweeps/ait_lds_mode_r_extended.toml'

Status 'DONE mode_e'
Log 'DONE  mode_e.ps1'
