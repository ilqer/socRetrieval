# Unattended mode-E run (socRetrieval handoff task "real mode-E runs"), from a code snapshot so edits
# in the OneDrive checkout cannot reach a running step.
#   16 pinned mode-R selection at 1k      17 mode E, mode-R arms, 1k      18 mode E, A0/A5/A6, 1k
#   19 pinned mode-R selection 10k/100k   20 mode E, mode-R arms, 10k/100k 21 mode E, A5/A6, 10k/100k
# Selection steps run with Ollama unloaded and the default embedding budget. Mode-E steps lower the
# embedding budget to 8,192 padded tokens, because Ollama holds 10 GB of the card at a 32k context.
# A failed mode-E step is resumed once from its generation trail. Restart from a step: -StartAt 19.
# Native commands go through cmd: PowerShell 5.1 turns redirected native stderr into a terminating
# error under ErrorActionPreference Stop.
param([int]$StartAt = 15, [int]$CasesPerCell = 40, [string]$Snapshot = '56e738b')
$ErrorActionPreference = 'Stop'
$Data = "$HOME\bakeoff-data"
$Here = "$Data\pc"
$Logs = "$Here\logs"
$Code = "$Here\code\$Snapshot"
$Py   = "$HOME\.venvs\socRetrieval\Scripts\python.exe"
$Ollama = "$HOME\AppData\Local\Programs\Ollama\ollama.exe"
$Server = 'http://127.0.0.1:11434'
$env:PYTHONPATH = "$Code\src"
$env:BAKEOFF_LOCAL_SERVER_URL = $Server  # A5/A6's agent model reads the server from here, not --server-url
$env:HF_HUB_OFFLINE = '1'; $env:TRANSFORMERS_OFFLINE = '1'
$env:HF_HUB_DISABLE_SYMLINKS_WARNING = '1'; $env:PYTHONUNBUFFERED = '1'; $env:PYTHONIOENCODING = 'utf-8'
Set-Location $Code

function Log($m) { Add-Content "$Here\pipeline.log" "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') $m" }
function Status($m) { Set-Content "$Here\mode_e_status.txt" "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') $m" }
function Fail($m) { Status "FAILED $m"; Log "FAILED $m"; throw $m }
function Unload-Generator {
    try {
        Invoke-RestMethod -Method Post -Uri "$Server/api/generate" -ContentType 'application/json' `
            -Body '{"model":"qwen3-8b","keep_alive":0}' | Out-Null
    } catch { Log "note: could not unload qwen3-8b ($($_.Exception.Message))" }
}

$Cli = "`"$Py`" -c `"import sys; from bakeoff.entrypoints.cli import main; sys.exit(main())`""
$Inputs = "--corpus ait_lds --data-root `"$Data`" --queries ground_truth/ait_lds_queries.jsonl --split ground_truth/ait_lds_split.json"
$Verdicts = "run verdicts $Inputs --generator local-server --generator-model qwen3-8b --tokenizer-model Qwen/Qwen3-8B --server-url $Server --reasoning-effort none --cases-per-cell $CasesPerCell"

function Run($name, $arguments, [switch]$Json) {
    $out = if ($Json) { "$Logs\$name.json" } else { "$Logs\$name.out" }
    cmd /c "$Cli $arguments > `"$out`" 2> `"$Logs\$name.log`""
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
        $trail = Select-String -Path "$Logs\$name.log" -Pattern 'generation trail: (.+)$' |
            Select-Object -First 1 | ForEach-Object { $_.Matches[0].Groups[1].Value.Trim() }
        if (-not $trail) { Fail "$name exit $code, no generation trail to resume from" }
        Log "RETRY $name exit $code, resuming from $trail"
        Copy-Item "$Logs\$name.log" "$Logs\$name.attempt1.log" -Force
        $code = Run $name "$Verdicts $arguments --resume-from `"$trail`""
        if ($code -ne 0) { Fail "$name exit $code after one resume" }
    }
    Log "DONE  $name in $([math]::Round(((Get-Date)-$t).TotalMinutes,1)) min"
}

Start-Process powershell -WindowStyle Hidden -WorkingDirectory $Here -ArgumentList '-NoProfile', '-File', "$Here\keep_awake.ps1", '-Hours', '24'
Log "START mode_e.ps1 snapshot $Snapshot from step $StartAt, $CasesPerCell cases per cell"

if ($StartAt -le 15) {
    Status 'RUNNING 15_gpu_preflight'
    cmd /c "`"$Py`" `"$Here\gpu_preflight.py`" > `"$Logs\15_gpu_preflight.log`" 2>&1"
    if ($LASTEXITCODE -ne 0) { Fail "15_gpu_preflight exit $LASTEXITCODE" }
    $context = (& $Ollama show qwen3-8b --parameters | Select-String 'num_ctx\s+(\d+)').Matches.Groups[1].Value
    if ($context -ne '32768') { Fail "15_gpu_preflight: qwen3-8b serves a $context-token context, not 32768" }
    Log "DONE  15_gpu_preflight (qwen3-8b num_ctx $context)"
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
        $trail = Select-String -Path "$Logs\$name.log" -Pattern 'generation trail: (.+)$' |
            Select-Object -First 1 | ForEach-Object { $_.Matches[0].Groups[1].Value.Trim() }
        if (-not $trail) { Log "FAILED $name exit $code, no trail; going on"; return }
        Log "RETRY $name exit $code, resuming from $trail"
        Copy-Item "$Logs\$name.log" "$Logs\$name.attempt1.log" -Force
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
