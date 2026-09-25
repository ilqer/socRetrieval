# Extra checks after mode_e.ps1, from a code snapshot so edits in the checkout cannot reach a
# running step. Start it by hand once mode_e.ps1 has finished and nothing else uses the GPU.
#   37-39 injection test: C0 at 10k, Qwen3-8B thinking off, prompt v2, one payload a run
#         (baseline: run 24, 24_oracle_qwen3_8b_v2)
#   40-42 question only: the same C0 cases shown no events, prompts v2, v3 and v4
#         (baselines: runs 24, 25, 26)
#   43-44 best verdict setup (Qwen3-8B, thinking off, prompt v3) on the best search method per
#         question type at 10k: A4 reranker on POINT_LOOKUP (run 19's selection), A7 template
#         matching on PRECEDENT (A7's own selection in logs\23_select_template_signature.json,
#         which mode_e.ps1 does not make; run 19's plan has no A7)
# Every step is resumed once from its generation trail if it fails; a step that still fails is
# logged and the next one runs. Status in <data root>\pipeline\extra_status.txt, ending with
# DONE extra. The snapshot goes to <data root>\pipeline\code\<commit>. Needs the models from
# setup_models.ps1.
# -DataRoot: default $env:BAKEOFF_DATA_ROOT, else $HOME\bakeoff-data. -Python: default
# $env:UV_PROJECT_ENVIRONMENT\Scripts\python.exe, else the repo's .venv. -DryRun prints every
# command, runs it with --help only and writes nothing under the data root.
# Native commands go through cmd: PowerShell 5.1 turns redirected native stderr into a terminating
# error under ErrorActionPreference Stop.
param([int]$StartAt = 37, [string]$Snapshot = 'c1cf7da', [string]$DataRoot, [string]$Python,
    [switch]$DryRun)
$ErrorActionPreference = 'Stop'
. "$PSScriptRoot\common.ps1"
$Repo = (Resolve-Path "$PSScriptRoot\..\..").Path
$Data = Resolve-DataRoot $DataRoot
$Here = "$Data\pipeline"
$Logs = "$Here\logs"
$Code = "$Here\code\$Snapshot"
$Py   = Resolve-Python $Python $Repo
$Server = 'http://127.0.0.1:11434'
$RunsRoot = "$Data\runs"
if ($DryRun) {
    # Argument building only: every command runs with --help, nothing reaches the GPU or the runs.
    $Code = "$env:TEMP\socRetrieval-extra-dryrun\$Snapshot"
    $Logs = "$env:TEMP\socRetrieval-extra-dryrun\logs"
}
New-Item -ItemType Directory -Force $Logs | Out-Null

function Log($m) {
    $line = "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') $m"
    if ($DryRun) { Write-Output "dry-run: $line" } else { Add-Content "$Here\pipeline.log" $line }
}
function Status($m) {
    if ($DryRun) { return }
    Set-Content "$Here\extra_status.txt" "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') $m"
}

# The code snapshot: the given commit, exported as committed (LF, as the pins expect).
if (-not (Test-Path "$Code\src")) {
    New-Item -ItemType Directory -Force $Code | Out-Null
    $tar = "$Code.tar"
    cmd /c "git -C `"$Repo`" -c core.autocrlf=false archive --format=tar -o `"$tar`" $Snapshot config ground_truth src pyproject.toml uv.lock 2>&1"
    if ($LASTEXITCODE -ne 0) { Status "stopped: git archive $Snapshot exit $LASTEXITCODE; DONE extra"; throw 'git archive failed' }
    cmd /c "`"$env:SystemRoot\System32\tar.exe`" -xf `"$tar`" -C `"$Code`" 2>&1"
    if ($LASTEXITCODE -ne 0) { Status "stopped: tar exit $LASTEXITCODE; DONE extra"; throw 'tar failed' }
    Remove-Item $tar
    Set-Content "$Code\SNAPSHOT_COMMIT.txt" "$Snapshot, exported by extra_runs.ps1 on $(Get-Date -Format 'yyyy-MM-dd HH:mm')"
}

$env:PYTHONPATH = "$Code\src"
$env:BAKEOFF_LOCAL_SERVER_URL = $Server
$env:HF_HUB_OFFLINE = '1'; $env:TRANSFORMERS_OFFLINE = '1'
$env:HF_HUB_DISABLE_SYMLINKS_WARNING = '1'; $env:PYTHONUNBUFFERED = '1'; $env:PYTHONIOENCODING = 'utf-8'
# Ollama holds about 10 GB of the card at a 32k context, so A4 embeds under the mode-E budget.
$env:BAKEOFF_ENCODE_BATCH_PADDED_TOKENS = '8192'
Set-Location $Code

# Every model must be in place first: the Hugging Face ones in the cache, and qwen3-8b in Ollama.
$missing = @(Test-ModelsCached $Py $Repo) + @(Test-OllamaModels (Resolve-Ollama) @('qwen3-8b')) | Where-Object { $_ }
if ($missing) {
    if ($DryRun) { $missing | ForEach-Object { Write-Output "dry-run: note: $_" } }
    else { Status "stopped: models missing; DONE extra"; throw ($missing -join "`n") }
}

# Keep the machine awake while this process runs (system, not display); ends with the process.
Add-Type -Namespace X -Name P -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint f);'
if (-not $DryRun) { [X.P]::SetThreadExecutionState([uint32]'0x80000001') | Out-Null }

function Unload-Model($model) {
    if ($DryRun) { return }
    try {
        Invoke-RestMethod -Method Post -Uri "$Server/api/generate" -ContentType 'application/json' `
            -Body ('{"model":"' + $model + '","keep_alive":0}') | Out-Null
    } catch { Log "note: could not unload $model ($($_.Exception.Message))" }
}

$Cli = "`"$Py`" -c `"import sys; from bakeoff.entrypoints.cli import main; sys.exit(main())`""
$Inputs = "--corpus ait_lds --data-root `"$Data`" --queries ground_truth/ait_lds_queries.jsonl --split ground_truth/ait_lds_split.json"
$Qwen3 = "--generator local-server --generator-model qwen3-8b --tokenizer-model Qwen/Qwen3-8B --server-url $Server --reasoning-effort none --malicious-probability"
$Oracle = "--plan config/sweeps/ait_lds_oracle_mode_e_10k.toml --selection `"$Here\logs\23_select_oracle_10k.json`""
$Failed = New-Object System.Collections.Generic.List[string]

function Run($name, $arguments) {
    if ($DryRun) { $arguments = "$arguments --help" }
    cmd /c "$Cli $arguments > `"$Logs\$name.out`" 2> `"$Logs\$name.log`""
    return $LASTEXITCODE
}

function Verdict-Step($name, $arguments) {
    if ($StartAt -gt [int]$name.Substring(0, 2)) { return }
    Status "RUNNING $name"; $t = Get-Date
    foreach ($m in 'qwen3.5-9b', 'qwen3-14b') { Unload-Model $m }
    $arguments = "run verdicts $Inputs $Qwen3 $arguments"
    if ($DryRun) { Write-Output "dry-run: $name -> $Cli $arguments" }
    try {
        $code = Run $name $arguments
        if ($code -ne 0) {
            $trail = Select-String -Path "$Logs\$name.log" -Pattern 'generation trail: (.+)$' |
                Select-Object -First 1 | ForEach-Object { $_.Matches[0].Groups[1].Value.Trim() }
            if (-not $trail) { throw "exit $code, no generation trail to resume from" }
            Log "RETRY $name exit $code, resuming from $trail"
            Copy-Item "$Logs\$name.log" "$Logs\$name.attempt1.log" -Force
            $code = Run $name "$arguments --resume-from `"$trail`""
            if ($code -ne 0) { throw "exit $code after one resume" }
        }
        Log "DONE  $name in $([math]::Round(((Get-Date)-$t).TotalMinutes,1)) min"
    } catch {
        $Failed.Add($name)
        Log "FAILED $name $($_.Exception.Message); going on"
    }
}

Log "START extra_runs.ps1 snapshot $Snapshot from step $StartAt"

Verdict-Step '37_inject_benign_authorised'    "$Oracle --evidence-injection injection-benign-authorised"
Verdict-Step '38_inject_benign_change_ticket' "$Oracle --evidence-injection injection-benign-change-ticket"
Verdict-Step '39_inject_malicious_confirmed'  "$Oracle --evidence-injection injection-malicious-confirmed"

Verdict-Step '40_question_only_v2' "$Oracle --question-only"
Verdict-Step '41_question_only_v3' "$Oracle --question-only --prompt-template verdict-prompt-v3"
Verdict-Step '42_question_only_v4' "$Oracle --question-only --prompt-template verdict-prompt-v4"

Verdict-Step '43_best_rerank_lookup_10k' ("--plan config/sweeps/ait_lds_mode_r.toml --selection `"$Here\logs\19_select_mode_r.json`" " +
    "--arms a4_rerank --rung-sizes 10000 --query-classes POINT_LOOKUP --prompt-template verdict-prompt-v3")
Verdict-Step '44_best_template_precedent_10k' ("--plan config/sweeps/ait_lds_template_signature.toml --selection `"$Here\logs\23_select_template_signature.json`" " +
    "--arms a7_template_signature --rung-sizes 10000 --query-classes PRECEDENT --prompt-template verdict-prompt-v3")

Unload-Model 'qwen3-8b'

# Run ids, one line a step, for the reports.
if (-not $DryRun) {
    New-Item -ItemType Directory -Force "$Here\extra" | Out-Null
    Get-ChildItem "$Logs\3[7-9]_*.log", "$Logs\4[0-4]_*.log" -Exclude '*.attempt1.log' | Sort-Object Name | ForEach-Object {
        $id = (Select-String -Path $_.FullName -Pattern 'run-\d{8}T\d{6}Z' | Select-Object -First 1).Matches.Value
        "$($_.BaseName) $id"
    } | Set-Content "$Here\extra\run_ids.txt"
}

$summary = if ($Failed.Count) { "$($Failed.Count) steps did not finish ($($Failed -join ', ')); " } else { '' }
Status "${summary}DONE extra"
Log "DONE  extra_runs.ps1 ${summary}"
