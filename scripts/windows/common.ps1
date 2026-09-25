# Shared by the scripts in this folder: where the data, the Python environment and Ollama are,
# and whether the models are in place. Dot-source it: . "$PSScriptRoot\common.ps1"

# -DataRoot, else $env:BAKEOFF_DATA_ROOT, else $HOME\bakeoff-data, as a full path.
function Resolve-DataRoot([string]$DataRoot) {
    if (-not $DataRoot) { $DataRoot = $env:BAKEOFF_DATA_ROOT }
    if (-not $DataRoot) { $DataRoot = "$HOME\bakeoff-data" }
    return $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($DataRoot)
}

# -Python, else $env:UV_PROJECT_ENVIRONMENT\Scripts\python.exe, else the repo's .venv.
function Resolve-Python([string]$Python, [string]$Repo) {
    if ($Python) {
        $candidates = @($Python)
    } else {
        $candidates = @()
        if ($env:UV_PROJECT_ENVIRONMENT) { $candidates += "$env:UV_PROJECT_ENVIRONMENT\Scripts\python.exe" }
        $candidates += "$Repo\.venv\Scripts\python.exe"
    }
    foreach ($candidate in $candidates) {
        if (Test-Path $candidate -PathType Leaf) { return (Resolve-Path $candidate).Path }
    }
    throw ("No Python environment found (looked for $($candidates -join ', ')). Run " +
        "'uv sync --all-groups --all-extras' in $Repo, or pass -Python <path to python.exe>.")
}

# ollama on the PATH, else the default install folder.
function Resolve-Ollama {
    $command = Get-Command ollama -ErrorAction SilentlyContinue
    if ($command) { return $command.Source }
    $default = "$env:LOCALAPPDATA\Programs\Ollama\ollama.exe"
    if (Test-Path $default -PathType Leaf) { return $default }
    throw "Ollama was not found on the PATH or at $default. Install Ollama 0.12.11 or newer."
}

# The run scripts work offline, so every Hugging Face model must already be in the local cache.
# Returns $null when it is, else the message to stop with.
function Test-ModelsCached([string]$Py, [string]$Repo) {
    $report = cmd /c "`"$Py`" `"$Repo\scripts\download_models.py`" --check 2>&1"
    if ($LASTEXITCODE -eq 0) { return $null }
    return ("Models are missing from the Hugging Face cache, and this script runs offline:`n" +
        (($report | ForEach-Object { "  $_" }) -join "`n") +
        "`nRun scripts\windows\setup_models.ps1 once, then start this script again.")
}

# The Ollama models the scripts name, as setup_models.ps1 creates them. Returns $null when all
# are there, else the message to stop with.
function Test-OllamaModels([string]$Ollama, [string[]]$Models) {
    $listed = cmd /c "`"$Ollama`" list 2>&1"
    if ($LASTEXITCODE -ne 0) { return "Ollama is not answering ('ollama list' exit $LASTEXITCODE). Start Ollama first." }
    $names = $listed | Select-Object -Skip 1 | ForEach-Object { ($_ -split '\s+')[0] -replace ':latest$', '' }
    $missing = $Models | Where-Object { $names -notcontains $_ }
    if (-not $missing) { return $null }
    return "Ollama has no model named $($missing -join ', '). Run scripts\windows\setup_models.ps1 once, then start this script again."
}
