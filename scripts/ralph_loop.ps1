param(
    [switch]$StatusOnly,
    [int]$MaxIterations = 1
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
$VenvPy = Join-Path $RepoRoot ".venv\Scripts\python.exe"
$PythonExe = if (Test-Path $VenvPy) { $VenvPy } else { "python" }

$ArgsList = @((Join-Path $PSScriptRoot "ralph_loop.py"), "--max-iterations", $MaxIterations)
if ($StatusOnly) {
    $ArgsList += "--status-only"
}

& $PythonExe @ArgsList
exit $LASTEXITCODE
