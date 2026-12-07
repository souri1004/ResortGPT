# ResortGPT task runner for Windows (mirrors the Makefile).
# Usage: .\scripts\run.ps1 <setup|data|generate|clean|forecast|timemachine|tokens|concierge|ui|mlflow-ui|test|lint|all>
param([Parameter(Position = 0)][string]$Task = "all")

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$py = Join-Path $root ".venv\Scripts\python.exe"
Set-Location $root

function Invoke-Step([string]$Exe, [string[]]$Arguments) {
    & $Exe @Arguments
    if ($LASTEXITCODE -ne 0) { throw "Step failed: $Exe $Arguments" }
}

switch ($Task) {
    "setup"    { Invoke-Step "py" @("-3.11", "-m", "venv", ".venv"); Invoke-Step $py @("-m", "pip", "install", "-e", ".[dev,neural]") }
    "data"     { Invoke-Step $py @("-m", "resortgpt.data.pipeline", "all") }
    "generate" { Invoke-Step $py @("-m", "resortgpt.data.pipeline", "generate") }
    "clean"    { Invoke-Step $py @("-m", "resortgpt.data.pipeline", "clean") }
    "forecast" { Invoke-Step $py @("-m", "resortgpt.forecast.pipeline") }
    "timemachine" { Invoke-Step $py @("-m", "resortgpt.forecast.timemachine") }
    "tokens"   { Invoke-Step $py @("-m", "resortgpt.tokens.pipeline") }
    "concierge" { Invoke-Step $py @("-m", "resortgpt.data.build_concierge_data"); Invoke-Step $py @("-m", "resortgpt.concierge.ingest.indexer") }
    "ui"       { Invoke-Step (Join-Path $root ".venv\Scripts\streamlit.exe") @("run", "src/resortgpt/ui/app.py") }
    "mlflow-ui" { Invoke-Step (Join-Path $root ".venv\Scripts\mlflow.exe") @("ui", "--backend-store-uri", "sqlite:///mlruns/mlflow.db") }
    "test"     { Invoke-Step $py @("-m", "pytest") }
    "lint"     { Invoke-Step $py @("-m", "ruff", "check", "src", "tests") }
    "all"      { Invoke-Step $py @("-m", "resortgpt.data.pipeline", "all"); Invoke-Step $py @("-m", "resortgpt.forecast.pipeline"); Invoke-Step $py @("-m", "resortgpt.tokens.pipeline"); Invoke-Step $py @("-m", "resortgpt.forecast.timemachine"); Invoke-Step $py @("-m", "resortgpt.data.build_concierge_data"); Invoke-Step $py @("-m", "resortgpt.concierge.ingest.indexer"); Invoke-Step $py @("-m", "pytest") }
    default    { throw "Unknown task '$Task'. Use setup|data|generate|clean|forecast|timemachine|tokens|concierge|ui|mlflow-ui|test|lint|all." }
}
