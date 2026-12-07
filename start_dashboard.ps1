$ErrorActionPreference = "Stop"
$projectRoot = $PSScriptRoot
$pythonPath = Join-Path $projectRoot ".venv\Scripts\python.exe"

if (-not (Test-Path -LiteralPath $pythonPath)) {
    throw "Project Python environment not found. Create .venv and install requirements.txt first."
}

Set-Location -LiteralPath $projectRoot
Write-Host "Starting Customer Feedback Intelligence with Streamlit..."
Write-Host "Keep this terminal open. Stop the app with Ctrl+C."
& $pythonPath -m streamlit run streamlit_app.py
