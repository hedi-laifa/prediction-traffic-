# Start the dashboard at http://127.0.0.1:8501.
$ErrorActionPreference = "Stop"
. (Join-Path $PSScriptRoot "setup_env.ps1")

& $python -m streamlit run dashboard\app.py --server.address 127.0.0.1 --server.port 8501 --server.headless true
exit $LASTEXITCODE
