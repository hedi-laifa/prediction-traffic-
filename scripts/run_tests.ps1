# Run all tests.
$ErrorActionPreference = "Stop"
. (Join-Path $PSScriptRoot "setup_env.ps1")

& $python -m pytest -q -rs
exit $LASTEXITCODE
