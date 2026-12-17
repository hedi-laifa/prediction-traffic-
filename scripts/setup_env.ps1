# Prepare Python, Java, and Hadoop for this PowerShell window.
# Load it from the project folder with a dot and a space first:
#     . .\scripts\setup_env.ps1

$projectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$pythonScripts = Join-Path $projectRoot ".venv\Scripts"
$python = Join-Path $pythonScripts "python.exe"
$hadoopHome = Join-Path $env:LOCALAPPDATA "UrbanTraffic\hadoop-3.3.5"
$javaRoot = "C:\Program Files\Eclipse Adoptium"
$javaCandidates = @()
if (Test-Path -LiteralPath $javaRoot) {
    $javaCandidates = @(
        Get-ChildItem -LiteralPath $javaRoot -Directory |
            Sort-Object Name -Descending
    )
}

if (-not (Test-Path -LiteralPath $python)) {
    throw "The .venv folder was not found. See docs\windows-setup.md."
}
if ($javaCandidates.Count -eq 0) {
    throw "JDK 17 was not found under '$javaRoot'. Install JDK 17 first."
}
if (
    -not (Test-Path -LiteralPath (Join-Path $hadoopHome "bin\winutils.exe")) -or
    -not (Test-Path -LiteralPath (Join-Path $hadoopHome "bin\hadoop.dll"))
) {
    throw "Windows Hadoop utilities were not found under '$hadoopHome'. See docs\windows-setup.md."
}

$env:JAVA_HOME = $javaCandidates[0].FullName
$env:HADOOP_HOME = $hadoopHome
$env:PATH = "$pythonScripts;$($env:JAVA_HOME)\bin;$hadoopHome\bin;$env:PATH"
$env:PYSPARK_PYTHON = "python"
$env:PYSPARK_DRIVER_PYTHON = "python"
Set-Location $projectRoot
