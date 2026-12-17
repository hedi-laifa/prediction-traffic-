# Windows Python environment setup

## Prerequisites

1. Install 64-bit Python 3.11 and enable the option to add Python to `PATH`.
2. Install a 64-bit Java Development Kit (JDK) 17 and set `JAVA_HOME` to its
   installation directory. Spark 3.5 requires Java 8, 11, or 17; this project
   uses JDK 17.
3. For local Spark file writes on Windows, provide Hadoop Windows utilities
   (`winutils.exe` and `hadoop.dll`) and set `HADOOP_HOME` to their parent
   directory. The project scripts expect them at
   `%LOCALAPPDATA%\UrbanTraffic\hadoop-3.3.5\bin`. The utilities are not part of
   this Python project; download them only from a source you trust and verify
   their integrity.
4. Download the dataset as described in the project README and place the
   extracted `Metro_Interstate_Traffic_Volume.csv.gz` at `data/raw/`.

Confirm Python and Java are available in a new PowerShell window:

```powershell
python --version
java -version
```

## Create the virtual environment

Run these commands once from the project folder:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
```

## Prepare a PowerShell window

Do this in each new window before running a `python` command. It selects the Python in
`.venv`, Java, and Hadoop for that window only:

```powershell
Set-ExecutionPolicy -Scope Process Bypass
. .\scripts\setup_env.ps1
python scripts\inspect_dataset.py
```

`run_dashboard.ps1` and `run_tests.ps1` do this by themselves.

## Troubleshooting

- **`No module named ...` or `python` uses the wrong version:** prepare the window as
  shown above.
- **JDK 17 not found:** install Eclipse Temurin JDK 17 in its default folder.
- **Hadoop utilities not found:** put `winutils.exe` and `hadoop.dll` in
  `%LOCALAPPDATA%\UrbanTraffic\hadoop-3.3.5\bin`.
- **"An Application Control policy has blocked this file":** Windows blocks unsigned
  launchers such as `streamlit.exe`. Use `python -m streamlit run dashboard\app.py`,
  as the project script does. Do not turn the protection off.
- **Dataset not found:** check that `data\raw` contains
  `Metro_Interstate_Traffic_Volume.csv.gz`.
