# Windows helper. Usage: .\tasks.ps1 <setup|test|verify|git-path|app>
param([Parameter(Position = 0)][string]$Task = "test", [Parameter(ValueFromRemainingArguments = $true)]$args)

function Use-GitDesktopGit {
    # GitHub Desktop bundles git; its folder is versioned (app-X.Y.Z), so resolve by glob. Session-only PATH change.
    if (Get-Command git -ErrorAction SilentlyContinue) { return }
    $g = Get-ChildItem "$env:LOCALAPPDATA\GitHubDesktop\app-*\resources\app\git\cmd\git.exe" -ErrorAction SilentlyContinue |
        Sort-Object FullName | Select-Object -Last 1
    if ($g) { $env:PATH = "$($g.DirectoryName);$env:PATH" } else { Write-Warning "git not found" }
}

switch ($Task) {
    "git-path" { Use-GitDesktopGit; git --version }
    "setup" {
        python -m venv .venv
        & .\.venv\Scripts\python.exe -m pip install --upgrade pip
        & .\.venv\Scripts\python.exe -m pip install -r requirements.txt
    }
    "run" {  # .\tasks.ps1 run -m ednet_risk.pipeline.pilot  (src/ on PYTHONPATH, no editable install needed)
        $env:PYTHONPATH = "$PSScriptRoot\src"; & .\.venv\Scripts\python.exe @args
    }
    "verify" {  # final release check; run where models/final/ exists. Exit code 0 PASS, 1 FAIL, 2 INCOMPLETE (e.g. models missing)
        $env:PYTHONPATH = "$PSScriptRoot\src"; Use-GitDesktopGit; & .\.venv\Scripts\python.exe -m ednet_risk.pipeline.verify_release @args
    }
    "test" { Use-GitDesktopGit; & .\.venv\Scripts\python.exe -m pytest }
    "app"  {  # dashboard at http://localhost:8501 (reads reports/ and models/final/; model files are git-ignored)
        $env:PYTHONPATH = "$PSScriptRoot\src"; & .\.venv\Scripts\python.exe -m streamlit run app/Home.py --server.port 8501 @args
    }
    default { Write-Error "Unknown task: $Task" }
}
