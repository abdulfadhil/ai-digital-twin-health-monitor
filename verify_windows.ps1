$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot

$reportPath = Join-Path $PSScriptRoot 'windows-verification-report.txt'
"AI-Driven Digital Twin Health Monitor - Windows verification" | Set-Content -LiteralPath $reportPath
"Started: $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss zzz')" | Add-Content -LiteralPath $reportPath

try {
    $pythonVersion = & py -3.13 --version 2>&1
    if ($LASTEXITCODE -ne 0) {
        throw 'Python 3.13 was not found. Install Python 3.13 (64-bit), then rerun this script.'
    }
    "Python: $pythonVersion" | Tee-Object -FilePath $reportPath -Append

    if (-not (Test-Path -LiteralPath '.venv\Scripts\python.exe')) {
        & py -3.13 -m venv .venv
        if ($LASTEXITCODE -ne 0) { throw 'Could not create the project virtual environment.' }
    }

    $venvPython = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
    & $venvPython -m pip install --upgrade pip 2>&1 | Tee-Object -FilePath $reportPath -Append
    if ($LASTEXITCODE -ne 0) { throw 'pip upgrade failed. Check the installation output in the report.' }

    & $venvPython -m pip install -r requirements.txt 2>&1 | Tee-Object -FilePath $reportPath -Append
    if ($LASTEXITCODE -ne 0) { throw 'Dependency installation failed. Check the installation output in the report.' }

    "`n--- Python compilation ---" | Tee-Object -FilePath $reportPath -Append
    & $venvPython -m compileall -q . 2>&1 | Tee-Object -FilePath $reportPath -Append
    if ($LASTEXITCODE -ne 0) { throw 'Python compilation failed.' }

    "`n--- Automated test suite ---" | Tee-Object -FilePath $reportPath -Append
    & $venvPython -m unittest discover -s tests -v 2>&1 | Tee-Object -FilePath $reportPath -Append
    if ($LASTEXITCODE -ne 0) { throw 'One or more automated tests failed.' }

    "`nRESULT: PASS" | Tee-Object -FilePath $reportPath -Append
    "Finished: $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss zzz')" | Add-Content -LiteralPath $reportPath
    Write-Host "`nVerification passed. Report saved to: $reportPath" -ForegroundColor Green
}
catch {
    "`nRESULT: FAIL" | Add-Content -LiteralPath $reportPath
    "Error: $($_.Exception.Message)" | Add-Content -LiteralPath $reportPath
    "Finished: $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss zzz')" | Add-Content -LiteralPath $reportPath
    Write-Host "`nVerification did not complete. Read: $reportPath" -ForegroundColor Red
    Write-Host $_.Exception.Message -ForegroundColor Red
    exit 1
}
