<#
.SYNOPSIS
  Authenticate with GitHub CLI (if needed), create the public repository "buckwell", and push main.
#>
$ErrorActionPreference = 'Stop'
$gh = 'C:\Program Files\GitHub CLI\gh.exe'
if (-not (Test-Path $gh)) { $gh = 'gh' }

Push-Location $PSScriptRoot
try {
    & $gh auth status 2>$null
    if ($LASTEXITCODE -ne 0) {
        Write-Host "Not signed into GitHub CLI yet. Launching browser login..." -ForegroundColor Yellow
        & $gh auth login --web --git-protocol https
        if ($LASTEXITCODE -ne 0) { throw "GitHub login failed." }
    }
    Write-Host "Creating and pushing public GitHub repo 'buckwell'..." -ForegroundColor Cyan
    & $gh repo create buckwell --public --source=. --remote=origin --push --description "732+ tok/s stock Qwen4-35B-A3B NVFP4 at 512K context on a laptop RTX 5070 Ti 12 GB (custom Blackwell sm_120 Basalt kernels)"
    if ($LASTEXITCODE -ne 0) {
        Write-Host "Repo may already exist; pushing main to origin..." -ForegroundColor Yellow
        git push -u origin main
    }
    Write-Host "Done! Repository pushed to GitHub." -ForegroundColor Green
} finally {
    Pop-Location
}
