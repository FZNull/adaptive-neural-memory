<#
.SYNOPSIS
    Launches ANM-Harness.exe (native Windows GUI app, zero console window) in Standby mode (0% GPU).
.EXAMPLE
    .\start_anm_harness.ps1
    .\start_anm_harness.ps1 -Web -Port 7860
#>
param(
    [switch]$Web,
    [int]$Port = 7860
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $MyInvocation.MyCommand.Path

if ($Web) {
    $CliRel = Join-Path $RepoRoot "harness\target\release\anm-cli.exe"
    $CliDbg = Join-Path $RepoRoot "harness\target\debug\anm-cli.exe"
    $CliBin = if (Test-Path $CliRel) { $CliRel } else { $CliDbg }
    & $CliBin web --port $Port --root $RepoRoot
    exit $LASTEXITCODE
}

$GuiRel = Join-Path $RepoRoot "harness\target\release\ANM-Harness.exe"
$GuiDbg = Join-Path $RepoRoot "harness\target\debug\ANM-Harness.exe"
$GuiBin = if (Test-Path $GuiRel) { $GuiRel } elseif (Test-Path $GuiDbg) { $GuiDbg } else { $null }

if (-not $GuiBin) {
    Write-Host "Compilando ANM-Harness.exe (release)..." -ForegroundColor Gray
    $env:PATH = "$env:USERPROFILE\.cargo\bin;$env:PATH"
    Push-Location (Join-Path $RepoRoot "harness")
    cargo build --release --bin ANM-Harness
    Pop-Location
    $GuiBin = $GuiRel
}

Start-Process -FilePath $GuiBin -ArgumentList @("--root", $RepoRoot)
