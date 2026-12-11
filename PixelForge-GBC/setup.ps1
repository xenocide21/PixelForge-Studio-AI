# PixelForge GBC Stage 0 setup for Windows.
# Installs GBDK-2020 and RGBDS into a folder without spaces, creates a Python venv,
# and checks every reference task. Run from this folder:
#   powershell -ExecutionPolicy Bypass -File .\setup.ps1
param(
    [string]$ToolsDir = "$env:LOCALAPPDATA\PixelForge\tools"
)
$ErrorActionPreference = "Stop"
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $here

if ($ToolsDir -match " ") { throw "ToolsDir must not contain spaces (GBDK's lcc breaks on them): $ToolsDir" }
New-Item -ItemType Directory -Force -Path $ToolsDir | Out-Null

function Get-Tool($url, $zip, $dest) {
    if (Test-Path $dest) { Write-Host "Found $dest"; return }
    Write-Host "Downloading $url"
    Invoke-WebRequest -Uri $url -OutFile $zip
    Expand-Archive -Path $zip -DestinationPath $dest -Force
    Remove-Item $zip
}

Get-Tool "https://github.com/gbdk-2020/gbdk-2020/releases/latest/download/gbdk-win64.zip" "$ToolsDir\gbdk.zip" "$ToolsDir\gbdk-dist"
Get-Tool "https://github.com/gbdev/rgbds/releases/latest/download/rgbds-win64.zip" "$ToolsDir\rgbds.zip" "$ToolsDir\rgbds"
$gbdk = "$ToolsDir\gbdk-dist\gbdk"

$config = @{ GBDK_HOME = $gbdk; RGBDS_HOME = "$ToolsDir\rgbds" } | ConvertTo-Json
Set-Content -Path "$here\harness\tools.json" -Value $config -Encoding UTF8

$py = Get-Command py -ErrorAction SilentlyContinue
if ($py) { $python = "py"; $pyArgs = @("-3") } else { $python = "python"; $pyArgs = @() }
if (-not (Test-Path "$here\.venv")) { & $python @pyArgs -m venv "$here\.venv" }
& "$here\.venv\Scripts\python.exe" -m pip install --upgrade pip | Out-Null
& "$here\.venv\Scripts\python.exe" -m pip install -r "$here\requirements.txt"

Write-Host "`nValidating reference solutions..."
& "$here\.venv\Scripts\python.exe" -m harness.evaluate tasks
