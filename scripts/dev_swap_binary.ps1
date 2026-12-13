<#
.SYNOPSIS
    Hot-swap the release castor binary without restarting the MCP server.

.DESCRIPTION
    On Windows a running executable cannot be deleted or overwritten, so a
    plain `cargo build --release` fails to link while `castor.exe` is live.
    This script performs the dev dogfood swap:

      1. Removes a stale `target/release/castor.exe.prev` if it is unlocked
         (best effort; a locked .prev is simply skipped).
      2. Renames the locked `target/release/castor.exe` to
         `target/release/castor.exe.prev`. If even the rename fails (both
         files locked), falls back to a timestamped copy name
         `castor.exe.<epoch>.prev` so the build still gets a fresh target.
      3. Runs `cargo build --release`, writing a fresh
         `target/release/castor.exe` live.

    Dispatched tasks run as in-process workers inside the MCP server, so
    the fresh binary is picked up on the next MCP server restart.

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File scripts/dev_swap_binary.ps1
#>

[CmdletBinding()]
param()

$ErrorActionPreference = 'Stop'

# Resolve repo root relative to this script so the swap works from any cwd.
$repoRoot = Split-Path -Parent $PSScriptRoot
$releaseDir = Join-Path $repoRoot 'target\release'
$bin = Join-Path $releaseDir 'castor.exe'
$prev = Join-Path $releaseDir 'castor.exe.prev'

if (-not (Test-Path $releaseDir)) {
    Write-Error "release dir not found: $releaseDir (run a release build first)"
    exit 1
}

function Test-FileLocked([string]$Path) {
    if (-not (Test-Path $Path)) { return $false }
    try {
        $fs = [System.IO.File]::Open(
            $Path,
            [System.IO.FileMode]::Open,
            [System.IO.FileAccess]::ReadWrite,
            [System.IO.FileShare]::None)
        $fs.close()
        return $false
    } catch {
        return $true
    }
}

# 1. Clean an unlocked stale .prev.
if (Test-Path $prev) {
    if (Test-FileLocked $prev) {
        Write-Host "[swap] $prev is locked; leaving it in place"
    } else {
        Remove-Item $prev -Force
        Write-Host "[swap] removed stale $prev"
    }
}

# 2. Move the live binary aside.
if (Test-Path $bin) {
    if (Test-FileLocked $bin) {
        Write-Host "[swap] $bin is locked (a running instance); renaming aside"
        try {
            Move-Item -Force $bin $prev
            Write-Host "[swap] renamed castor.exe -> castor.exe.prev"
        } catch {
            $stamp = [DateTimeOffset]::UtcNow.ToUnixTimeSeconds()
            $fallback = Join-Path $releaseDir "castor.exe.$stamp.prev"
            Write-Host "[swap] .prev rename failed ($($_.Exception.Message)); using timestamped fallback $(Split-Path -Leaf $fallback)"
            # A locked source cannot be renamed; copy-then-unlink is the only
            # way to free the path so cargo can link a fresh castor.exe.
            Copy-Item $bin $fallback -Force
            try {
                [System.IO.File]::Delete($bin)
                Write-Host "[swap] copied castor.exe -> $(Split-Path -Leaf $fallback) and unlinked the original"
            } catch {
                Write-Error "castor.exe is locked AND cannot be unlinked; stop the running instance and retry: $($_.Exception.Message)"
                exit 1
            }
        }
    } else {
        Remove-Item $bin -Force
        Write-Host "[swap] removed unlocked $bin"
    }
} else {
    Write-Host "[swap] no existing $bin; building fresh"
}

# 3. Fresh release build.
Write-Host '[swap] cargo build --release ...'
Push-Location $repoRoot
try {
    cargo build --release
    if ($LASTEXITCODE -ne 0) {
        Write-Error "cargo build --release failed with exit code $LASTEXITCODE"
        exit $LASTEXITCODE
    }
} finally {
    Pop-Location
}

if (Test-Path $bin) {
    $info = Get-Item $bin
    Write-Host ("[swap] fresh binary live: {0} ({1:u})" -f $info.FullName, $info.LastWriteTime)
} else {
    Write-Error "build reported success but $bin is missing"
    exit 1
}