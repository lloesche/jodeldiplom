# Runs the same three test tiers as the Makefile from PowerShell on Windows
# (where MSYS2 `make` may not be installed and the GUI-subsystem player exe
# does not attach stdout when invoked as `jodeldiplom --data-folder`).
#
# Usage:
#   pwsh scripts/test.ps1               # fast everyday tier (like `make test`)
#   pwsh scripts/test.ps1 models        # slow real-checkpoint tier (`make test-models`)
#   pwsh scripts/test.ps1 bench-checks  # timing checks (`make bench-checks`)

param(
    [ValidateSet('fast', 'models', 'bench-checks')]
    [string]$Tier = 'fast',
    [string]$Cargo = $(if ($env:CARGO) { $env:CARGO } else { 'cargo' })
)

$ErrorActionPreference = 'Stop'

$root = Split-Path -Parent $PSScriptRoot
$savedEnv = @{
    JODEL_REQUIRE_GPU      = $env:JODEL_REQUIRE_GPU
    JODEL_REQUIRE_MODELS   = $env:JODEL_REQUIRE_MODELS
    JODEL_DATA             = $env:JODEL_DATA
    JODEL_SKIPS            = $env:JODEL_SKIPS
    JODEL_VISION_PRECISION = $env:JODEL_VISION_PRECISION
}

Push-Location $root
try {
    if (-not $env:JODEL_REQUIRE_GPU) {
        $env:JODEL_REQUIRE_GPU = '1'
    }

    function Resolve-DataFolder {
        if ($env:JODEL_DATA) {
            return $env:JODEL_DATA
        }
        $config = Join-Path $env:APPDATA 'Jodeldiplom\config.toml'
        if (Test-Path $config) {
            foreach ($line in Get-Content $config) {
                if ($line -match '^\s*data_folder\s*=\s*"([^"]+)"') {
                    $parent = $Matches[1] -replace '\\\\', '\'
                    $inner = Join-Path $parent 'Jodeldiplom Data'
                    if (Test-Path $inner) { return $inner }
                    return $parent
                }
            }
        }
        return Join-Path $env:LOCALAPPDATA 'Jodeldiplom\Jodeldiplom Data'
    }

    $skips = Join-Path $root 'target\test-skips.txt'
    $cpuCrates = @(
        '-p', 'durable', '-p', 'jodel-dsp', '-p', 'jodel-tensors', '-p', 'jodel-lyrics',
        '-p', 'jodel-synth', '-p', 'jodel-rhythm', '-p', 'jodel-rhythm-tools',
        '-p', 'jodel-output', '-p', 'jodel-playback', '-p', 'jodel-testkit'
    )

    $failed = 0
    function Invoke-Step {
        param([string[]]$CargoArgs)
        & $Cargo @CargoArgs
        if ($LASTEXITCODE -ne 0) {
            $script:failed = 1
        }
    }

    if ($Tier -eq 'fast' -or $Tier -eq 'models') {
        $data = Resolve-DataFolder
        if (-not (Test-Path $data)) {
            Write-Error "Data folder not found at '$data'; set JODEL_DATA."
            exit 1
        }
        Write-Host "The player's data folder: $data"
        New-Item -ItemType Directory -Force -Path (Split-Path -Parent $skips) | Out-Null
        Remove-Item -Force -ErrorAction SilentlyContinue $skips
        $env:JODEL_DATA = $data
        $env:JODEL_SKIPS = $skips
    }

    switch ($Tier) {
        'fast' {
            Invoke-Step (@('test', '--release', '--locked', '--no-fail-fast') + $cpuCrates)
            Invoke-Step @('test', '--release', '--locked', '--no-fail-fast', '-p', 'jodel-looks', '--lib')
            Invoke-Step @('test', '--release', '--locked', '--no-fail-fast', '-p', 'jodeldiplom', '--lib', '--test', 'fast')
            Invoke-Step @('test', '--release', '--locked', '--no-fail-fast', '-p', 'jodel-looks', '--test', 'main', '--', '--test-threads=1')
            Invoke-Step @('test', '--release', '--locked', '--no-fail-fast', '-p', 'jodel-gpu', '--features', 'dev-tools', '--', '--test-threads=1')
            Invoke-Step @('test', '--release', '--locked', '--no-fail-fast', '-p', 'jodeldiplom', '--test', 'gpu', '--test', 'gpu_fonts', '--', '--test-threads=1')

            Write-Host ''
            if ((Test-Path $skips) -and ((Get-Item $skips).Length -gt 0)) {
                Write-Host "Skipped, for what is not in the data folder:"
                Get-Content $skips | Select-Object -Unique | ForEach-Object { Write-Host "  $_" }
            } else {
                Write-Host 'No test skipped.'
            }
        }
        'models' {
            $env:JODEL_REQUIRE_MODELS = '1'
            Invoke-Step @('test', '--release', '--locked', '--no-fail-fast', '-p', 'jodel-gpu', '--lib', '--', 'asr::tests::', '--ignored', '--test-threads=1')
            Invoke-Step @('test', '--release', '--locked', '--no-fail-fast', '-p', 'jodel-gpu', '--features', 'dev-tools', '--test', 'main', '--test', 'footprints', '--', '--ignored', '--skip', 'the_tokens_are_the_references', '--skip', 'a_full_chunk_is_quick', '--test-threads=1')
            $env:JODEL_VISION_PRECISION = 'full'
            Invoke-Step @('test', '--release', '--locked', '--no-fail-fast', '-p', 'jodel-gpu', '--test', 'main', '--', 'vision::', 'sharp::', 'infinisplat::', 'clap::the_audio_embeddings_are_the_references', '--ignored', '--test-threads=1')
            Remove-Item Env:JODEL_VISION_PRECISION -ErrorAction SilentlyContinue
            Invoke-Step @('test', '--release', '--locked', '--no-fail-fast', '-p', 'jodeldiplom', '--test', 'fast', '--', 'looks_songs::', '--ignored', '--test-threads=1')
            Invoke-Step @('test', '--release', '--locked', '--no-fail-fast', '-p', 'jodeldiplom', '--test', 'gpu', '--', 'story::', '--ignored', '--test-threads=1')
        }
        'bench-checks' {
            Invoke-Step @('test', '--release', '--locked', '--no-fail-fast', '-p', 'jodel-gpu', '--lib', '--', 'matmul_rates', '--ignored', '--nocapture', '--test-threads=1')
            Invoke-Step @('test', '--release', '--locked', '--no-fail-fast', '-p', 'jodel-gpu', '--test', 'main', '--', 'a_full_chunk_is_quick', '--ignored', '--nocapture', '--test-threads=1')
            Invoke-Step @('test', '--release', '--locked', '--no-fail-fast', '-p', 'jodel-playback', '--lib', '--', '--ignored', '--nocapture', '--test-threads=1')
            Invoke-Step @('test', '--release', '--locked', '--no-fail-fast', '-p', 'jodeldiplom', '--lib', '--', 'deciding_a_flight_over_a_dense_song_takes_under_two_milliseconds', '--ignored', '--nocapture', '--test-threads=1')
            Invoke-Step @('test', '--release', '--locked', '--no-fail-fast', '-p', 'jodeldiplom', '--test', 'gpu_fonts', '--', 'the_dough_keeps_its_budget', '--ignored', '--nocapture', '--test-threads=1')
        }
    }

    exit $failed
} finally {
    foreach ($entry in $savedEnv.GetEnumerator()) {
        if ($null -eq $entry.Value) {
            Remove-Item "Env:$($entry.Key)" -ErrorAction SilentlyContinue
        } else {
            Set-Item "Env:$($entry.Key)" $entry.Value
        }
    }
    Pop-Location
}
