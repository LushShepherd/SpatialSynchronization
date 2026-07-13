param([int]$Trials = 30, [switch]$Resume, [switch]$ExpandKeyConditions)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
$out = Join-Path $root 'outputs\points_per_target_sensitivity'
$args = @('-m', 'spatial_sync.cli', 'run-points-per-target', 'configs\experiments\points_per_target_sensitivity.yaml', '--output-dir', $out, '--trials', $Trials)
if ($Resume) { $args += '--resume' }
if ($ExpandKeyConditions) { $args += '--expand-key-conditions' }
& uv run python @args
