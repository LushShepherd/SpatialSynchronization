param([switch]$Resume, [switch]$ExpandKeyConditions, [int]$Trials = 30)
$ErrorActionPreference = 'Stop'
# Python may legitimately emit Matplotlib/font warnings on stderr; do not turn
# those warnings into a PowerShell terminating error when its exit code is zero.
if (Get-Variable -Name PSNativeCommandUseErrorActionPreference -ErrorAction SilentlyContinue) { $PSNativeCommandUseErrorActionPreference = $false }
$root = 'E:\LXH\Source\repos\SpatialSynchronization'
$out = Join-Path $root 'outputs\point_count_sensitivity_low_range'
Set-Location -LiteralPath $root
$null = New-Item -ItemType Directory -Force -Path $out
$env:PYTHONUNBUFFERED = '1'; $env:MPLBACKEND = 'Agg'
$sha = git rev-parse HEAD
$hash = (Get-FileHash 'configs\experiments\point_count_sensitivity_low_range.yaml' -Algorithm SHA256).Hash
"git_sha=$sha`nconfig_sha256=$hash`ncommand=run-point-count" | Set-Content -LiteralPath (Join-Path $out 'launch_metadata.txt') -Encoding UTF8
try {
  $args = @('-m', 'spatial_sync.cli', 'run-point-count', 'configs\experiments\point_count_sensitivity_low_range.yaml', '--output-dir', $out, '--trials', $Trials)
  if ($Resume) { $args += '--resume' }
  if ($ExpandKeyConditions) { $args += '--expand-key-conditions' }
  $stdout = Join-Path $out 'run.log'
  $stderr = Join-Path $out 'run.stderr.log'
  $process = Start-Process -FilePath '.\.venv\Scripts\python.exe' -ArgumentList $args -Wait -PassThru -NoNewWindow -RedirectStandardOutput $stdout -RedirectStandardError $stderr
  $process.ExitCode | Set-Content -LiteralPath (Join-Path $out 'exit_code.txt')
  exit $process.ExitCode
} catch { $_ | Out-File (Join-Path $out 'fatal_error.log'); throw }
