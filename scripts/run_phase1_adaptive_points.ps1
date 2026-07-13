param([int]$Trials = 30, [switch]$Resume)
$ErrorActionPreference = 'Stop'
$repo = 'E:\LXH\Source\repos\SpatialSynchronization'
$python = Join-Path $repo '.venv\Scripts\python.exe'
$output = Join-Path $repo 'outputs\geometry_screening_phase1_adaptive_points_v2'
$logs = Join-Path $output 'launcher_logs'
New-Item -ItemType Directory -Force -Path $logs | Out-Null
$stamp = Get-Date -Format 'yyyyMMdd_HHmmss'
$stdout = Join-Path $logs "adaptive_$stamp.stdout.log"
$stderr = Join-Path $logs "adaptive_$stamp.stderr.log"
try {
  Set-Location -LiteralPath $repo
  $env:MPLBACKEND = 'Agg'; $env:PYTHONUNBUFFERED = '1'
  $config = Join-Path $repo 'configs\experiments\geometry_screening_phase1.yaml'
  @("time=$(Get-Date -Format o)", "git_sha=$(git rev-parse HEAD)", "config_sha256=$((Get-FileHash $config -Algorithm SHA256).Hash)", "python=$python", "python_version=$(& $python --version)", "command=$python -u -m spatial_sync.cli run-phase1 $config --mode equal_valid_points --trials $Trials --output-dir $output --resume") | Set-Content -Encoding utf8 (Join-Path $logs "adaptive_$stamp.metadata.log")
  & $python -u -m spatial_sync.cli run-phase1 $config --mode equal_valid_points --trials $Trials --output-dir $output --resume 1>> $stdout 2>> $stderr
  $code = $LASTEXITCODE
  "exit_code=$code time=$(Get-Date -Format o)" | Add-Content -Encoding utf8 $stdout
  exit $code
} catch { $_ | Out-String | Add-Content -Encoding utf8 $stderr; exit 1 } finally { "finished=$(Get-Date -Format o)" | Add-Content -Encoding utf8 $stdout }
