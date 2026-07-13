param([int]$Trials = 30, [switch]$Resume)
$ErrorActionPreference = 'Stop'
$repo = 'E:\LXH\Source\repos\SpatialSynchronization'
$python = Join-Path $repo '.venv\Scripts\python.exe'
$output = Join-Path $repo 'outputs\geometry_screening_phase1_standard'
$logDir = Join-Path $output 'launcher_logs'
New-Item -ItemType Directory -Force -Path $logDir | Out-Null
$stamp = Get-Date -Format 'yyyyMMdd_HHmmss'
$stdout = Join-Path $logDir "phase1_$stamp.stdout.log"
$stderr = Join-Path $logDir "phase1_$stamp.stderr.log"
try {
  Set-Location -LiteralPath $repo
  $env:MPLBACKEND = 'Agg'; $env:PYTHONUNBUFFERED = '1'
  @("time=$(Get-Date -Format o)", "user=$env:USERNAME", "cwd=$(Get-Location)", "python=$python", "python_version=$(& $python --version)", "git_sha=$(git rev-parse HEAD)", "MPLBACKEND=$env:MPLBACKEND", "command=$python -u -m spatial_sync.cli run-phase1 configs/experiments/geometry_screening_phase1.yaml --trials $Trials --output-dir $output --resume") | Set-Content -Encoding utf8 (Join-Path $logDir "phase1_$stamp.metadata.log")
  & $python -u -m spatial_sync.cli run-phase1 configs/experiments/geometry_screening_phase1.yaml --trials $Trials --output-dir $output --resume 1>> $stdout 2>> $stderr
  $exit = $LASTEXITCODE
  "exit_code=$exit time=$(Get-Date -Format o)" | Add-Content -Encoding utf8 $stdout
  exit $exit
} catch { $_ | Out-String | Add-Content -Encoding utf8 $stderr; exit 1 } finally { "finished=$(Get-Date -Format o)" | Add-Content -Encoding utf8 $stdout }
