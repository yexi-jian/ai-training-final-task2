$ErrorActionPreference = 'Continue'
$py = 'E:\py\python.exe'
$root = Split-Path -Parent $PSScriptRoot
$base = Join-Path $root 'models\pretrained\mt5-base-zh'
$env:PYTHONIOENCODING = 'utf-8'
Set-Location $root

$waited = 0
while (-not (Test-Path (Join-Path $root 'runs\frombase_orig_lr5e5_s42\training_config.json'))) {
    Start-Sleep -Seconds 5
    $waited += 5
    if ($waited -ge 900) { Write-Host 'wait timeout'; break }
}
Write-Host "=== $(Get-Date -Format HH:mm:ss) F1 finished, starting variants ==="

$runs = @(
    @{ name = 'fb_s7';   args = @('--lr', '5e-5', '--dropout', '0.1', '--seed', '7',   '--epochs', '8', '--save-every-epoch', '--save-from-epoch', '4') },
    @{ name = 'fb_s123'; args = @('--lr', '5e-5', '--dropout', '0.1', '--seed', '123', '--epochs', '8') },
    @{ name = 'fb_reg';  args = @('--lr', '3e-5', '--dropout', '0.2', '--label-smoothing', '0.1', '--seed', '42', '--epochs', '8', '--save-every-epoch', '--save-from-epoch', '5') }
)

foreach ($r in $runs) {
    $out = Join-Path $root "runs\$($r.name)"
    $log = Join-Path $root "runs\$($r.name).log"
    $cmd = @((Join-Path $root 'src\train_improved.py'), '--init-model-dir', $base, '--output-dir', $out,
             '--batch-size', '2', '--grad-accum', '1', '--optimizer', 'adafactor',
             '--gradient-checkpointing', '--run-name', $r.name) + $r.args
    Write-Host "=== $(Get-Date -Format HH:mm:ss) start $($r.name) ==="
    & $py @cmd 2>&1 | Tee-Object -FilePath $log | Out-Null
    Write-Host "=== $(Get-Date -Format HH:mm:ss) done $($r.name) exit=$LASTEXITCODE ==="
}
Write-Host "=== $(Get-Date -Format HH:mm:ss) all variants finished ==="
