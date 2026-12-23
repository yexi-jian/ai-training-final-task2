$ErrorActionPreference = 'Continue'
$py = 'E:\py\python.exe'
$root = Split-Path -Parent $PSScriptRoot
$env:PYTHONIOENCODING = 'utf-8'
Set-Location $root

$waited = 0
while (-not (Test-Path (Join-Path $root 'runs\fb_reg\training_config.json'))) {
    Start-Sleep -Seconds 5
    $waited += 5
    if ($waited -ge 2400) { Write-Host 'wait timeout'; break }
}
Write-Host "=== $(Get-Date -Format HH:mm:ss) variants finished, starting plain ==="
$base = Join-Path $root 'models\pretrained\mt5-base-zh'

& $py (Join-Path $root 'src\train_improved.py') `
    --init-model-dir $base `
    --train-file (Join-Path $root 'data\plain\fill_train_plain.jsonl') `
    --dev-file (Join-Path $root 'data\plain\fill_dev_plain.jsonl') `
    --output-dir (Join-Path $root 'runs\plain_lr5e5_s42') `
    --lr 5e-5 --dropout 0.1 --seed 42 --epochs 8 --early-stop-patience 3 `
    --batch-size 2 --grad-accum 1 --optimizer adafactor --gradient-checkpointing `
    --parse-mode plain --run-name plain_lr5e5_s42 `
    2>&1 | Tee-Object -FilePath (Join-Path $root 'runs\plain_lr5e5_s42.log') | Out-Null
Write-Host "=== $(Get-Date -Format HH:mm:ss) done plain exit=$LASTEXITCODE ==="

& $py (Join-Path $root 'src\train_improved.py') `
    --init-model-dir $base `
    --train-file (Join-Path $root 'data\synth\fill_train_synth.jsonl') `
    --dev-file (Join-Path $root 'data\processed\fill_dev.jsonl') `
    --output-dir (Join-Path $root 'runs\synth_lr5e5_s42') `
    --lr 5e-5 --dropout 0.1 --seed 42 --epochs 6 --early-stop-patience 3 `
    --batch-size 2 --grad-accum 1 --optimizer adafactor --gradient-checkpointing `
    --parse-mode json --run-name synth_lr5e5_s42 `
    2>&1 | Tee-Object -FilePath (Join-Path $root 'runs\synth_lr5e5_s42.log') | Out-Null
Write-Host "=== $(Get-Date -Format HH:mm:ss) done synth exit=$LASTEXITCODE ==="
