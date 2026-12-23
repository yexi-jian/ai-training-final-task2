$ErrorActionPreference = 'Continue'
$py = 'E:\py\python.exe'
$root = Split-Path -Parent $PSScriptRoot
$env:PYTHONIOENCODING = 'utf-8'
$env:BASELINE_DIR = (Join-Path (Split-Path -Parent $root) '填空题一代模型及结果交付')
$baselineModel = Join-Path $env:BASELINE_DIR 'models\fill_baseline'
$res = Join-Path $root 'results'
Set-Location $root

# Wait for the main eval suite to finish (its last step writes this file).
$waited = 0
while (-not (Test-Path (Join-Path $res 'dev_ens_all4_plus_base.json'))) {
    Start-Sleep -Seconds 10
    $waited += 10
    if ($waited -ge 3600) { Write-Host 'wait timeout'; break }
}
Start-Sleep -Seconds 3

function New-SoupAndEval([string]$name, [string]$ref, [string[]]$cks) {
    $outDir = Join-Path $root "runs\$name"
    Write-Host "=== soup $name $(Get-Date -Format HH:mm:ss) ==="
    & $py (Join-Path $root 'src\make_soup.py') --reference $ref --checkpoints @cks --output $outDir 2>&1 | Select-Object -Last 5
    & $py (Join-Path $root 'src\eval_dev.py') --model-dir $outDir --output (Join-Path $res ("dev_" + $name + ".json")) --label $name 2>&1 | Select-Object -Last 25
}

$f1 = Join-Path $root 'runs\frombase_orig_lr5e5_s42'
$s7 = Join-Path $root 'runs\fb_s7'
$s123 = Join-Path $root 'runs\fb_s123'
$reg = Join-Path $root 'runs\fb_reg'

New-SoupAndEval 'soup_base_f1' $baselineModel @($baselineModel, $f1)
New-SoupAndEval 'soup_base_f1_s7' $baselineModel @($baselineModel, $f1, $s7)
New-SoupAndEval 'soup_base_f1_s7_reg' $baselineModel @($baselineModel, $f1, $s7, $reg)
New-SoupAndEval 'soup_base_f1_s7_s123_reg' $baselineModel @($baselineModel, $f1, $s7, $s123, $reg)
Write-Host "=== extra soups done $(Get-Date -Format HH:mm:ss) ==="
