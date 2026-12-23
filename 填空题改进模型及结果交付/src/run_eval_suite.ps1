$ErrorActionPreference = 'Continue'
$py = 'E:\py\python.exe'
$root = Split-Path -Parent $PSScriptRoot
$env:PYTHONIOENCODING = 'utf-8'
Set-Location $root
$baselineModel = $env:BASELINE_DIR
$baselineDevPred = Join-Path $baselineModel 'results\fill_dev_predictions.jsonl'

$waited = 0
while (-not (Test-Path (Join-Path $root 'runs\synth_lr5e5_s42\training_config.json'))) {
    Start-Sleep -Seconds 10
    $waited += 10
    if ($waited -ge 3600) { Write-Host 'wait timeout'; break }
}
Start-Sleep -Seconds 5

$res = Join-Path $root 'results'
New-Item -ItemType Directory -Force -Path $res | Out-Null

function Run-Eval([string]$name, [string]$modelDir, [string]$mode = 'json', [string]$dataFile = '', [string]$outName = '') {
    if (-not (Test-Path $modelDir)) { Write-Host "skip $name (missing $modelDir)"; return }
    $out = Join-Path $res ("dev_" + $(if ($outName) { $outName } else { $name }) + ".json")
    $script = if ($mode -eq 'plain') { Join-Path $root 'src\eval_plain.py' } else { Join-Path $root 'src\eval_dev.py' }
    $cmd = @($script, '--model-dir', $modelDir, '--output', $out, '--label', $name)
    if ($dataFile) { $cmd += @('--data-file', $dataFile) }
    Write-Host "=== eval $name ($mode) $(Get-Date -Format HH:mm:ss) ==="
    & $py @cmd 2>&1 | Select-Object -Last 60
}

$runs = @{
    baseline = $baselineModel
    frombase_orig = (Join-Path $root 'runs\frombase_orig_lr5e5_s42')
    fb_s7 = (Join-Path $root 'runs\fb_s7')
    fb_s123 = (Join-Path $root 'runs\fb_s123')
    fb_reg = (Join-Path $root 'runs\fb_reg')
    plain = (Join-Path $root 'runs\plain_lr5e5_s42')
    synth = (Join-Path $root 'runs\synth_lr5e5_s42')
}

# 1) dev + synth-dev of all best checkpoints
Run-Eval 'baseline' $baselineModel 'json' '' 'baseline'
foreach ($n in @('frombase_orig','fb_s7','fb_s123','fb_reg','synth')) {
    Run-Eval $n $runs[$n] 'json' '' $n
}
Run-Eval 'plain' $runs['plain'] 'plain' '' 'plain'

$synthDev = Join-Path $root 'data\synth\fill_dev_synth.jsonl'
foreach ($n in @('baseline','frombase_orig','fb_s7','fb_s123','fb_reg','synth')) {
    $mode = if ($n -eq 'plain') { 'plain' } else { 'json' }
    Run-Eval $n $runs[$n] $mode $synthDev ("synthdev_" + $n)
}

# 2) model soup of same-init runs
function New-SoupAndEval([string]$name, [string]$ref, [string[]]$cks) {
    $outDir = Join-Path $root "runs\$name"
    Write-Host "=== soup $name $(Get-Date -Format HH:mm:ss) ==="
    & $py (Join-Path $root 'src\make_soup.py') --reference $ref --checkpoints @cks --output $outDir 2>&1 | Select-Object -Last 5
    Run-Eval $name $outDir 'json' '' $name
    Run-Eval $name $outDir 'json' $synthDev ("synthdev_" + $name)
}
New-SoupAndEval 'soup_f1_s7' $runs['frombase_orig'] @($runs['frombase_orig'], $runs['fb_s7'])
New-SoupAndEval 'soup_f1_s7_s123' $runs['frombase_orig'] @($runs['frombase_orig'], $runs['fb_s7'], $runs['fb_s123'])
New-SoupAndEval 'soup_f1_s7_reg' $runs['frombase_orig'] @($runs['frombase_orig'], $runs['fb_s7'], $runs['fb_reg'])
New-SoupAndEval 'soup_all4' $runs['frombase_orig'] @($runs['frombase_orig'], $runs['fb_s7'], $runs['fb_s123'], $runs['fb_reg'])

# 3) prediction-level ensembles
function Run-Ensemble([string]$name, [string[]]$files) {
    $out = Join-Path $res ("dev_" + $name + ".json")
    Write-Host "=== ensemble $name $(Get-Date -Format HH:mm:ss) ==="
    & $py (Join-Path $root 'src\ensemble_eval.py') --data-file (Join-Path $root 'data\processed\fill_dev.jsonl') --pred-files @files --output $out 2>&1 | Select-Object -Last 30
}
Run-Ensemble 'ens_f1_s7' @((Join-Path $runs['frombase_orig'] 'dev_predictions.jsonl'), (Join-Path $runs['fb_s7'] 'dev_predictions.jsonl'))
Run-Ensemble 'ens_f1_s7_s123' @((Join-Path $runs['frombase_orig'] 'dev_predictions.jsonl'), (Join-Path $runs['fb_s7'] 'dev_predictions.jsonl'), (Join-Path $runs['fb_s123'] 'dev_predictions.jsonl'))
Run-Ensemble 'ens_all4' @((Join-Path $runs['frombase_orig'] 'dev_predictions.jsonl'), (Join-Path $runs['fb_s7'] 'dev_predictions.jsonl'), (Join-Path $runs['fb_s123'] 'dev_predictions.jsonl'), (Join-Path $runs['fb_reg'] 'dev_predictions.jsonl'))
Run-Ensemble 'ens_all4_plus_base' @((Join-Path $runs['frombase_orig'] 'dev_predictions.jsonl'), (Join-Path $runs['fb_s7'] 'dev_predictions.jsonl'), (Join-Path $runs['fb_s123'] 'dev_predictions.jsonl'), (Join-Path $runs['fb_reg'] 'dev_predictions.jsonl'), $baselineDevPred)

Write-Host "=== eval suite done $(Get-Date -Format HH:mm:ss) ==="
