# Runs one of two queues of experiments. Open two PowerShell 7 windows:
#   .\repro\run_queue.ps1 -Lane A
#   .\repro\run_queue.ps1 -Lane B
# Progress is saved after every epoch, so running the same command again continues.
param(
    [Parameter(Mandatory)][ValidateSet("A", "B")][string]$Lane,
    [int]$Epochs = 50
)

$root = Split-Path $PSScriptRoot -Parent
$py = Join-Path $root ".venv\Scripts\python.exe"
$log = Join-Path $root "logs\lane_$Lane.log"
$env:PYTHONUTF8 = "1"
$env:PYTHONUNBUFFERED = "1"
[Console]::OutputEncoding = [Text.Encoding]::UTF8

# each entry: model, target, share of the training data
$queues = @{
    A = @(
        @("sage", "dsp", 1.0), @("sage", "lut", 1.0),   # GraphSAGE
        @("gcn", "dsp", 1.0), @("gcn", "lut", 1.0),     # GCN
        @("sage", "dsp", 0.5), @("sage", "dsp", 0.25),  # additional: less training data
        @("rgcn", "dsp", 1.0), @("rgcn", "lut", 1.0)    # RGCN last: can be stopped
    )
    B = @(
        @("sage", "ff", 1.0), @("sage", "cp", 1.0),
        @("gcn", "ff", 1.0), @("gcn", "cp", 1.0),
        @("sage", "cp", 0.5), @("sage", "cp", 0.25),
        @("rgcn", "ff", 1.0), @("rgcn", "cp", 1.0)
    )
}

$number = 0
foreach ($run in $queues[$Lane]) {
    $model, $target, $share = $run
    $number++
    $title = "Lane $Lane, run $number of $($queues[$Lane].Count): $model $target, $([int]($share * 100))% of training data"
    $Host.UI.RawUI.WindowTitle = $title
    "`n=== $title  ($(Get-Date -Format 'yyyy-MM-dd HH:mm'))" | Tee-Object -FilePath $log -Append
    & $py (Join-Path $PSScriptRoot "run_experiment.py") --model $model --graphs dfg --target $target `
        --out ../results --epochs $Epochs --train-fraction $share --threads 2 2>&1 | Tee-Object -FilePath $log -Append
    if ($LASTEXITCODE -ne 0) {
        "FAILED (exit code $LASTEXITCODE): $title" | Tee-Object -FilePath $log -Append
    }
}
"`nLane $Lane finished  ($(Get-Date -Format 'yyyy-MM-dd HH:mm'))" | Tee-Object -FilePath $log -Append
