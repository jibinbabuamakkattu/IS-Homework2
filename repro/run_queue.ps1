# Runs one of two queues of experiments. Open two PowerShell 7 windows:
#   .\repro\run_queue.ps1 -Lane A
#   .\repro\run_queue.ps1 -Lane B
# -Part main (default): GraphSAGE and GCN.  -Part pooling: additional experiment.  -Part rgcn: RGCN.
# Progress is saved after every epoch, so running the same command again continues.
param(
    [Parameter(Mandatory)][ValidateSet("A", "B")][string]$Lane,
    [ValidateSet("main", "pooling", "rgcn")][string]$Part = "main",
    [int]$Epochs = 50
)

$root = Split-Path $PSScriptRoot -Parent
$py = Join-Path $root ".venv\Scripts\python.exe"
$log = Join-Path $root "logs\lane_$Lane.log"
$env:PYTHONUTF8 = "1"
$env:PYTHONUNBUFFERED = "1"
[Console]::OutputEncoding = [Text.Encoding]::UTF8

# each entry: model, target, graph pooling
$targets = @{ A = @("dsp", "lut"); B = @("ff", "cp") }
$queue = @()
if ($Part -eq "main") {
    foreach ($model in "sage", "gcn") {
        foreach ($name in $targets[$Lane]) { $queue += , @($model, $name, "sum") }
    }
}
if ($Part -eq "rgcn") {
    foreach ($name in $targets[$Lane]) { $queue += , @("rgcn", $name, "sum") }
}
if ($Part -eq "pooling") {
    # sum pooling is already covered by the main runs
    $name = @{ A = "dsp"; B = "cp" }[$Lane]
    foreach ($method in "mean", "max") { $queue += , @("sage", $name, $method) }
}

$number = 0
foreach ($run in $queue) {
    $model, $target, $pooling = $run
    $number++
    $title = "Lane $Lane, $Part run $number of $($queue.Count): $model $target, $pooling pooling"
    $Host.UI.RawUI.WindowTitle = $title
    "`n=== $title  ($(Get-Date -Format 'yyyy-MM-dd HH:mm'))" | Tee-Object -FilePath $log -Append
    & $py (Join-Path $PSScriptRoot "run_experiment.py") --model $model --graphs dfg --target $target `
        --out ../results --epochs $Epochs --pooling $pooling --threads 2 2>&1 | Tee-Object -FilePath $log -Append
    if ($LASTEXITCODE -ne 0) {
        "FAILED (exit code $LASTEXITCODE): $title" | Tee-Object -FilePath $log -Append
    }
}
"`nLane $Lane ($Part) finished  ($(Get-Date -Format 'yyyy-MM-dd HH:mm'))" | Tee-Object -FilePath $log -Append
