param(
    [ValidateSet("smoke", "full_ortho_lora")]
    [string]$Suite = "smoke",
    [string]$ModelName = "roberta-base",
    [int]$Epochs = 10,
    [int]$BatchSize = 32,
    [int]$EvalBatchSize = 64,
    [int]$Seed = 0,
    [int[]]$Ranks = @(4, 8, 16, 32),
    [int]$SampleGuardSamplesPerTask = 32,
    [switch]$DryRun
)

$ErrorActionPreference = "Stop"
$Root = Resolve-Path (Join-Path $PSScriptRoot "..")
Set-Location $Root

$Python = Join-Path $env:USERPROFILE "Miniconda3\envs\llama\python.exe"
if (-not (Test-Path $Python)) {
    throw "Cannot find llama env Python at $Python"
}

$pythonCheck = & $Python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
Write-Host "llama env torch: $pythonCheck"

$cmd = @(
    "experiments\m1\run_ortho_lora_suite.py",
    "--suite", $Suite,
    "--model-name", $ModelName,
    "--epochs", "$Epochs",
    "--batch-size", "$BatchSize",
    "--eval-batch-size", "$EvalBatchSize",
    "--seed", "$Seed",
    "--ranks"
) + ($Ranks | ForEach-Object { "$_" }) + @(
    "--sampleguard-samples-per-task", "$SampleGuardSamplesPerTask"
)

if ($DryRun) {
    $cmd += "--dry-run"
}

Write-Host "$Python $($cmd -join ' ')"
& $Python @cmd
