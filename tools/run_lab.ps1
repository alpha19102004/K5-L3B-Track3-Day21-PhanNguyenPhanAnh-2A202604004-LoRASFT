param(
    [int]$Limit = 20,
    [int]$Batch = 4,
    [switch]$SkipTraining,
    [string]$Python = ''
)
$ErrorActionPreference = 'Stop'
$labRoot = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $labRoot
if (-not $Python) {
    if (Test-Path .runtime/python/python.exe) { $Python = Join-Path $labRoot '.runtime/python/python.exe' }
    elseif (Test-Path .venv/Scripts/python.exe) { $Python = Join-Path $labRoot '.venv/Scripts/python.exe' }
    else { $Python = (Get-Command python).Source }
}
if ($Limit -lt 1 -or $Limit -gt 60) { throw 'Limit must be between 1 and 60.' }
$env:PYTHONIOENCODING = 'utf-8'
$env:HF_HUB_CACHE = Join-Path $labRoot '.cache/huggingface/hub'
$env:TOKENIZERS_PARALLELISM = 'false'
$env:N21_GPU_LAYERS = '99'
$env:N21_LLAMA_BACKEND = 'vulkan'

function Invoke-LabPython {
    param([string[]]$Arguments)
    Write-Host "python $($Arguments -join ' ')"
    & $Python @Arguments
    if ($LASTEXITCODE -ne 0) { throw "Command failed with exit code $LASTEXITCODE" }
}

Invoke-LabPython @('-m', 'pytest', '-q', 'tests')
Invoke-LabPython @('tools/audit_data.py', '--tokenize')
Invoke-LabPython @('steps/1_mask_audit.py')
Invoke-LabPython @('steps/1_mask_audit.py', '--mode', 'everything')
if (-not $SkipTraining) {
    Invoke-LabPython @('steps/2_train.py', '--smoke', '--batch', '1')
    Invoke-LabPython @('steps/2_train.py', '--batch', '1')
}
Copy-Item -LiteralPath 'adapters/n21-lora/train_meta.json' -Destination 'results/train_meta.json'
Invoke-LabPython @('steps/3_compare.py', '--adapter', 'adapters/n21-lora', '--limit', "$Limit", '--batch', "$Batch", '--k', '3')
Invoke-LabPython @('steps/4_export.py', '--adapter', 'adapters/n21-lora', '--limit', "$Limit", '--batch', '4', '--k', '3')
Invoke-LabPython @('verify.py')
