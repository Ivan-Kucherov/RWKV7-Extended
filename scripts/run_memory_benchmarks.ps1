# =============================================================================
# Memory Benchmark Runner:
#   1. RWKV7-G1k-1.5B+Memory
#   2. Hybrid v0.1 (step_04303)+Memory
# =============================================================================
param(
    [string]$MemoryCkpt = "checkpoints\phase2_memory\phase2_memory_best.pt",
    [string]$AdapterCkpt = "checkpoints\phase2\phase2_adapter_step_04303 v0.1.pt",
    [switch]$OnlySimple,
    [switch]$OnlyAime
)

$Py = "H:\MainPythonInterpreter\Scripts\python.exe"

if (-not (Test-Path $MemoryCkpt)) {
    Write-Host "[!] Memory checkpoint not found: $MemoryCkpt" -ForegroundColor Yellow
    exit 1
}

if (-not $OnlyAime) {
    Write-Host "=== [1/2] Simple Test (AMC 8/10): RWKV7-G1k-1.5B+Memory & Hybrid v0.1 (step_04303)+Memory ===" -ForegroundColor Cyan
    & $Py tests\eval_simple_test.py `
        --adapter_ckpt $AdapterCkpt `
        --memory_ckpt $MemoryCkpt `
        --model_name "Hybrid v0.1 (step_04303)+Memory" `
        --enable_memory_bus `
        --run_rwkv_memory `
        --skip_baseline
}

if (-not $OnlySimple) {
    Write-Host "=== [2/2] AIME 2026 (30 tasks): RWKV7-G1k-1.5B+Memory & Hybrid v0.1 (step_04303)+Memory ===" -ForegroundColor Cyan
    & $Py tests\eval_aime_2026.py `
        --adapter_ckpt $AdapterCkpt `
        --memory_ckpt $MemoryCkpt `
        --model_name "Hybrid v0.1 (step_04303)+Memory" `
        --enable_memory_bus `
        --run_rwkv_memory `
        --skip_baseline
}
