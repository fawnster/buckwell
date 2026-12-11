<#
.SYNOPSIS
  Launch freshly compiled Basalt main (sm_120, qwen4exp, C102 verified) serving stock Qwen4-35B-A3B (NVFP4)
  tuned for ASUS ROG Zephyrus G16 (RTX 5070 Ti Laptop 12 GB + Core Ultra 9 285H + 32 GB RAM).
  Up to 524,288 (512K) context with C99 1-bit LM head proxy, C100 8-warp split-key DFlash2 attention,
  C101 NVFP4 RM32/RKS window GEMM, and C102 in-graph min-p check + WDDM 512K deadlock fix.
  Pass -MaxSpeed for peak throughput (+10-12%, FP32-accum QSA TC); both modes use lossy routing (--route-tail-skip 1) and relaxed min-p drafting, so output is not bit-exact.
#>
[CmdletBinding()]
param(
    [int]$Port = 8080,
    [int]$MaxContext = 524288,
    [ValidateSet('nvfp4', 'int8', 'k8v5', 'fp16')]
    [string]$Kv = 'nvfp4',
    [switch]$MaxSpeed,
    [switch]$HighContextHead,
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$ExtraArgs = @()
)

$ErrorActionPreference = 'Stop'

$root      = $PSScriptRoot
$srcEngine = Join-Path $root 'src'
$bin       = Join-Path $srcEngine 'bin\basalt.exe'
$venvDir   = Join-Path $root 'engine\basalt-v0.7.0-windows-x64\.venv'
$pyExe     = Join-Path $venvDir 'Scripts\python.exe'
$pack      = Join-Path $root 'models\Qwen4-35B-A3B-NVFP4.basalt'

# Fallback to v0.7.0 release binary if source build is absent
if (-not (Test-Path -LiteralPath $bin)) {
    $srcEngine = Join-Path $root 'engine\basalt-v0.7.0-windows-x64'
    $bin       = Join-Path $srcEngine 'bin\basalt.exe'
}
if (-not (Test-Path -LiteralPath $bin)) {
    throw "Basalt executable not found at: $bin"
}
if (-not (Test-Path -LiteralPath $pack)) {
    throw "Model pack not found at: $pack"
}

# Resolve CUDA 13 runtime DLLs (cudart64_13.dll, cublas64_13.dll) cleanly
$cudaBins = @(
    'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.4\bin\x64',
    'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.4\bin',
    'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.3\bin\x64',
    'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.0\bin\x64'
) | Where-Object { Test-Path -LiteralPath $_ }

Remove-Item Env:PYTHONHOME, Env:PYTHONPATH -ErrorAction SilentlyContinue
$env:PYTHONUTF8 = '1'
$pathParts = @((Join-Path $venvDir 'Scripts')) + $cudaBins + @($env:PATH)
$env:PATH = ($pathParts -join ';')

# Raise launcher process priority so basalt.exe and its CPU expert-pool workers inherit High priority
try {
    [System.Diagnostics.Process]::GetCurrentProcess().PriorityClass = [System.Diagnostics.ProcessPriorityClass]::High
} catch {
    # Non-fatal if restricted
}

$headHost = if ($HighContextHead) { 2 } else { 0 }
$expFlags = @(
    'hc_pf_next=1,head_pf=24,head_pf_vproxy=1,qsa_kv_after_q=1,gu_rows2=1,dense_quant=12,hc_nvfp4=1,df2_nvfp4=1'
    'df2_conv_fp8=1,df2_conv_nvfp4=0,df2_attn_wide=1,df2_head_vproxy=0,spec_row_slope_milli=50'
    'sh_tc=1,ple_dev=1,ple_side_ar=1,router_rb4=1,w8v_1bit=1,w8v_tmax=1,w8v_fast_argmax=1'
    'df2_vocab_cap=16384,df2_head_q4=1,df2_head_q4_db=1,df2_sel_vram=1,router_lf=0,relax_curve=0'
    'gdn_nvfp4=0,qsa_nvfp4=1,sh_nvfp4=1,sh_gate_fuse=1,router_fp8=1,router_fp8_sk4=1'
    'dm_tile_f16=5,dm_down_mode=7,dm_combine_skip=1,df2_overlap=1,hc_down_lf=1,dm_solo_stage=1'
    'dm_zero_skip=1,dm_zero_skip_perlayer=1,skip_batch_graphs_solo=1,cache_slots_cap=5020'
    'relax_noloop=1,relax_noloop_n=4,hc_1wave=0,hc_fused_1launch=1,hc_up_tma=1,hc_pf_wdown2=1,hc_pf_wup=2'
    'df2_attn_fused=3,df2_attn_ntl4_w8=1,df2_attn_ntl4_splits=16,df2_attn_fused_splits=5,df2_attn_splits=11'
    'df2_attn_ntl4=1,df2_attn_merge_2d=1,df2_mapped_out=1,wgemm_nvfp4_st3=1,mid_out_db=1,mid_out_force=1'
    'mid_rec_z=2,mid_rec_flags=1,mid_pad_smem=1,mid_db_red=1,mid_early_st=1,df2_conv_fuse=2'
    'dm_ring_fork=1,router_dm_fuse=1,router_dm_sk=2,qsa_merge_fuse=1,pool_umwait=2,host_umwait=1,pool_spin_us=0'
    'sfx_hybrid_joint_milli=100,sfx_hybrid_match=4,sfx_skip_match=8,sfx_skip_min_k=6,sfx_skip_rate_milli=800'
    'route_min_keep=3,route_edge_keep=4,route_edge_layers=5,route_win_mass_milli=250'
    'route_miss_max_w_milli=180,route_edge_miss_max_w_milli=0,q4_ubtree=0,q4_vram_bonus_milli=160'
    'q4_edge_vram_bonus_milli=0,q4_vram_tail_bonus_milli=300,q4_edge_vram_tail_bonus_milli=0'
    'relax_minp_milli=200,relax_minp_lo_milli=140,relax_ent_gap_tenth=18,relax_max_win=5'
    'route_topp_milli=860,route_hard_min=2,route_edge_hard_min=4,route_edge_topp_milli=0'
    "head_i8_host=$headHost"
)
if ($MaxSpeed) {
    $expFlags += 'w8v_keep=16,w8v_delta_tenth=32,qsa_nvfp4_tc=1,wgemm_nvfp4_rm32=2560,wgemm_rks_full=1'
} else {
    $expFlags += 'w8v_keep=24,w8v_delta_tenth=42,qsa_nvfp4_tc=0,wgemm_nvfp4_rm32=0,wgemm_rks_full=0'
}
$expArg = $expFlags -join ','

$basaltArgs = @(
    'serve'
    '--model', $pack
    '--python', $pyExe
    '--alias', 'qwen4-35b-a3b'
    '--host', '127.0.0.1'
    '--port', "$Port"
    '--gpu', '0'
    '--max-running', '1'              # Single-user mode: maximizes VRAM left for resident experts
    '--max-context', "$MaxContext"    # Default 524288 (512K); elastic KV only backs active cells
    # '--max-context', '262144'       # Optional 256K cap
    # '--max-context', '131072'       # Optional 128K cap
    # '--max-context', '65536'        # Optional 64K fallback
    '--kv', $Kv                       # Default nvfp4 (verified 508.8K filled ctx, 6/6 + 3/3 recall, 0 stalls); pass -Kv int8 for 8-bit KV
    '--vram-reserve-mib', '384'       # Zero WDDM paging with solo batch-graph skip (+35 expert slots)
    '--ram-reserve-mib', '2048'
    '--checkpoint-pool-mib', '256'    # Frees +758 MiB RAM vs default 4096 MiB so 100% of lendable slots stay pinned in RAM
    '--drafter', 'dflash2'            # DFlash 2 speculative drafting (NVFP4 + FP8 conv/sel + Q4 head + VRAM selector + 8-warp split-key attn)
    '--ple-row-cache', '2097152'      # 2M NVMe n-gram row cache (~180 MiB RAM); keeps 100% of lendable expert slots pinned in RAM
    '--adapt-every', '8'              # Balanced adaptation with zero-miss per-layer decay protection
    '--adapt-swaps', '128'
    '--adapt-decay', '0.70'
    '--pool-workers', '3'             # 3 P-core workers + 0us spin minimizes CPU power so Dynamic Boost keeps GPU in P0/P2 with zero P4 drops
    '--prefill', 'auto:8192'          # Keeps prefill scratch compact so 256K-512K elastic KV never overflows TMA buffers
    '--prefill-cpu-share', '0'        # Fastest prefill and avoids Windows WDDM cudaHostAlloc errors
    '--route-tail-skip', '1'          # Keeps edge layers at 4 experts & middle at 3 experts with gentle VRAM-hit preference and weak-miss skip
    '--suffix-draft', '15'            # Hybrid suffix drafting up to 15 tokens (matches >=4 tokens when DFlash2 confidence is low, skips DFlash2 on >=8-token matches)
    '--spec', '16'                    # Speculative window capacity up to 16 tokens for hybrid suffix bursts
    '--exp', $expArg
    # NOTE: --ple-io left at default ('direct', NVMe SSD streaming) so the ~11.5 GB n-gram table does not choke 32 GB RAM
    # '--vision', 'dynamic'           # Optional: uncomment to enable on-demand image input (no standing VRAM)
)

if ($ExtraArgs.Count -gt 0) {
    $basaltArgs += $ExtraArgs
}

Write-Host "Starting Basalt (Qwen4-35B-A3B NVFP4, ctx=$MaxContext, kv=$Kv, High priority) on http://127.0.0.1:$Port ..." -ForegroundColor Cyan
Write-Host "Command: $bin $($basaltArgs -join ' ')" -ForegroundColor DarkGray

# Raise basalt.exe (including child engine spawned by serve) to High priority once it starts
$prioJob = Start-Job -ScriptBlock {
    for ($i = 0; $i -lt 15; $i++) {
        Start-Sleep -Seconds 2
        Get-Process -Name basalt -ErrorAction SilentlyContinue | ForEach-Object {
            try { $_.PriorityClass = 'High' } catch {}
        }
    }
}

Push-Location $srcEngine
try {
    & $bin @basaltArgs
    if ($LASTEXITCODE -ne 0) {
        throw "Basalt exited with code $LASTEXITCODE."
    }
} finally {
    Stop-Job $prioJob -ErrorAction SilentlyContinue | Out-Null
    Remove-Job $prioJob -Force -ErrorAction SilentlyContinue | Out-Null
    Pop-Location
}
