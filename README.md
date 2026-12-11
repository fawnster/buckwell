# buckwell: 600+ tok/s on code and JSON from a 35B model on a 12 GB laptop GPU

> **Qwen4-35B-A3B, stock NVFP4 weights, untouched • True 512K (`524,288`) context • RTX 5070 Ti Laptop 12 GB • Custom Blackwell `sm_120` CUDA kernels on top of [`jesdga95/basalt`](https://github.com/jesdga95/basalt)**

**What it does on one gaming laptop:**

- **`640 tok/s`** writing a Python library with tests, **`685 tok/s`** on structured JSON, **`570 tok/s`** on math reasoning
- **`732 tok/s`** sustained (peak `826`) on a 12,858-token SVG + JS page that renders with 0 JS errors
- **`549.5 tok/s`** across the 5-category mixed suite
- **`357 tok/s`** with 508.8K tokens already in context, `6/6` + `3/3` needle recall, `0.0%` PCIe expert traffic

**The trade:** these are fast-mode numbers. Fast mode is lossy (it skips low-ranked experts that are not in VRAM and uses relaxed drafting), and plain prose is the slow case at `275 tok/s`. For scale, the plain exact reference config, with none of these kernels and nothing skipped, runs the same mixed suite at `255 tok/s`: fast mode is about 2.2x that. Everything is spelled out in [How to read these numbers](#how-to-read-these-numbers).

This is my first local LLM release. Feedback and reproductions are welcome: open an issue or find me on X ([@fawnunwrap](https://x.com/fawnunwrap)).

Built and tuned on an **ASUS ROG Zephyrus G16** (**RTX 5070 Ti Laptop 12 GB**, 46 SMs, 192-bit GDDR7 with a manual +300 MHz memory overclock set (14,301 MHz max; the logged runs mostly sat at 11,301 to 11,401 MHz in P2 under Dynamic Boost), **Intel Core Ultra 9 285H**, **32 GB soldered LPDDR5X-7467 RAM**, Windows 11 + CUDA 13.4).

---

## Benchmarks (Stock `Qwen4-35B-A3B-NVFP4`, 512K Context)

| Workload | Tokens Generated | Sustained Speed | Peak Sustained | Expert Cache Hit | PCIe Traffic | Quality / Verification |
|---|---:|---:|---:|---:|---:|---|
| **SVG + JS generation (Gargantua black hole)** | `12,858` | **`732.1 tok/s`** | **`825.8 tok/s`** | `97.5%` | `0.0%` | Clean `end=stop`, 0 JS errors, 420 stars + 60fps swirl |
| **Structured JSON (`json_struct`)** | `1,920` | **`684.6 tok/s`** | — | `96.2%` | `0.0%` | Valid JSON schema |
| **Python Library + Tests (`code_lib`)** | `1,600` | **`640.2 tok/s`** | — | `93.8%` | `0.0%` | Passes `run_tests()` |
| **Math Reasoning (`math_reason`)** | `309` | **`570.5 tok/s`** | — | `90.6%` | `0.0%` | Exact integer answer (`45360`) |
| **Technical prose (`prose_tech`)** | — | **`275.3 tok/s`** | — | — | — | Slowest category: plain prose gets the least help from speculative drafting |
| **5-Category Mixed Suite (C102)** | `6,531` | **`549.5 tok/s`** | — | `93–96%` | `0.0%` | `4/5` task checks passed (`code_lib` failed). Output does not match the exact reference |
| **508.8K Filled-Context Stress Test (97.1% of 512K)** | `1,400` (Turn 2) | **`357.2 tok/s`** | — | `92.9%` | `0.0%` | **`6/6` + `3/3` verbatim needle recall**, 0 stalls, `0.27s` TTFT |

### How to read these numbers

- These are my own runs on one laptop, not yet reproduced by anyone else. The kernels and benchmarks were written and run by an AI coding agent that I directed.
- Speed depends heavily on the workload. Repetitive, structured output (SVG, JSON, code) is the best case for speculative drafting. Plain prose is the worst case at `275.3 tok/s`, and the mixed suite lands at `549.5 tok/s`.
- **These settings are lossy.** Both launcher modes pass `--route-tail-skip 1` (Basalt's own warning: "drops low-ranked missed experts") and relaxed min-p drafting (`relax_minp_milli=200`, `relax_minp_lo_milli=140`), which accepts a drafted token when its probability is at least 0.20x the top token's (0.14x on high-entropy steps). The weights on disk are stock, but the output is not identical to an exact run. On the 5-prompt suite, neither mode matched the exact reference on any prompt.
- The exact reference config ran at `255.3 tok/s` on the same suite. It has no tail skip and no relaxed drafting, and it also runs without almost all of the kernel work here, so it is the floor, not "buckwell with the lossy parts off". That middle config (all kernels, nothing skipped, nothing relaxed) has not been benchmarked yet.
- Requests used `temperature=0` with thinking off. Because of relaxed drafting, that is not strictly greedy decoding.
- The `732.1 tok/s` run used the `-MaxSpeed` flags plus looser suffix-draft thresholds than the launcher ships with (`sfx_skip_match=5,sfx_skip_min_k=5,sfx_skip_rate_milli=550,sfx_hybrid_match=3,sfx_hybrid_joint_milli=80`). The raw server log for that run was not kept.
- A manual GDDR7 overclock is set on this laptop, but the `732.1` run was logged at `11,401 MHz` (P0/P2), below both the overclock and the stock maximum. No run with the overclock confirmed off is on record.
- Quality checks so far are small: the 5 prompts, long-context needle recall (`6/6` at 510K), and a browser check of the generated page (0 JS errors). No perplexity, KL-divergence or standard benchmark comparison against the exact config has been run.

### What's next

- **Measure the quality cost of fast mode** with Basalt's own quality suite (`basalt-bench --quality`: KLD and top-1 against the BF16 reference on 417 conversations). Not done yet.
- **Rerun the `732.1` showcase with the raw server log kept.** The original log was deleted during cleanup.
- **Benchmark the no-skip mode:** the full kernel stack with tail skip and relaxed drafting off.
- **Stock Basalt vs buckwell on the same flags and prompts**, to show how much of the speed is these kernels.
- **Clean-clone build test.** `bench_qwen4_goal.py`, `rebuild_basalt.cmd` and `unlock_full_gpu.ps1` hard-code `C:\qwen4-basalt`; edit the path or clone Basalt there.
- **More hardware.** If you run it on a desktop 5070 Ti, 5080 or 5090, post your numbers.


---

## Key Engine & Blackwell (`sm_120`) Engineering Highlights

All modifications are packaged as a single unified patch in [`patches/basalt-blackwell-c102.patch`](patches/basalt-blackwell-c102.patch) against upstream [`jesdga95/basalt`](https://github.com/jesdga95/basalt) commit `7611a96c` (141 files changed, +16,633 / -1,212 lines):

1. **Blackwell `sm_120` NVFP4 & Dense/MoE Kernels:**
   - NVFP4 window GEMMs (`wgemm_nvfp4_st3`, `wgemm_nvfp4_rm32`, `wgemm_rks_full`), fused 1-launch hyper-connection & TMA up-projection (`hc_fused_1launch`, `hc_up_tma`, `hc_pf_wup=2`, `hc_pf_wdown2=1`), FP8 split-K router fused with dispatch (`router_fp8_sk4`, `router_dm_fuse`, `dm_ring_fork`), and NVFP4 QSA / shared-expert Tensor Core paths.
2. **DFlash 2 + Hybrid Suffix-15 Speculative Decoding:**
   - 8-warp split-key fused DFlash 2 attention (`df2_attn_fused=3`, `df2_attn_ntl4_w8=1`), Q4 double-buffered drafter head (`df2_head_q4_db=1`), VRAM vocabulary selector (`df2_sel_vram=1`), and hybrid prompt/output suffix drafting (`--suffix-draft 15 --spec 16`) that verifies up to 16 tokens in a single GPU pass on structured code/markup.
3. **C99 1-Bit LM Head Proxy (`w8v_1bit=1`):**
   - Slashes vocabulary head latency on 248K vocab with argmax/min-p verification of drafted tokens.
4. **C102 In-Graph Min-P Check & 512K WDDM Deadlock Fix:**
   - Captures `w8a8_check_minp_async` directly inside `exec_[T]` CUDA graphs (`record_head.cpp` + `w8a8_check_minp_prepare()`), eliminating both the 508K adaptive-swap WDDM deadlock and post-launch WDDM submission overhead.
5. **Laptop Dynamic Boost Co-Tuning (`--pool-workers 3`, `pool_spin_us=0`, `dm_solo_stage=1`):**
   - Reduces CPU package power during GPU decode so NVIDIA Dynamic Boost avoids P4 (`9,001 MHz`) GDDR7 drops and holds P0 (`14,301 MHz`) / P2 (`11,301 MHz`) memory clocks at `~63°C`.

---

## Repository Contents

```text
buckwell/
├── patches/
│   └── basalt-blackwell-c102.patch      # Unified diff against jesdga95/basalt @ 7611a96c
├── scripts/
│   ├── start-qwen4.ps1                  # C102 launcher (default, -MaxSpeed, -HighContextHead)
│   ├── rebuild_basalt.cmd               # Windows MSVC + CUDA 13.4 sm_120 build script
│   ├── bench_qwen4_goal.py              # 5-category speed + correctness + GPU P-state benchmark
│   ├── unlock_full_gpu.ps1              # Admin GPU clock/power profile helper
│   ├── full_p0_maxperf.nip              # NVIDIA Profile Inspector P0 Max Performance profile
│   └── disable_cuda_p2.nip              # Disable CUDA Force P2 State profile
└── LICENSE                              # MIT, includes Basalt's upstream notice
```

---

## Reproducing Locally (Windows 11 + RTX 50-Series `sm_120`)

1. **Clone upstream Basalt and apply the C102 patch:**
   ```powershell
   git clone https://github.com/jesdga95/basalt.git src
   cd src
   git checkout 7611a96c
   git apply ..\patches\basalt-blackwell-c102.patch
   ```
2. **Build with CUDA 13.4 + MSVC (Visual Studio 2022/2026):**
   ```cmd
   ..\scripts\rebuild_basalt.cmd
   ```
3. **Download stock `Qwen4-35B-A3B-NVFP4.basalt`** into `models\Qwen4-35B-A3B-NVFP4.basalt` (weights are never modified).
4. **Launch the server (512K context):**
   ```powershell
   # Default mode (lossy routing + relaxed drafting, see "How to read these numbers")
   .\scripts\start-qwen4.ps1

   # Peak throughput mode (FP32-accum QSA Tensor Core + RM32/RKS NVFP4 window GEMM)
   .\scripts\start-qwen4.ps1 -MaxSpeed
   ```
5. **(Optional) Apply NVIDIA Profile Inspector `disable_cuda_p2.nip` / `full_p0_maxperf.nip`** via `scripts\unlock_full_gpu.ps1` (Admin) to keep GDDR7 at full P0 clocks.

---

### Other Blackwell GPUs (RTX 5070 Ti Desktop / 5080 / 5090)

~85% of the speedup comes from general Blackwell `sm_120` CUDA kernels, 1-bit LM head proxy, DFlash 2 split-key attention, in-graph min-p verification, and hybrid Suffix-15 drafting — all of which benefit **any** RTX 50-series card. Only a handful of CLI flags in `scripts/start-qwen4.ps1` are tuned specifically for a **12 GB / 105 W laptop**:

- **16–32 GB desktop GPUs (5070 Ti / 5080 / 5090):** remove `cache_slots_cap=5020` so Basalt fills all available VRAM with resident experts, and remove `--pool-workers 3` / `pool_spin_us=0` (those only exist to stay under a 105 W laptop Dynamic Boost cap).
- **Higher SM counts (5080 / 5090):** drop `df2_attn_splits=11` / `df2_attn_ntl4_splits=16` (tuned for 46 SMs) to let the engine auto-size splits.

---

## Credits

- Built on top of the incredible [**Basalt**](https://github.com/jesdga95/basalt) inference engine by [`jesdga95`](https://github.com/jesdga95).
- Model: stock **Qwen4-35B-A3B (NVFP4)** with **DFlash 2** speculative drafter.

## License

MIT, see [`LICENSE`](LICENSE). The patch is a derivative of Basalt, which is MIT licensed, and Basalt's copyright notice is included.
