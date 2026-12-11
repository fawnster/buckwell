import ast, json, math, os, re, subprocess, sys, threading, time, urllib.request
from pathlib import Path

ROOT = Path(r"C:\qwen4-basalt")
BIN = ROOT / "src" / "bin" / "basalt.exe"
VENV_PY = ROOT / "engine" / "basalt-v0.7.0-windows-x64" / ".venv" / "Scripts" / "python.exe"
PACK = ROOT / "models" / "Qwen4-35B-A3B-NVFP4.basalt"
URL = "http://127.0.0.1:8080/v1/chat/completions"
MODELS_URL = "http://127.0.0.1:8080/v1/models"
REF_FILE = ROOT / "qwen4_exact_ref.json"

PROMPTS = [
    (
        "code_lib",
        "Write a clean, concise Python module implementing RingBuffer, LRUCache, and MinHeap classes "
        "plus an assert-based `run_tests()` function testing edge cases. Keep it under 120 lines. "
        "Output ONLY valid Python code inside ```python ... ```.",
        1600,
    ),
    (
        "code_svg",
        "Write a single self-contained HTML file with inline SVG and CSS/JS 60fps animation showing "
        "a white pelican riding a bicycle along a sunny coastal boardwalk with spinning spoked wheels, pedaling legs, "
        "and drifting clouds. Keep it concise (~90 lines). Output ONLY valid HTML ending with </html>.",
        2600,
    ),
    (
        "json_struct",
        "Output ONLY a valid JSON array of 16 objects representing GPU kernel benchmark entries, each with exact keys: "
        "id (1..16), kernel_name, dtype ('nvfp4'|'fp16'|'int8'), m, n, k, latency_us, tflops, bandwidth_gbs, status ('pass').",
        2200,
    ),
    (
        "math_reason",
        "Solve concisely step by step and end with `ANSWER: <integer>` on the last line:\n"
        "A train leaves City A at 08:00 traveling east at 84 km/h. Another train leaves City B (444 km east of A) "
        "at 09:00 traveling west at 96 km/h. When they meet, how many total minutes from 08:00 have elapsed, "
        "and what is the product of that minute count and the distance in km from City A where they meet?",
        800,
    ),
    (
        "prose_tech",
        "Write a clear, technical 350-word explanation of how CUDA Graphs, Programmatic Dependent Launch (PDL), "
        "and warp-specialized grouped NVFP4 GEMMs reduce launch overhead and improve L2 cache reuse during speculative MoE decoding on Blackwell GPUs.",
        800,
    ),
]

def check_task(name, text):
    if name == "code_lib":
        m = re.search(r"```(?:python)?\s*(.*?)```", text, re.DOTALL | re.IGNORECASE)
        code = m.group(1) if m else text
        try:
            ast.parse(code)
            ns = {}
            exec(compile(code, "<test>", "exec"), ns)
            if "run_tests" in ns:
                ns["run_tests"]()
            return 1.0
        except Exception as e:
            print(f"    [code_lib err] {e}", flush=True)
            return 0.0
    elif name == "code_svg":
        lo = text.lower()
        ok = ("<svg" in lo) and ("requestanimationframe" in lo or "@keyframes" in lo) and ("</svg>" in lo)
        return 1.0 if ok else 0.0
    elif name == "json_struct":
        m = re.search(r"```(?:json)?\s*(.*?)```", text, re.DOTALL | re.IGNORECASE)
        raw = m.group(1).strip() if m else text.strip()
        try:
            arr = json.loads(raw)
            if isinstance(arr, list) and len(arr) >= 15 and all(isinstance(x, dict) and "kernel_name" in x for x in arr):
                return 1.0
        except Exception as e:
            print(f"    [json err] {e}", flush=True)
        return 0.0
    elif name == "math_reason":
        # 84 km in 08:00-09:00 -> 360 km left, combined 180 km/h -> 2h -> 180 min total, dist = 84*3 = 252 km, 180*252 = 45360
        return 1.0 if ("45360" in text or "45,360" in text) else 0.0
    elif name == "prose_tech":
        words = len(text.split())
        lo = text.lower()
        ok = words >= 180 and ("cuda" in lo) and ("pdl" in lo or "programmatic" in lo) and ("nvfp4" in lo or "fp4" in lo)
        return 1.0 if ok else 0.0
    return 1.0

def wait_server(timeout=180):
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < timeout:
        try:
            with urllib.request.urlopen(MODELS_URL, timeout=2) as r:
                if r.status == 200:
                    return True
        except Exception:
            time.sleep(0.5)
    return False

def run_stream(prompt, max_tokens=600, logprobs=False, temp=0.0):
    payload = {
        "model": "qwen4-35b-a3b",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temp,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": False},
        "reasoning_effort": "none",
    }
    if temp > 0.0:
        payload["top_p"] = 0.95
        payload["top_k"] = 20
    if logprobs:
        payload["logprobs"] = True
    req = urllib.request.Request(URL, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    first = None
    chunks = 0
    txt = []
    lps = []
    usage = None
    with urllib.request.urlopen(req, timeout=300) as resp:
        for raw in resp:
            line = raw.decode("utf-8", "ignore").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            obj = json.loads(data)
            if obj.get("usage"):
                usage = obj["usage"]
            ch = obj.get("choices") or []
            if not ch:
                continue
            d = ch[0].get("delta") or {}
            c = d.get("content") or ""
            if c:
                if first is None:
                    first = time.perf_counter()
                chunks += 1
                txt.append(c)
            lp_obj = ch[0].get("logprobs")
            if lp_obj and lp_obj.get("content"):
                for item in lp_obj["content"]:
                    if item.get("logprob") is not None:
                        lps.append(float(item["logprob"]))
    t1 = time.perf_counter()
    ttft = (first - t0) if first else (t1 - t0)
    gen = max(1e-6, (t1 - first) if first else 1e-6)
    tg = int((usage or {}).get("completion_tokens", chunks))
    tps = tg / gen
    mean_lp = sum(lps) / len(lps) if lps else 0.0
    ppl = math.exp(-mean_lp) if lps else 0.0
    return {
        "ttft": ttft,
        "gen": gen,
        "tg": tg,
        "chunks": chunks,
        "tps": tps,
        "ppl": ppl,
        "text": "".join(txt),
    }

def start_server(extra_args, log_path):
    subprocess.run(["taskkill", "/F", "/IM", "basalt.exe"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(0.5)
    env = os.environ.copy()
    env.pop("PYTHONHOME", None)
    env.pop("PYTHONPATH", None)
    env["PYTHONUTF8"] = "1"
    cuda_bin = r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.4\bin\x64"
    env["PATH"] = f"{VENV_PY.parent};{cuda_bin};{env.get('PATH','')}"
    cmd = [
        str(BIN), "serve",
        "--model", str(PACK),
        "--python", str(VENV_PY),
        "--alias", "qwen4-35b-a3b",
        "--host", "127.0.0.1",
        "--port", "8080",
        "--gpu", "0",
        "--max-running", "1",
    ] + extra_args
    lf = open(log_path, "w", encoding="utf-8")
    proc = subprocess.Popen(cmd, cwd=str(ROOT / "src"), env=env, stdout=lf, stderr=subprocess.STDOUT)
    if not wait_server(180):
        proc.kill()
        lf.close()
        raise RuntimeError(f"Server failed to start; see {log_path}")
    return proc, lf

S1_RE = re.compile(
    r"s1 done.*?\btg=(\d+)\b\s+([\d.]+)\s*(?:tok/s|t/s).*?\bacc=([\d.]+)%.*?\bdl=([\d.]+).*?\bhit=([\d.]+)%(?:.*?\bpcie=([\d.]+)%)?"
)

def parse_s1_lines(log_path):
    txt = log_path.read_text(encoding="utf-8", errors="ignore")
    out = []
    for ln in txt.splitlines():
        if "s1 done" not in ln:
            continue
        m = S1_RE.search(ln)
        if m:
            out.append({
                "tg": int(m.group(1)),
                "tps": float(m.group(2)),
                "acc": float(m.group(3)),
                "dl": float(m.group(4)),
                "hit": float(m.group(5)),
                "pcie": float(m.group(6)) if m.group(6) else 0.0,
                "raw": ln,
            })
    return out

def start_gpu_sampler(samples, stop_ev):
    def worker():
        while not stop_ev.is_set():
            try:
                out = subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=pstate,clocks.gr,clocks.mem,power.draw,utilization.gpu,temperature.gpu",
                     "--format=csv,noheader,nounits"],
                    stderr=subprocess.DEVNULL, text=True, timeout=2
                ).strip()
                if out:
                    parts = [p.strip() for p in out.split(",")]
                    if len(parts) >= 6:
                        samples.append({
                            "pstate": parts[0],
                            "gr": float(parts[1]),
                            "mem": float(parts[2]),
                            "pwr": float(parts[3]),
                            "util": float(parts[4]),
                            "temp": float(parts[5]),
                        })
            except Exception:
                pass
            time.sleep(0.25)
    t = threading.Thread(target=worker, daemon=True)
    t.start()
    return t

def run_config(tag, extra_args, save_ref=False, temp=0.0):
    log_path = ROOT / f"qwen4_bench_{tag}.log"
    print(f"\n================ {tag} (temp={temp}) ================", flush=True)
    proc, lf = start_server(extra_args, log_path)
    ref_texts = {}
    if REF_FILE.exists():
        try:
            ref_obj = json.loads(REF_FILE.read_text(encoding="utf-8"))
            for r in ref_obj.get("rows", []):
                if "text" in r:
                    ref_texts[r["name"]] = r["text"]
        except Exception:
            pass
    samples = []
    stop_ev = threading.Event()
    sampler = None
    try:
        # Warmup (loads CUDA graphs + adapts hot experts)
        w = run_stream("Write a short Python function quicksort(arr) and test it.", max_tokens=160)
        print(f"  [warmup] tg={w['tg']} client_tps={w['tps']:.1f} ttft={w['ttft']:.2f}s", flush=True)
        sampler = start_gpu_sampler(samples, stop_ev)
        rows = []
        scores = []
        exact_matches = 0
        for name, prompt, mt in PROMPTS:
            r = run_stream(prompt, max_tokens=mt, logprobs=False, temp=temp)
            sc = check_task(name, r["text"])
            scores.append(sc)
            ex_eq = (ref_texts.get(name) == r["text"]) if name in ref_texts else None
            if ex_eq:
                exact_matches += 1
            rows.append({
                "name": name, "tg": r["tg"], "gen": r["gen"], "client_tps": r["tps"],
                "ttft": r["ttft"], "pass": sc, "exact": ex_eq, "text": r["text"],
            })
        stop_ev.set()
        if sampler:
            sampler.join(timeout=2)
    finally:
        stop_ev.set()
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except Exception:
            proc.kill()
        subprocess.run(["taskkill", "/F", "/IM", "basalt.exe"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        lf.close()

    # Match server s1 done lines (skip warmup = index 0)
    s1 = parse_s1_lines(log_path)
    s1_tasks = s1[1:] if len(s1) == len(rows) + 1 else s1[-len(rows):]
    tot_tok = 0
    tot_srv_s = 0.0
    for i, row in enumerate(rows):
        srv = s1_tasks[i] if i < len(s1_tasks) else None
        if srv and srv["tps"] > 0:
            row["tg"] = srv["tg"]
            row["tps"] = srv["tps"]
            row["acc"] = srv["acc"]
            row["dl"] = srv["dl"]
            row["hit"] = srv["hit"]
            row["pcie"] = srv["pcie"]
            tot_tok += srv["tg"]
            tot_srv_s += srv["tg"] / srv["tps"]
        else:
            row["tps"] = row["client_tps"]
            row["acc"] = row["dl"] = row["hit"] = row["pcie"] = 0.0
            tot_tok += row["tg"]
            tot_srv_s += row["gen"]
        eq_s = f" eq={1 if row['exact'] else 0}" if row["exact"] is not None else ""
        print(
            f"  [{row['name']:11s}] tg={row['tg']:4d}  tps={row['tps']:6.1f}  acc={row['acc']:4.1f}%  dl={row['dl']:4.2f}  hit={row['hit']:5.1f}%  pass={row['pass']:.0f}{eq_s}",
            flush=True,
        )

    sustained = tot_tok / max(1e-6, tot_srv_s)
    avg_tps = sum(x["tps"] for x in rows) / max(1, len(rows))
    code_tps = next((x["tps"] for x in rows if x["name"] == "code_lib"), 0.0)
    task_pct = 100.0 * sum(scores) / max(1, len(scores))
    gpu_str = ""
    if samples:
        active = [s for s in samples if s["util"] >= 80] or [s for s in samples if s["util"] >= 40] or samples
        pstates = sorted(set(s["pstate"] for s in active))
        avg_gr = sum(s["gr"] for s in active) / len(active)
        avg_mem = sum(s["mem"] for s in active) / len(active)
        avg_pwr = sum(s["pwr"] for s in active) / len(active)
        avg_util = sum(s["util"] for s in active) / len(active)
        max_temp = max(s["temp"] for s in active)
        gpu_str = f" | GPU {','.join(pstates)} gr={avg_gr:.0f}MHz mem={avg_mem:.0f}MHz pwr={avg_pwr:.0f}W util={avg_util:.0f}% T={max_temp:.0f}C"
    print(
        f"  >>> SUMMARY [{tag}]: sustained={sustained:.1f} tok/s | avg={avg_tps:.1f} tok/s | code={code_tps:.1f} tok/s | task={task_pct:.0f}% ({int(sum(scores))}/{len(scores)}){gpu_str}",
        flush=True,
    )
    # Print wait-stats / profile / dflash2 summary lines if present
    txt = log_path.read_text(encoding="utf-8", errors="ignore")
    for ln in txt.splitlines():
        if any(k in ln for k in ("placed ", "wait-stats", "wait:", "cpu=", "peer=", "dflash2:", "PROF", "fallback")):
            print("  LOG:", ln[:180], flush=True)

    out = {"tag": tag, "sustained_tps": sustained, "avg_tps": avg_tps, "code_tps": code_tps, "task_pct": task_pct, "rows": rows}
    if save_ref:
        REF_FILE.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out

if __name__ == "__main__":
    common = [
        "--max-context", "65536",
        "--kv", "nvfp4",
        "--vram-reserve-mib", "480",
        "--ram-reserve-mib", "2048",
        "--checkpoint-pool-mib", "256",
        "--drafter", "dflash2",
        "--ple-row-cache", "2097152",
        "--adapt-every", "4",
        "--adapt-swaps", "128",
        "--adapt-decay", "0.70",
        "--pool-workers", "12",
        "--prefill", "auto:8192",
        "--prefill-cpu-share", "0",
        "--exp", "hc_pf_next=1,head_pf=24,qsa_kv_after_q=1,gu_rows2=1",
    ]
    mode = sys.argv[1] if len(sys.argv) > 1 else "baseline"
    if mode == "baseline":
        run_config("exact_ref", common, save_ref=True)
        run_config("stock_480", common + ["--relaxed-drafting", "0.08", "--route-tail-skip", "1"])
        run_config("stock_480_sfx16", common + ["--relaxed-drafting", "0.08", "--route-tail-skip", "1", "--suffix-draft", "16"])
        run_config("stock_480_wstat", common + ["--relaxed-drafting", "0.08", "--route-tail-skip", "1", "--wait-stats"])
    elif mode == "phase_c_sweep":
        def with_exp(args, extra_exp):
            out = list(args)
            i = out.index("--exp")
            out[i + 1] = out[i + 1] + "," + extra_exp
            return out
        stock_flags = ["--relaxed-drafting", "0.08", "--route-tail-skip", "1"]
        # 1. Isolate df2_overlap=0 on exact and stock (verify if overlap hurt due to L2/head contention!)
        run_config("stock_noov_s55", with_exp(common, "dm_tile=1,df2_overlap=0,dm_warm=0,dm_solo_stage=1,spec_row_slope_milli=55") + stock_flags)
        # 2. Force full 8-token window (spec_min_window=8) since DFlash2 already drafted 7 tokens for free!
        run_config("stock_minw8", with_exp(common, "dm_tile=1,df2_overlap=0,dm_warm=0,dm_solo_stage=1,spec_min_window=8") + stock_flags)
        # 3. 2-block DFlash2 (T=15) WITH fixed slope=55 + kind=-2 fix + higher chain_conf=0.55!
        run_config("stock_2blk_s55", with_exp(common, "dm_tile=1,df2_overlap=0,dm_warm=0,dm_solo_stage=1,df2_blocks=2,df2_chain_conf=0.55,df2_b2_scale=0.85,spec_row_slope_milli=55") + ["--spec", "15"] + stock_flags)
        # 4. Pure exact with df2_overlap=0 + slope=55 + dm_warm=0!
        run_config("exact_noov_s55", with_exp(common, "dm_tile=1,df2_overlap=0,dm_warm=0,spec_row_slope_milli=55"))
    elif mode == "phase_b":
        def with_exp(args, extra_exp):
            out = list(args)
            i = out.index("--exp")
            out[i + 1] = out[i + 1] + "," + extra_exp
            return out
        stock_flags = ["--relaxed-drafting", "0.08", "--route-tail-skip", "1"]
        # 1. Pure exact with Phase B (dm_tile + skip nat_xq + df2_overlap) + solo PCIe staging
        run_config("exact_b", with_exp(common, "dm_tile=1,df2_overlap=1"))
        run_config("exact_b_stage", with_exp(common, "dm_tile=1,df2_overlap=1,dm_solo_stage=1"))
        # 2. Stock with Phase B (route_tail_skip kind=-2 fix + dm_tile + df2_overlap)
        run_config("stock_b", with_exp(common, "dm_tile=1,df2_overlap=1") + stock_flags)
        # 3. Stock with Phase B + dm_warm=0 (no wasted cpu_warm q8_1 PCIe copies!)
        run_config("stock_b_nowarm", with_exp(common, "dm_tile=1,df2_overlap=1,dm_warm=0") + stock_flags)
        # 4. Stock with Phase B + dm_warm=0 + dm_solo_stage=1
        run_config("stock_b_stage", with_exp(common, "dm_tile=1,df2_overlap=1,dm_warm=0,dm_solo_stage=1") + stock_flags)
    elif mode == "phase_a":
        def with_exp(args, extra_exp):
            out = list(args)
            i = out.index("--exp")
            out[i + 1] = out[i + 1] + "," + extra_exp
            return out
        run_config("exact_dm_tile", with_exp(common, "dm_tile=1"), save_ref=True)
        run_config("exact_2blk_t15", with_exp(common, "dm_tile=1,df2_blocks=2,df2_chain_conf=0.35") + ["--spec", "15"])
        stock_flags = ["--relaxed-drafting", "0.08", "--route-tail-skip", "1"]
        run_config("stock_dm_tile", with_exp(common, "dm_tile=1") + stock_flags)
        run_config("stock_2blk_t15", with_exp(common, "dm_tile=1,df2_blocks=2,df2_chain_conf=0.35") + ["--spec", "15"] + stock_flags)
        run_config("stock_2blk_t15_stage", with_exp(common, "dm_tile=1,df2_blocks=2,df2_chain_conf=0.35,dm_solo_stage=1") + ["--spec", "15"] + stock_flags)
    elif mode == "quick":
        extra = sys.argv[2:]
        run_config("quick", common + extra)
    elif mode == "exact_quick":
        extra = sys.argv[2:]
        run_config("exact_quick", common + extra)
    elif mode == "stock_quick":
        extra = sys.argv[2:]
        run_config("stock_quick", common + ["--relaxed-drafting", "0.08", "--route-tail-skip", "1"] + extra)
