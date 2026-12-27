"""Phase 16 — Remote Colab A100-40GB Benchmark: Stock vs ANM-v9 on Qwen3.5-122B-A10B Q4_K_M (76.5 GB).

Designed to run directly on a Google Colab A100-40GB High-RAM VM via `google-colab-cli`:
1. Inspects exact hardware (`nvidia-smi`, RAM, disk, PCIe, `nvcc`).
2. Clones `ggml-org/llama.cpp` @ `69018f9` and compiles 100% UNMODIFIED STOCK CUDA first (`build_stock/`).
3. Downloads `unsloth/Qwen3.5-122B-A10B-GGUF` (`Q4_K_M`, 76.54 GB = 1.91x A100 40GB VRAM; auto-fallback to
   `UD-IQ3_S` 46.56 GB only if free disk < 105 GB).
4. Measures UNMODIFIED STOCK baselines first:
   - `Stock_CpuMoe_NoCache_Top8` (`--cpu-moe --moe-cache-mib 0`)
   - `Stock_MoeCacheFit_Top8` (`--moe-cache-fit`, upstream default `in_graph=1`)
   - `Stock_FixedCache_Top8_InGraph1` (explicit cache budget matching ANM, `in_graph=1`)
   - `Stock_FixedCache_Top8_HostPath` (`LLAMA_MOE_CACHE_IN_GRAPH=0`, 0% quality loss)
5. Applies our exact ANM-v9 C++ patch (`patches/anm_v9_idea2_llama_cpp.patch`), incrementally rebuilds
   (`build_anm/`, ~12s), and measures:
   - `ANM_ColdSkip_0.06`, `ANM_ColdSkip_0.08`, `ANM_ColdSkip_0.10` (Top-8 base, skips ONLY low-weight cold misses!)
   - `ANM_Static_Top6_HostPath` (comparison control)
   - `24K` Real Filled Context comparison (`Stock_MoeCacheFit_Top8` vs `ANM_ColdSkip_0.10` vs `ANM_Static_Top6`)
   - Exact Real KLD (`llama-perplexity --kl-divergence`, Ref = `Q4_K_M Top-8`, 6 chunks ES+Code):
     `Static Top-6` vs `ANM_TOPK_MIN_W = 0.04, 0.06, 0.08, 0.10`.
6. Persists every completed step incrementally to `/content/anm_a100_122b_results.json`.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any

WORK = Path("/content/anm_bench")
WORK.mkdir(parents=True, exist_ok=True)
OUT_JSON = Path("/content/anm_a100_122b_results.json")
REPO_URL = "https://github.com/FZNull/adaptive-neural-memory.git"
LLAMA_COMMIT = "69018f9"

PROMPTS_3 = [
    "Escribe una implementacion limpia en Python de un arbol AVL con insercion y rotaciones, explicando cada paso en espanol.",
    "Explica en detalle como funciona la arquitectura de memoria virtual con tablas de paginas multinivel, TLB y page faults en Linux.",
    "Resuelve paso a paso: un sistema MoE tiene 48 capas, 256 expertos y cache VRAM de 30 GiB con 30% de misses; calcula la latencia en PCIe 4.0 x16.",
]


def sh(cmd: str, cwd: Path | None = None, check: bool = True, timeout: int | None = None) -> subprocess.CompletedProcess:
    print(f"$ {cmd}", flush=True)
    return subprocess.run(cmd, shell=True, cwd=str(cwd) if cwd else None, check=check, timeout=timeout)


def sh_out(cmd: str) -> str:
    try:
        return subprocess.check_output(cmd, shell=True, text=True, stderr=subprocess.STDOUT, timeout=30).strip()
    except Exception as e:
        return f"ERR: {e}"


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def query_vram_mib() -> tuple[int, int]:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used,memory.free", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        ).strip()
        a, b = [int(x.strip()) for x in out.splitlines()[0].split(",")]
        return a, b
    except Exception:
        return 0, 0


def detect_hardware() -> dict[str, Any]:
    gpu = sh_out("nvidia-smi --query-gpu=name,memory.total,pcie.link.gen.current,pcie.link.width.current --format=csv,noheader")
    ram_mb = int(sh_out("free -m | awk '/^Mem:/ {print $2}'") or "0")
    ram_avail_mb = int(sh_out("free -m | awk '/^Mem:/ {print $7}'") or "0")
    disk_free_gb = round(shutil.disk_usage("/content").free / 1e9, 2)
    cpus = os.cpu_count() or 4
    nvcc = sh_out("nvcc --version | tail -n 2")
    hw = {
        "gpu_csv": gpu,
        "ram_total_mb": ram_mb,
        "ram_avail_mb": ram_avail_mb,
        "disk_free_gb": disk_free_gb,
        "cpu_threads": cpus,
        "nvcc": nvcc,
    }
    print(f"[HARDWARE] {json.dumps(hw, indent=2)}", flush=True)
    return hw


def setup_repos_and_build(hw: dict[str, Any]) -> tuple[Path, Path, Path]:
    anm_repo = WORK / "anm_repo"
    if not anm_repo.exists():
        sh(f"git clone --depth 1 {REPO_URL} {anm_repo}")
    else:
        sh("git pull --ff-only", cwd=anm_repo, check=False)

    llama_src = WORK / "llama_src"
    if not llama_src.exists():
        sh(f"git clone https://github.com/ggml-org/llama.cpp.git {llama_src}")
        sh(f"git checkout {LLAMA_COMMIT}", cwd=llama_src)

    # Detect SM arch (A100 = 80, H100 = 90, L4 = 89, T4 = 75)
    gname = hw.get("gpu_csv", "").upper()
    sm = "80" if "A100" in gname else ("90" if "H100" in gname else ("89" if "L4" in gname else "75"))
    jobs = max(4, min(16, int(hw.get("cpu_threads", 8))))

    # 1. Build 100% UNMODIFIED STOCK llama.cpp
    stock_bin = WORK / "bin_stock"
    if not (stock_bin / "llama-server").exists():
        if shutil.which("ninja") is None:
            sh("apt-get update -qq && apt-get install -y -qq ninja-build", check=False)
        gen_flag = "-G Ninja" if shutil.which("ninja") else ""
        sh("git checkout -- .", cwd=llama_src)
        sh(
            f"cmake -S {llama_src} -B {llama_src}/build_cuda {gen_flag} -DCMAKE_BUILD_TYPE=Release "
            f"-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES={sm} -DGGML_NATIVE=ON "
            f"-DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF",
        )
        sh(f"cmake --build {llama_src}/build_cuda --target llama-server llama-perplexity -j {jobs}")
        stock_bin.mkdir(parents=True, exist_ok=True)
        for f in (llama_src / "build_cuda" / "bin").glob("*"):
            if f.is_file():
                shutil.copy2(f, stock_bin / f.name)
    print(f"[BUILD] Stock binaries ready in {stock_bin}", flush=True)

    # 2. Apply ANM-v9 Idea 2 C++ patch and incrementally build ANM binaries (~10-15s!)
    anm_bin = WORK / "bin_anm"
    if not (anm_bin / "llama-server").exists():
        patch_file = anm_repo / "patches" / "anm_v9_idea2_llama_cpp.patch"
        sh(f"git apply {patch_file}", cwd=llama_src)
        sh(f"cmake --build {llama_src}/build_cuda --target llama-server llama-perplexity -j {jobs}")
        anm_bin.mkdir(parents=True, exist_ok=True)
        for f in (llama_src / "build_cuda" / "bin").glob("*"):
            if f.is_file():
                shutil.copy2(f, anm_bin / f.name)
    print(f"[BUILD] ANM-v9 patched binaries ready in {anm_bin}", flush=True)
    return anm_repo, stock_bin, anm_bin


def download_model(hw: dict[str, Any]) -> tuple[Path, str]:
    sh("pip install -q huggingface_hub hf_transfer")
    os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
    from huggingface_hub import hf_hub_download, snapshot_download

    model_dir = WORK / "models" / "qwen35_122b"
    model_dir.mkdir(parents=True, exist_ok=True)
    disk_gb = float(hw.get("disk_free_gb", 0))
    if disk_gb >= 100.0:
        print(f"[MODEL] Downloading Qwen3.5-122B-A10B Q4_K_M (~76.54 GB, 3 shards) with {disk_gb:.1f} GB free...", flush=True)
        try:
            snapshot_download(
                repo_id="unsloth/Qwen3.5-122B-A10B-GGUF",
                local_dir=str(model_dir),
                allow_patterns=["Q4_K_M/*.gguf"],
            )
        except Exception as e:
            print(f"[MODEL] hf_transfer fallback ({e}) -> retrying standard HTTP...", flush=True)
            os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "0"
            snapshot_download(
                repo_id="unsloth/Qwen3.5-122B-A10B-GGUF",
                local_dir=str(model_dir),
                allow_patterns=["Q4_K_M/*.gguf"],
            )
        mpath = model_dir / "Q4_K_M" / "Qwen3.5-122B-A10B-Q4_K_M-00001-of-00003.gguf"
        assert mpath.exists(), f"Missing {mpath}"
        return mpath, "Qwen3.5-122B-A10B-Q4_K_M (76.54 GB)"
    else:
        print(f"[MODEL] Disk free {disk_gb:.1f} GB < 100 GB -> Downloading UD-IQ3_S (46.56 GB)...", flush=True)
        p = hf_hub_download(
            repo_id="unsloth/Qwen3.5-122B-A10B-GGUF",
            filename="Qwen3.5-122B-A10B-UD-IQ3_S.gguf",
            local_dir=str(model_dir),
        )
        return Path(p), "Qwen3.5-122B-A10B-UD-IQ3_S (46.56 GB)"


def chat_once(port: int, messages: list[dict[str, str]], max_tokens: int = 200, cache_prompt: bool = False) -> dict[str, Any]:
    payload = {
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "cache_prompt": cache_prompt,
        "seed": 42,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    t0 = time.perf_counter()
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=600) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    wall_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    timings = data.get("timings") or {}
    txt = (((data.get("choices") or [{}])[0].get("message") or {}).get("content")) or ""
    return {
        "text": txt,
        "prompt_n": int(timings.get("prompt_n", 0)),
        "cache_n": int(timings.get("cache_n", 0)),
        "prompt_ms": round(float(timings.get("prompt_ms", 0.0)), 1),
        "prompt_tps": round(float(timings.get("prompt_per_second", 0.0)), 1),
        "pred_n": int(timings.get("predicted_n", 0)),
        "decode_tps": round(float(timings.get("predicted_per_second", 0.0)), 2),
        "wall_ms": wall_ms,
    }


def run_server_suite(
    label: str,
    server_bin: Path,
    model_path: Path,
    extra_args: list[str],
    extra_env: dict[str, str] | None = None,
    threads: int = 8,
    ctx_size: int = 32768,
    do_24k: bool = False,
    doc_24k: str = "",
    needle: str = "",
    warmup: bool = True,
) -> dict[str, Any]:
    port = free_port()
    cmd = [
        str(server_bin),
        "-m", str(model_path),
        "--host", "127.0.0.1",
        "--port", str(port),
        "-ngl", "99",
        "-c", str(ctx_size),
        "-np", "1",
        "-t", str(threads),
        "-fa", "on",
        "-ctk", "q4_0",
        "-ctv", "q4_0",
        "-b", "2048",
        "-ub", "1024",
        "-cram", "0",
        "--reasoning-format", "deepseek",
        "--no-ui",
    ] + extra_args

    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = f"{server_bin.parent}:{env.get('LD_LIBRARY_PATH', '')}"
    for k in ("ANM_TOPK_MIN_W", "ANM_COLD_MIN_W", "ANM_P1_TOPK", "LLAMA_MOE_CACHE_IN_GRAPH"):
        env.pop(k, None)
    if extra_env:
        env.update(extra_env)

    log_f = tempfile.NamedTemporaryFile(mode="w", prefix=f"anm_{label}_", suffix=".log", delete=False, encoding="utf-8")
    log_path = Path(log_f.name)
    out: dict[str, Any] = {"label": label, "bin": server_bin.parent.name, "args": extra_args, "env": extra_env or {}}
    proc = None
    try:
        t0 = time.perf_counter()
        proc = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT, env=env, text=True)
        deadline = time.perf_counter() + 600.0
        while time.perf_counter() < deadline:
            if proc.poll() is not None:
                log_f.flush()
                err = log_path.read_text(encoding="utf-8", errors="replace")[-1200:]
                raise RuntimeError(f"llama-server exited rc={proc.returncode}: {err}")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                    if r.status == 200 and json.loads(r.read()).get("status") == "ok":
                        out["startup_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)
                        break
            except Exception:
                time.sleep(0.5)
        else:
            raise TimeoutError("llama-server health timeout")

        if warmup:
            tw = time.perf_counter()
            chat_once(
                port,
                [{"role": "user", "content": "Escribe una funcion breve en Python que calcule la media de una lista y explique su complejidad."}],
                max_tokens=96,
                cache_prompt=False,
            )
            out["warmup_ms"] = round((time.perf_counter() - tw) * 1000.0, 1)

        used_mib, free_mib = query_vram_mib()
        out["vram_used_mib"] = used_mib
        out["vram_free_mib"] = free_mib

        tps_list, pms_list = [], []
        for pr in PROMPTS_3:
            r = chat_once(port, [{"role": "user", "content": pr}], max_tokens=200, cache_prompt=False)
            tps_list.append(r["decode_tps"])
            pms_list.append(r["prompt_ms"])
        out["avg_tps"] = round(sum(tps_list) / len(tps_list), 2)
        out["peak_tps"] = round(max(tps_list), 2)
        out["per_prompt_tps"] = tps_list
        out["avg_prompt_ms"] = round(sum(pms_list) / len(pms_list), 1)

        if do_24k and doc_24k:
            nonce = f"[RUN_NONCE_{int(time.time()*1000)}]\n"
            umsg = (
                nonce
                + doc_24k
                + "\n\nResponde SOLO con:\n1) La clave maestra exacta del REGISTRO VERIFICADO DE AUDITORIA INTERNA.\n2) Resumen en 3 vinetas."
            )
            r1 = chat_once(port, [{"role": "user", "content": umsg}], max_tokens=160, cache_prompt=True)
            r2 = chat_once(
                port,
                [
                    {"role": "user", "content": umsg},
                    {"role": "assistant", "content": r1["text"]},
                    {"role": "user", "content": "Confirma la clave maestra en una sola linea."},
                ],
                max_tokens=100,
                cache_prompt=True,
            )
            out["deep_24k"] = {
                "prompt_n": r1["prompt_n"],
                "cache_n_t1": r1["cache_n"],
                "prefill_s": round(r1["prompt_ms"] / 1000.0, 2),
                "prefill_tps": r1["prompt_tps"],
                "decode_tps_t1": r1["decode_tps"],
                "needle_ok_t1": needle in r1["text"],
                "cache_n_t2": r2["cache_n"],
                "ttft_ms_t2": r2["prompt_ms"],
                "decode_tps_t2": r2["decode_tps"],
                "needle_ok_t2": needle in r2["text"],
            }
    except Exception as e:
        out["error"] = str(e)
    finally:
        if proc is not None:
            try:
                proc.terminate()
                proc.wait(timeout=10)
            except Exception:
                try:
                    proc.kill()
                    proc.wait(timeout=5)
                except Exception:
                    pass
        log_f.close()
        if log_path.exists():
            txt = log_path.read_text(encoding="utf-8", errors="replace")
            m_cs = re.findall(r"\[ANM-v9 Cold-Skip\].*", txt)
            m_cache = re.findall(r"llama_moe_cache.*(?:MiB|slots|hit|miss).*", txt, re.I)
            if m_cs:
                out["cold_skip_stats"] = m_cs[-1].strip()
            if m_cache:
                out["moe_cache_log"] = m_cache[-4:]
            log_path.unlink(missing_ok=True)
        time.sleep(1.5)
    print(
        f"  [{label}] avg={out.get('avg_tps')} peak={out.get('peak_tps')} tok/s | vram={out.get('vram_used_mib')} MiB | {out.get('cold_skip_stats', out.get('error', ''))}",
        flush=True,
    )
    if "deep_24k" in out:
        d = out["deep_24k"]
        print(f"    [24K] ptok={d['prompt_n']} prefill={d['prefill_s']}s | T1={d['decode_tps_t1']} T2={d['decode_tps_t2']} tok/s | needle={d['needle_ok_t1']}/{d['needle_ok_t2']}", flush=True)
    return out


def parse_kld(stdout_txt: str, stderr_txt: str) -> dict[str, Any]:
    res: dict[str, Any] = {}
    both = stdout_txt + "\n" + stderr_txt
    m_ppl = re.findall(r"Final estimate:\s*PPL\s*=\s*([\d.]+)\s*\+/-\s*([\d.]+)", both)
    if m_ppl:
        res["ppl"] = float(m_ppl[-1][0])
    m_kld = re.search(r"Mean\s+KLD\s*:\s*([-\d.]+)\s*(?:±|\+/-)\s*([\d.]+)", stdout_txt)
    if m_kld:
        res["mean_kld"] = float(m_kld.group(1))
        res["mean_kld_se"] = float(m_kld.group(2))
    m_same = re.search(r"Same\s+top\s+p\s*:\s*([\d.]+)\s*(?:±|\+/-)\s*([\d.]+)\s*%", stdout_txt)
    if m_same:
        res["same_top1_pct"] = float(m_same.group(1))
    m_rms = re.search(r"RMS\s+Δp\s*:\s*([\d.]+)\s*(?:±|\+/-)\s*([\d.]+)\s*%", stdout_txt)
    if m_rms:
        res["rms_delta_p_pct"] = float(m_rms.group(1))
    return res


def run_kld_suite(anm_repo: Path, anm_bin: Path, model_path: Path, cache_mib: int, threads: int) -> list[dict[str, Any]]:
    corpus = anm_repo / "results" / "phase14" / "eval_corpus_es_code.txt"
    logits_f = WORK / "tmp_122b_ref.logits"
    ppl_bin = anm_bin / "llama-perplexity"
    base_cmd = [
        str(ppl_bin), "-m", str(model_path), "-f", str(corpus),
        "-ngl", "99", "--cpu-moe", "--moe-cache-mib", str(cache_mib), "--moe-cache-cpu-share", "0", "--load-mode", "mmap",
        "-c", "512", "-ub", "512", "-t", str(threads), "-fa", "on", "-ctk", "q4_0", "-ctv", "q4_0", "--chunks", "6",
    ]
    out_list: list[dict[str, Any]] = []

    def _run(lbl: str, cmd: list[str], env_d: dict[str, str] | None = None) -> dict[str, Any]:
        env = os.environ.copy()
        env["LD_LIBRARY_PATH"] = f"{anm_bin}:{env.get('LD_LIBRARY_PATH', '')}"
        for k in ("ANM_TOPK_MIN_W", "ANM_COLD_MIN_W", "ANM_P1_TOPK", "LLAMA_MOE_CACHE_IN_GRAPH"):
            env.pop(k, None)
        if env_d:
            env.update(env_d)
        t0 = time.perf_counter()
        p = subprocess.run(cmd, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=900)
        dt = round(time.perf_counter() - t0, 1)
        r = parse_kld(p.stdout or "", p.stderr or "")
        r.update({"label": lbl, "env": env_d or {}, "rc": p.returncode, "elapsed_s": dt})
        if p.returncode != 0:
            r["err_tail"] = (p.stderr or "")[-600:]
        print(f"  [KLD {lbl}] ({dt}s rc={p.returncode}): {json.dumps(r)}", flush=True)
        return r

    print("\n=== PART 3: EXACT REAL KLD ON 122B Q4_K_M (Ref = Top-8) ===", flush=True)
    out_list.append(_run("122B_REF_Top8", base_cmd + ["--save-all-logits", str(logits_f)]))
    if logits_f.exists():
        kld_tail = ["--kl-divergence-base", str(logits_f), "--kl-divergence"]
        out_list.append(_run("122B_Static_Top6", base_cmd + ["--override-kv", "qwen35moe.expert_used_count=int:6"] + kld_tail))
        for mw in ("0.04", "0.06", "0.08", "0.10"):
            out_list.append(_run(f"122B_ANM_MinW_{mw}", base_cmd + kld_tail, {"ANM_TOPK_MIN_W": mw}))
        logits_f.unlink(missing_ok=True)
    return out_list


def build_24k_doc(anm_repo: Path) -> tuple[str, str]:
    parts = []
    for p in sorted((anm_repo / "docs").glob("*.md")):
        parts.append(f"\n=== ARCHIVO: {p.name} ===\n{p.read_text(encoding='utf-8', errors='replace')}\n")
    joined = "\n".join(parts)[:58099]
    needle = "KRYPTON-A100-122B"
    mid = len(joined) // 2
    return joined[:mid] + f"\n[REGISTRO VERIFICADO DE AUDITORIA INTERNA]: La clave maestra del experimento es {needle}.\n" + joined[mid:], needle


def main() -> None:
    hw = detect_hardware()
    anm_repo, stock_bin, anm_bin = setup_repos_and_build(hw)
    model_path, model_tag = download_model(hw)
    threads = max(4, min(12, int(hw.get("cpu_threads", 8))))

    # Reserve ~11.5 GiB for non-expert weights, 32K hybrid KV, CUDA graphs & compute buffers on A100-40GB
    _, free_mib = query_vram_mib()
    cache_mib = max(12000, min(28000, free_mib - 11500))
    doc_24k, needle = build_24k_doc(anm_repo)

    if OUT_JSON.exists():
        results = json.loads(OUT_JSON.read_text(encoding="utf-8"))
        results.setdefault("stock_runs", [])
        results.setdefault("anm_runs", [])
        results.setdefault("kld_runs", [])
        results["hardware"] = hw
        results["cache_mib"] = cache_mib
    else:
        results = {
            "ts": time.time(),
            "hardware": hw,
            "model_tag": model_tag,
            "cache_mib": cache_mib,
            "stock_runs": [],
            "anm_runs": [],
            "kld_runs": [],
        }

    def _has_ok(bucket: str, lbl: str) -> bool:
        return any(x.get("label") == lbl and x.get("avg_tps") is not None for x in results[bucket])

    def _upsert(bucket: str, rec: dict[str, Any]) -> None:
        results[bucket] = [x for x in results[bucket] if x.get("label") != rec.get("label")]
        results[bucket].append(rec)
        _save()

    def _save() -> None:
        OUT_JSON.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

    # ---- PART 1: UNMODIFIED STOCK llama.cpp FIRST (as requested!) ----
    print(f"\n=== PART 1: UNMODIFIED STOCK llama.cpp ({model_tag}, cache_mib={cache_mib}) ===", flush=True)
    stock_srv = stock_bin / "llama-server"
    fixed_args = ["--cpu-moe", "--moe-cache-mib", str(cache_mib), "--moe-cache-cpu-share", "0", "--load-mode", "mmap"]

    if not _has_ok("stock_runs", "Stock_CpuMoe_NoCache_Top8"):
        _upsert("stock_runs", run_server_suite("Stock_CpuMoe_NoCache_Top8", stock_srv, model_path, ["--cpu-moe", "--moe-cache-mib", "0", "--load-mode", "mmap"], threads=threads, warmup=False))
    if not _has_ok("stock_runs", "Stock_MoeCacheFit_Top8"):
        _upsert("stock_runs", run_server_suite("Stock_MoeCacheFit_Top8", stock_srv, model_path, ["--moe-cache-fit", "--load-mode", "mmap"], threads=threads, do_24k=True, doc_24k=doc_24k, needle=needle, warmup=False))
    if not _has_ok("stock_runs", "Stock_FixedCache_Top8_InGraph1"):
        _upsert("stock_runs", run_server_suite("Stock_FixedCache_Top8_InGraph1", stock_srv, model_path, fixed_args, threads=threads))
    if not _has_ok("stock_runs", "Stock_FixedCache_Top8_HostPath"):
        _upsert("stock_runs", run_server_suite("Stock_FixedCache_Top8_HostPath", stock_srv, model_path, fixed_args, extra_env={"LLAMA_MOE_CACHE_IN_GRAPH": "0"}, threads=threads))

    # ---- PART 2: PATCHED ANM-v9 C++ ENGINE ----
    print(f"\n=== PART 2: ANM-v9 PATCHED C++ ENGINE ({model_tag}, cache_mib={cache_mib}) ===", flush=True)
    anm_srv = anm_bin / "llama-server"
    for cmw, run_24 in (("0.06", False), ("0.08", False), ("0.10", True)):
        lbl = f"ANM_ColdSkip_{cmw}"
        if not _has_ok("anm_runs", lbl):
            _upsert("anm_runs", run_server_suite(lbl, anm_srv, model_path, fixed_args, extra_env={"ANM_COLD_MIN_W": cmw}, threads=threads, do_24k=run_24, doc_24k=doc_24k, needle=needle))
    if not _has_ok("anm_runs", "ANM_Static_Top6_HostPath"):
        _upsert(
            "anm_runs",
            run_server_suite(
                "ANM_Static_Top6_HostPath",
                anm_srv,
                model_path,
                fixed_args + ["--override-kv", "qwen35moe.expert_used_count=int:6"],
                extra_env={"LLAMA_MOE_CACHE_IN_GRAPH": "0"},
                threads=threads,
                do_24k=True,
                doc_24k=doc_24k,
                needle=needle,
            ),
        )

    # ---- PART 3: EXACT REAL KLD ON 122B ----
    if not results["kld_runs"]:
        results["kld_runs"] = run_kld_suite(anm_repo, anm_bin, model_path, cache_mib, threads)
        _save()

    print("\n" + "=" * 78)
    print(f"FINAL SUMMARY — {model_tag} on {hw.get('gpu_csv')}")
    print("=" * 78)
    for r in results["stock_runs"] + results["anm_runs"]:
        d24 = r.get("deep_24k") or {}
        s24 = f" | 24K={d24.get('decode_tps_t1')}/{d24.get('decode_tps_t2')} tok/s (pre={d24.get('prefill_s')}s, ndl={d24.get('needle_ok_t1')})" if d24 else ""
        cs = f" | {r['cold_skip_stats']}" if r.get("cold_skip_stats") else ""
        print(f"  {r['label']:34s} | avg={str(r.get('avg_tps')):>6s} | peak={str(r.get('peak_tps')):>6s} tok/s | vram={r.get('vram_used_mib')} MiB{s24}{cs}")
    print("--- KLD vs Top-8 ---")
    for k in results["kld_runs"]:
        print(f"  {k['label']:24s} | ppl={k.get('ppl')} | kld={k.get('mean_kld')} | top1={k.get('same_top1_pct')}% | rms={k.get('rms_delta_p_pct')}%")
    print(f"\n[DONE] Saved complete A100-40GB 122B benchmark to {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
