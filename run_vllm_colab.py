"""
Benchmarks the vLLM GPU backend, made for a free Google Colab T4 GPU.

Same workload and same JSON schema as the CPU sweep (run_all.py): the 20 prompts in prompts.txt,
64 new tokens each, 1 / 2 / 4 concurrent users (threads + a queue), every request through the
LangChain wrapper. It runs batching off (one request at a time) and on (up to 4 requests per
vLLM call). The JSON lands in results/vllm_t4_<timestamp>.json and opens in dashboard.py as is.

On a GPU machine with vLLM installed, from the project folder:   python run_vllm_colab.py
notebooks/vllm_benchmark_colab.ipynb contains this same code, so Colab needs no git clone.

The small helpers below are copied from benchmark.py on purpose: this file must run on its own
in Colab, where the CPU code and its packages are not available.
"""

import importlib.metadata
import json
import os
import platform
import queue
import threading
import time
from datetime import datetime

import psutil
import torch
from tokenizers import Tokenizer

# --- project imports (the Colab notebook defines these in earlier cells instead) ---
from backends.vllm_backend import GPU_MEMORY_UTILIZATION, MODEL_NAME, VLLMBackend
from langchain_wrappers import VLLMLangChainLLM
# --- end of project imports ---

MAX_NEW_TOKENS = 64
CONCURRENCY_LEVELS = [1, 2, 4]
BATCHING_MODES = ["off", "on"]
WARMUP_SECONDS = 10
HARDWARE = "colab_t4_gpu"
# Relative to the folder you run from: the project folder locally, /content in Colab.
PROMPTS_FILE = "prompts.txt"
RESULTS_DIR = "results"


def load_prompts() -> list[str]:
    with open(PROMPTS_FILE, encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


def build_chat_prompt(question: str) -> str:
    # Exactly the same chat format the CPU backends get (see benchmark.py).
    return f"<|system|>\nYou are a helpful assistant.</s>\n<|user|>\n{question}</s>\n<|assistant|>\n"


def count_tokens(tokenizer: Tokenizer, text: str) -> int:
    # Count by re-tokenizing the answer with TinyLlama's tokenizer, the same way the CPU runs do.
    return len(tokenizer.encode(text, add_special_tokens=False).ids)


def time_one_request(llm, prompt: str, tokenizer: Tokenizer) -> dict:
    start = time.perf_counter()
    text = llm.invoke(prompt)  # through the LangChain wrapper, like every CPU request
    latency_seconds = time.perf_counter() - start
    output_tokens = count_tokens(tokenizer, text)
    return {
        "time_to_first_token_ms": None,  # this backend does not stream
        "total_latency_ms": latency_seconds * 1000,
        "output_tokens": output_tokens,
        "tokens_per_second": output_tokens / latency_seconds,
        "output_text": text,
    }


def run_workload(llm, prompts: list[str], concurrency: int, tokenizer: Tokenizer):
    # `concurrency` worker threads take prompts from a shared queue, so that many
    # requests are always in flight (same pattern as benchmark.py).
    work_queue = queue.Queue()
    for index, prompt in enumerate(prompts):
        work_queue.put((index, prompt))

    records = []
    errors = []
    lock = threading.Lock()

    def worker():
        while True:
            try:
                index, prompt = work_queue.get_nowait()
            except queue.Empty:
                return
            try:
                record = time_one_request(llm, prompt, tokenizer)
            except Exception as error:
                with lock:
                    errors.append(error)
                return
            record["prompt_index"] = index
            with lock:
                records.append(record)
                print(f"    [{len(records):2d}/{len(prompts)}] prompt {index:2d}: "
                      f"{record['output_tokens']:3d} tokens in {record['total_latency_ms'] / 1000:5.2f} s",
                      flush=True)

    threads = [threading.Thread(target=worker) for _ in range(concurrency)]
    start = time.perf_counter()
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    wall_time_seconds = time.perf_counter() - start

    if errors:
        raise errors[0]
    records.sort(key=lambda record: record["prompt_index"])
    return records, wall_time_seconds


def percentile(values: list[float], percent: float) -> float:
    # Same interpolation as benchmark.py (and numpy.percentile's default).
    ordered = sorted(values)
    position = (len(ordered) - 1) * percent / 100
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] + (ordered[upper] - ordered[lower]) * fraction


def summarize(records: list[dict], wall_time_seconds: float) -> dict:
    latencies = [record["total_latency_ms"] for record in records]
    total_tokens = sum(record["output_tokens"] for record in records)
    return {
        "num_requests": len(records),
        "total_output_tokens": total_tokens,
        "wall_time_s": wall_time_seconds,
        "throughput_tokens_per_sec": total_tokens / wall_time_seconds,
        "p50_latency_ms": percentile(latencies, 50),
        "p95_latency_ms": percentile(latencies, 95),
        "p99_latency_ms": percentile(latencies, 99),
        "p50_ttft_ms": None,
        "avg_tokens_per_sec_per_request": sum(r["tokens_per_second"] for r in records) / len(records),
    }


def peak_gpu_memory_mb() -> float:
    # Highest GPU memory PyTorch has allocated since the last reset: the weights, the KV cache
    # vLLM set up at start, and the working memory of the requests.
    return torch.cuda.max_memory_allocated() / 1024**2


def reserved_gpu_memory_mb() -> float:
    # The memory budget vLLM claims at start-up: gpu_memory_utilization x total GPU memory.
    # vLLM fills whatever the weights do not use with KV-cache blocks right away, so
    # peak_memory_mb ends up close to this number even though TinyLlama needs much less.
    return GPU_MEMORY_UTILIZATION * torch.cuda.get_device_properties(0).total_memory / 1024**2


def machine_info() -> dict:
    # Same keys as run_all.py's machine_info(), so dashboard.py can show it, plus the GPU.
    gpu_name = torch.cuda.get_device_name(0)
    package_versions = {}
    for name in ["vllm", "torch", "transformers", "langchain-core"]:
        package_versions[name] = importlib.metadata.version(name)
    return {
        "platform": platform.platform(),
        "processor": f"GPU: {gpu_name}",
        "gpu_name": gpu_name,
        "gpu_memory_mb": round(torch.cuda.get_device_properties(0).total_memory / 1024**2),
        "physical_cores": psutil.cpu_count(logical=False),
        "logical_cores": psutil.cpu_count(logical=True),
        "total_ram_mb": round(psutil.virtual_memory().total / 1024 / 1024),
        "available_ram_mb_at_start": round(psutil.virtual_memory().available / 1024 / 1024),
        "on_ac_power": None,
        "python": platform.python_version(),
        "threads_per_backend": "n/a (GPU)",
        "package_versions": package_versions,
    }


def print_summary_table(rows: list[dict]):
    print("\n" + "=" * 62)
    print(f"{'config':<11} {'batching':<8} {'concurrency':>11} {'tok/s':>8} {'P95 ms':>9} {'peak MB':>9}")
    print("-" * 62)
    for row in rows:
        print(f"{row['config_name']:<11} {row['batching']:<8} {row['concurrency_level']:>11} "
              f"{row['throughput_tokens_per_sec']:>8.1f} {row['p95_latency_ms']:>9.0f} "
              f"{row['peak_memory_mb']:>9.0f}")
    print("=" * 62)


def main() -> str:
    if not torch.cuda.is_available():
        raise RuntimeError("No GPU found. In Colab: Runtime -> Change runtime type -> T4 GPU.")
    info = machine_info()
    if "T4" not in info["gpu_name"]:
        print(f"Warning: this GPU is a {info['gpu_name']}, but results are labeled {HARDWARE}.")
    print(f"GPU: {info['gpu_name']} ({info['gpu_memory_mb']} MB) | {MAX_NEW_TOKENS} new tokens per request")

    tokenizer = Tokenizer.from_pretrained(MODEL_NAME)
    prompts = [build_chat_prompt(question) for question in load_prompts()]
    run_start = time.perf_counter()

    load_start = time.perf_counter()
    backend = VLLMBackend(MODEL_NAME)
    load_seconds = time.perf_counter() - load_start
    llm = VLLMLangChainLLM(backend=backend, max_new_tokens=MAX_NEW_TOKENS)
    print(f"vLLM engine loaded in {load_seconds:.1f} s", flush=True)

    rows = []
    for batching in BATCHING_MODES:
        backend.set_batching(batching == "on")
        print(f"\n=== vllm_fp16, batching {batching} ===", flush=True)

        # Warm-up, not measured: the first calls pay one-time GPU start-up costs.
        warmup_end = time.perf_counter() + WARMUP_SECONDS
        warmup_requests = 0
        while warmup_requests == 0 or time.perf_counter() < warmup_end:
            time_one_request(llm, prompts[warmup_requests % len(prompts)], tokenizer)
            warmup_requests += 1
        print(f"  warm-up done ({warmup_requests} requests, not measured)", flush=True)

        for concurrency in CONCURRENCY_LEVELS:
            print(f"  -- concurrency {concurrency} --", flush=True)
            if backend.batcher is not None:
                backend.batcher.batch_sizes.clear()
            torch.cuda.reset_peak_memory_stats()
            records, wall_time_seconds = run_workload(llm, prompts, concurrency, tokenizer)

            avg_batch_size = None
            if backend.batcher is not None:
                sizes = backend.batcher.batch_sizes
                avg_batch_size = sum(sizes) / len(sizes)

            # Same fields as a CPU row, so dashboard.py reads it without changes.
            row = {
                "config_name": "vllm_fp16",
                "backend": "vllm",
                "quantization": "fp16",
                "batching": batching,
                "concurrency_level": concurrency,
            }
            row.update(summarize(records, wall_time_seconds))
            row["peak_memory_mb"] = peak_gpu_memory_mb()
            row["reserved_memory_mb"] = reserved_gpu_memory_mb()
            row["memory_measured"] = ("gpu: peak_memory_mb = torch.cuda.max_memory_allocated, "
                                      "reserved_memory_mb = gpu_memory_utilization x total GPU memory")
            row["avg_batch_size"] = avg_batch_size
            row["model_load_s"] = load_seconds
            row["requests"] = records
            rows.append(row)
            print(f"  => throughput {row['throughput_tokens_per_sec']:.1f} tok/s | "
                  f"p50 {row['p50_latency_ms'] / 1000:.2f} s | p95 {row['p95_latency_ms'] / 1000:.2f} s | "
                  f"peak GPU memory {row['peak_memory_mb']:.0f} MB", flush=True)

    output = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "total_minutes": (time.perf_counter() - run_start) / 60,
        "hardware": HARDWARE,
        "settings": {
            "max_new_tokens": MAX_NEW_TOKENS,
            "concurrency_levels": CONCURRENCY_LEVELS,
            "batching_modes": BATCHING_MODES,
        },
        "machine": info,
        "results": rows,
    }
    os.makedirs(RESULTS_DIR, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = os.path.join(RESULTS_DIR, f"vllm_t4_{timestamp}.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)

    print_summary_table(rows)
    print(f"\nSaved {out_path} (total {output['total_minutes']:.1f} min)")
    return out_path


if __name__ == "__main__":
    main()
