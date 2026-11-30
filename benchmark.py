"""
The core benchmarking loop for ONE config (for example hf_fp32) in one batching mode.

For each concurrency level it sends the same 20 prompts through the LangChain wrapper, using
N worker threads that take prompts from a queue, and it measures every single request.

Run one config on its own (handy for testing):
    python benchmark.py --config gguf_q4_k_m --concurrency 1
run_all.py runs this file once per config, each time in a fresh Python process.

--- Concept: throughput vs latency ---
Throughput is how much work the whole system finishes per second (output tokens/sec, all users
together). Latency is how long ONE request takes. Serving more requests at the same time usually
raises throughput, but each request now shares the CPU with the others, so its latency goes up.

--- Concept: P95 latency, and why it matters more than the average ---
Sort all request latencies: P95 is the value that 95% of requests are faster than, so 1 request
in 20 is at least that slow. An average hides that slow tail, but real users hit it, and when
one page makes several LLM calls, the slowest call decides how long the user waits.
"""

import argparse
import json
import os
import queue
import threading
import time

import psutil
from tokenizers import Tokenizer

from download_models import GGUF_DIR, GGUF_Q4_K_M_FILE, GGUF_Q8_0_FILE, HF_MODEL_DIR, PROJECT_DIR
from langchain_wrappers import HFLangChainLLM, LlamaCppLangChainLLM

MAX_NEW_TOKENS = 64
# Both backends get the same number of CPU threads, so the comparison is fair. 4 = the number of
# fast "performance" cores on the test laptop (i7-1260P); in a quick test 4 threads beat 8 and 12
# for both backends, because the slower efficiency cores hold the fast ones back.
NUM_THREADS = 4
# On the test laptop the CPU slowed down after roughly 60-90 s of full load (heat and power
# limits), so the warm-up runs for 90 s before anything is measured. See run_config().
WARMUP_SECONDS = 90
PROMPTS_FILE = os.path.join(PROJECT_DIR, "prompts.txt")

CONFIGS = {
    "hf_fp32": {
        "backend": "hf_transformers",
        "quantization": "fp32",
        "model_path": HF_MODEL_DIR,
    },
    "hf_int8": {
        "backend": "hf_transformers",
        "quantization": "int8",
        "model_path": HF_MODEL_DIR,
    },
    "gguf_q8_0": {
        "backend": "llama_cpp",
        "quantization": "q8_0",
        "model_path": os.path.join(GGUF_DIR, GGUF_Q8_0_FILE),
    },
    "gguf_q4_k_m": {
        "backend": "llama_cpp",
        "quantization": "q4_k_m",
        "model_path": os.path.join(GGUF_DIR, GGUF_Q4_K_M_FILE),
    },
}


def load_prompts() -> list[str]:
    with open(PROMPTS_FILE, encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


def build_chat_prompt(question: str) -> str:
    # TinyLlama-Chat was fine-tuned on this chat format (it is exactly what its tokenizer's chat
    # template produces). Building the string here means both backends get identical input.
    return f"<|system|>\nYou are a helpful assistant.</s>\n<|user|>\n{question}</s>\n<|assistant|>\n"


def build_llm(config_name: str, batching: bool):
    config = CONFIGS[config_name]
    if config["backend"] == "hf_transformers":
        # Imported here instead of at the top, so llama.cpp runs never load PyTorch
        # (PyTorch's own memory would otherwise be counted in their peak_memory_mb).
        from backends.hf_backend import HFBackend

        backend = HFBackend(config["model_path"], config["quantization"], batching, NUM_THREADS)
        llm = HFLangChainLLM(backend=backend, max_new_tokens=MAX_NEW_TOKENS)
    else:
        if batching:
            raise ValueError("The llama.cpp backend has no batcher; use --batching off.")
        from backends.llamacpp_backend import LlamaCppBackend

        backend = LlamaCppBackend(config["model_path"], NUM_THREADS)
        llm = LlamaCppLangChainLLM(backend=backend, max_new_tokens=MAX_NEW_TOKENS)
    return llm, backend


class PeakMemorySampler:
    """Measures this process's memory (RSS) every 100 ms in a background thread and keeps the max."""

    def __init__(self, interval_seconds: float = 0.1):
        self.interval_seconds = interval_seconds
        self.peak_mb = 0.0
        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self._sample_until_stopped, daemon=True)

    def start(self):
        self.thread.start()

    def stop(self) -> float:
        self.stop_event.set()
        self.thread.join()
        return self.peak_mb

    def _sample_until_stopped(self):
        process = psutil.Process()
        while not self.stop_event.is_set():
            rss_mb = process.memory_info().rss / 1024 / 1024
            self.peak_mb = max(self.peak_mb, rss_mb)
            # wait() instead of sleep(), so stop() does not have to wait a full interval.
            self.stop_event.wait(self.interval_seconds)


def count_tokens(tokenizer: Tokenizer, text: str) -> int:
    # Re-tokenize the answer with TinyLlama's tokenizer instead of trusting a count reported by
    # the backend. Both backends share this vocabulary, so they are counted the same way.
    return len(tokenizer.encode(text, add_special_tokens=False).ids)


def time_one_request(llm, prompt: str, streaming: bool, tokenizer: Tokenizer) -> dict:
    start = time.perf_counter()
    first_token_time = None

    if streaming:
        pieces = []
        for piece in llm.stream(prompt):
            if first_token_time is None and piece:
                first_token_time = time.perf_counter()
            pieces.append(piece)
        text = "".join(pieces)
    else:
        # Non-streaming (HF with batching on): we only see the answer when it is complete,
        # so there is no time-to-first-token to measure.
        text = llm.invoke(prompt)

    latency_seconds = time.perf_counter() - start
    output_tokens = count_tokens(tokenizer, text)
    ttft_ms = None
    if first_token_time is not None:
        ttft_ms = (first_token_time - start) * 1000
    return {
        "time_to_first_token_ms": ttft_ms,
        "total_latency_ms": latency_seconds * 1000,
        "output_tokens": output_tokens,
        "tokens_per_second": output_tokens / latency_seconds,
        "output_text": text,
    }


def run_workload(llm, prompts: list[str], concurrency: int, streaming: bool,
                 tokenizer: Tokenizer) -> tuple[list[dict], float]:
    # A queue of all prompts, and `concurrency` worker threads that each take the next prompt
    # as soon as they finish one. So at any moment `concurrency` requests are in flight.
    work_queue = queue.Queue()
    for index, prompt in enumerate(prompts):
        work_queue.put((index, prompt))

    records = []
    errors = []
    lock = threading.Lock()  # protects `records`, `errors` and the progress printout

    def worker():
        while True:
            try:
                index, prompt = work_queue.get_nowait()
            except queue.Empty:
                return  # no prompts left
            try:
                record = time_one_request(llm, prompt, streaming, tokenizer)
            except Exception as error:
                with lock:
                    errors.append(error)
                return
            record["prompt_index"] = index
            with lock:
                records.append(record)
                print_request_line(len(records), len(prompts), record)

    threads = [threading.Thread(target=worker) for _ in range(concurrency)]
    start = time.perf_counter()
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    wall_time_seconds = time.perf_counter() - start

    # A crash inside a worker thread would otherwise be silent; stop the run loudly instead.
    if errors:
        raise errors[0]
    records.sort(key=lambda record: record["prompt_index"])
    return records, wall_time_seconds


def print_request_line(done: int, total: int, record: dict):
    ttft = record["time_to_first_token_ms"]
    ttft_text = f"ttft {ttft:6.0f} ms" if ttft is not None else "ttft    n/a"
    print(
        f"    [{done:2d}/{total}] prompt {record['prompt_index']:2d}: "
        f"{record['output_tokens']:3d} tokens in {record['total_latency_ms'] / 1000:6.2f} s "
        f"({record['tokens_per_second']:5.1f} tok/s, {ttft_text})",
        flush=True,
    )


def percentile(values: list[float], percent: float) -> float:
    # Sort, then read off the value `percent`% of the way through the list, interpolating
    # between the two nearest values (the same method numpy.percentile uses by default).
    # With only 20 requests, P99 is very close to the single slowest request.
    ordered = sorted(values)
    position = (len(ordered) - 1) * percent / 100
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] + (ordered[upper] - ordered[lower]) * fraction


def summarize(records: list[dict], wall_time_seconds: float) -> dict:
    latencies = [record["total_latency_ms"] for record in records]
    ttfts = [record["time_to_first_token_ms"] for record in records
             if record["time_to_first_token_ms"] is not None]
    total_tokens = sum(record["output_tokens"] for record in records)
    return {
        "num_requests": len(records),
        "total_output_tokens": total_tokens,
        "wall_time_s": wall_time_seconds,
        # Throughput uses wall-clock time for the whole workload, so overlapping requests count once.
        "throughput_tokens_per_sec": total_tokens / wall_time_seconds,
        "p50_latency_ms": percentile(latencies, 50),
        "p95_latency_ms": percentile(latencies, 95),
        "p99_latency_ms": percentile(latencies, 99),
        "p50_ttft_ms": percentile(ttfts, 50) if ttfts else None,
        "avg_tokens_per_sec_per_request": sum(r["tokens_per_second"] for r in records) / len(records),
    }


def run_config(config_name: str, concurrency_levels: list[int], batching: bool) -> list[dict]:
    config = CONFIGS[config_name]
    batching_text = "on" if batching else "off"
    print(f"\n=== {config_name} ({config['backend']}, {config['quantization']}), "
          f"batching {batching_text} ===", flush=True)

    tokenizer = Tokenizer.from_file(os.path.join(HF_MODEL_DIR, "tokenizer.json"))
    prompts = [build_chat_prompt(question) for question in load_prompts()]
    # TextIteratorStreamer cannot serve a batch, so batching mode is measured without streaming.
    streaming = not batching

    load_start = time.perf_counter()
    llm, backend = build_llm(config_name, batching)
    load_seconds = time.perf_counter() - load_start
    print(f"  model loaded in {load_seconds:.1f} s", flush=True)

    # Warm-up, not measured. The first request pays one-time costs (memory allocation, thread
    # start-up), and a laptop CPU runs faster for its first minute or so of load ("turbo") before
    # it settles at a lower speed. Warming up for a while means every config is measured at the
    # same settled speed, instead of whichever config runs first getting a head start.
    warmup_end = time.perf_counter() + WARMUP_SECONDS
    warmup_requests = 0
    while warmup_requests == 0 or time.perf_counter() < warmup_end:
        time_one_request(llm, prompts[warmup_requests % len(prompts)], streaming, tokenizer)
        warmup_requests += 1
    print(f"  warm-up done ({warmup_requests} requests, not measured)", flush=True)

    results = []
    for concurrency in concurrency_levels:
        print(f"  -- concurrency {concurrency} --", flush=True)
        if batching:
            backend.batcher.batch_sizes.clear()

        sampler = PeakMemorySampler()
        sampler.start()
        records, wall_time_seconds = run_workload(llm, prompts, concurrency, streaming, tokenizer)
        peak_memory_mb = sampler.stop()

        avg_batch_size = None
        if batching:
            sizes = backend.batcher.batch_sizes
            avg_batch_size = sum(sizes) / len(sizes)

        row = {
            "config_name": config_name,
            "backend": config["backend"],
            "quantization": config["quantization"],
            "batching": batching_text,
            "concurrency_level": concurrency,
        }
        row.update(summarize(records, wall_time_seconds))
        row["peak_memory_mb"] = peak_memory_mb
        row["avg_batch_size"] = avg_batch_size
        row["model_load_s"] = load_seconds
        row["requests"] = records
        results.append(row)

        p50_ttft = row["p50_ttft_ms"]
        ttft_text = f"{p50_ttft:.0f} ms" if p50_ttft is not None else "n/a"
        print(f"  => throughput {row['throughput_tokens_per_sec']:.1f} tok/s | "
              f"p50 {row['p50_latency_ms'] / 1000:.2f} s | p95 {row['p95_latency_ms'] / 1000:.2f} s | "
              f"p50 ttft {ttft_text} | peak memory {peak_memory_mb:.0f} MB", flush=True)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Benchmark ONE config.")
    parser.add_argument("--config", required=True, choices=list(CONFIGS))
    parser.add_argument("--concurrency", default="1,2,4", help="comma-separated, e.g. 1,2,4")
    parser.add_argument("--batching", choices=["on", "off"], default="off")
    parser.add_argument("--out", help="optional JSON file to save the results to")
    args = parser.parse_args()

    levels = [int(level) for level in args.concurrency.split(",")]
    rows = run_config(args.config, levels, args.batching == "on")
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(rows, f, indent=2)
        print(f"  saved {args.out}")
