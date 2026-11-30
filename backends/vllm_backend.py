"""
vLLM backend (GPU). Made for a free Google Colab T4; the CPU sweep (run_all.py) never uses it.

--- Concept: what vLLM is and why it is fast ---
vLLM is an inference engine built for serving LLMs on GPUs. It stores the KV cache in small pages
("PagedAttention", like an operating system's virtual memory) so almost no GPU memory is wasted
and many requests fit at once, and its scheduler keeps the GPU busy by batching requests together.

Same shape as hf_backend.py:
  generate(prompt, max_tokens)        -> {"text", "output_tokens", "timing"} for one prompt
  generate_batch(prompts, max_tokens) -> a list of those dicts, from ONE llm.generate() call
There is no streaming here, so time-to-first-token is recorded as None.
"""

import os
import queue
import threading
import time

MODEL_NAME = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
# TinyLlama's fp16 weights are ~2 GB, so 30% of a T4 (~4.5 GB) is plenty and stops vLLM claiming most of the GPU.
GPU_MEMORY_UTILIZATION = 0.30


class VLLMBackend:
    def __init__(self, model_name: str = MODEL_NAME, batching: bool = False):
        # vLLM normally runs its engine in a separate process. Keeping it in this process lets
        # torch.cuda.max_memory_allocated() see the model and KV-cache memory (it would show ~0 otherwise).
        os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
        # Imported here, not at the top of the file, so CPU-only machines without vLLM
        # can still import this file (for example when langchain_wrappers.py is loaded).
        from vllm import LLM

        self.llm = LLM(
            model=model_name,
            dtype="float16",              # the T4 has no bfloat16 support; fp16 is its native format
            max_model_len=1024,           # longest prompt + answer we allow (our longest is ~200 tokens)
            gpu_memory_utilization=GPU_MEMORY_UTILIZATION,  # share of GPU memory vLLM reserves up front
        )
        # vLLM's offline LLM object is not thread-safe: only one llm.generate() call may run at a time.
        self.lock = threading.Lock()
        self.set_batching(batching)

    def set_batching(self, on: bool):
        # Loading a second engine just to compare batching on and off would cost time and GPU
        # memory, so we switch the batcher on this one engine instead.
        self.batcher = RequestBatcher(self) if on else None

    def generate(self, prompt: str, max_tokens: int) -> dict:
        if self.batcher is not None:
            return self.batcher.submit(prompt, max_tokens)
        return self.generate_batch([prompt], max_tokens)[0]

    def generate_batch(self, prompts: list[str], max_tokens: int) -> list[dict]:
        from vllm import SamplingParams

        settings = SamplingParams(
            max_tokens=max_tokens,
            # Never stop early, so every answer is exactly max_tokens long, like the CPU backends.
            ignore_eos=True,
            temperature=0.0,  # greedy decoding: same input -> same output
        )
        # vLLM batches the whole list itself; we just hand it all the prompts in one call.
        with self.lock:
            start = time.perf_counter()
            outputs = self.llm.generate(prompts, settings, use_tqdm=False)
            latency_ms = (time.perf_counter() - start) * 1000

        # outputs come back in the same order as the prompts went in.
        results = []
        for output in outputs:
            completion = output.outputs[0]
            results.append({
                "text": completion.text,
                "output_tokens": len(completion.token_ids),
                # Every prompt in one call finishes together, so they share the call's latency.
                "timing": {"total_latency_ms": latency_ms, "time_to_first_token_ms": None},
            })
        return results


# The same simple batcher as in hf_backend.py: requests that arrive within 50 ms of each other
# (up to 4) are sent to vLLM together in ONE generate_batch() call. Without it, the lock above
# would make vLLM handle our concurrent requests one at a time, hiding its main strength.
class RequestBatcher:
    def __init__(self, backend: VLLMBackend, max_batch_size: int = 4, window_ms: int = 50):
        self.backend = backend
        self.max_batch_size = max_batch_size
        self.window_seconds = window_ms / 1000
        self.request_queue = queue.Queue()
        # Kept so the benchmark can report how big the batches really were.
        self.batch_sizes = []
        # daemon=True: this thread never ends on its own, and it should not keep the program alive.
        worker = threading.Thread(target=self._worker_loop, daemon=True)
        worker.start()

    def submit(self, prompt: str, max_tokens: int) -> dict:
        # The caller's thread puts its request in the queue and sleeps on the Event
        # until the worker thread has filled in the answer.
        request = {
            "prompt": prompt,
            "max_tokens": max_tokens,
            "done": threading.Event(),
            "result": None,
            "error": None,
        }
        self.request_queue.put(request)
        request["done"].wait()
        if request["error"] is not None:
            raise request["error"]
        return request["result"]

    def _collect_batch(self) -> list[dict]:
        # Wait as long as needed for the first request, then give others 50 ms to join it.
        batch = [self.request_queue.get()]
        deadline = time.perf_counter() + self.window_seconds
        while len(batch) < self.max_batch_size:
            time_left = deadline - time.perf_counter()
            if time_left <= 0:
                break
            try:
                batch.append(self.request_queue.get(timeout=time_left))
            except queue.Empty:
                break
        return batch

    def _worker_loop(self):
        while True:
            batch = self._collect_batch()
            self.batch_sizes.append(len(batch))
            prompts = [request["prompt"] for request in batch]
            # Every request in this project asks for the same length; max() keeps it safe anyway.
            max_tokens = max(request["max_tokens"] for request in batch)
            try:
                results = self.backend.generate_batch(prompts, max_tokens)
                for request, result in zip(batch, results):
                    request["result"] = result
            except Exception as error:
                # Hand the error to every waiting caller instead of letting this thread die silently.
                for request in batch:
                    request["error"] = error
            for request in batch:
                request["done"].set()
