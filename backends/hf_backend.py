"""
Hugging Face Transformers backend (runs on the CPU).

Loads TinyLlama in FP32, or in INT8 using PyTorch dynamic quantization, and offers:
  generate(prompt)        the whole answer at once (goes through the batcher when batching is on)
  stream(prompt)          the answer piece by piece, using TextIteratorStreamer
  generate_batch(prompts) several prompts in ONE model.generate() call (used by the batcher)

--- Concept: model quantization ---
A model normally stores every weight as a 32-bit float. Quantization stores weights with fewer
bits (8 or 4), so the model takes less memory and less memory traffic, which is usually what
limits speed on a CPU. The cost is rounding error, which usually means a small loss of accuracy.

--- Concept: dynamic quantization (here) vs GGUF quantization (llama.cpp backend) ---
torch's quantize_dynamic converts the weights of every nn.Linear layer to INT8 *after* the FP32
model is loaded, and quantizes the activations on the fly at every forward pass ("dynamic").
Nothing is saved to disk: we still download and load the full model first. A GGUF file is
quantized once, offline, in small blocks of weights that each keep their own scale, so you
download the small file and llama.cpp computes directly on the packed weights.
"""

import gc
import os
import queue
import threading
import time
import warnings

# PyTorch on Windows allocates CPU memory with "mimalloc", which keeps freed memory for later
# reuse instead of returning it to the OS. For INT8 that would leave the discarded FP32 weights
# counted in our memory number (measured: 6.2 GB instead of 2.6 GB). This setting makes it give
# memory back right away. It has to be set before torch is imported to take effect.
os.environ.setdefault("MIMALLOC_PURGE_DELAY", "0")

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer
from transformers.utils import logging as transformers_logging

# Hide the "Loading weights" progress bar so the benchmark log stays readable.
transformers_logging.disable_progress_bar()


def load_model(model_dir: str, quantization: str):
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    # Batched generation needs padding on the LEFT. New tokens are appended on the right,
    # so every prompt in the batch must end at the same position, right before them.
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # The file on disk is bfloat16. FP32 is the "no tricks" baseline the other configs are compared to.
    model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.float32)
    model.eval()
    # The model's saved settings include max_length=2048, which clashes with the max_new_tokens
    # we pass to generate() and prints a warning on every request. We only use max_new_tokens.
    model.generation_config.max_length = None

    if quantization == "int8":
        # Swap every nn.Linear (attention, MLP and the output layer) for an INT8 version.
        # inplace=True avoids keeping a second full copy of the FP32 model in memory.
        # PyTorch 2.15 marks this API as deprecated (it is moving to the torchao package) but it
        # still works; we hide that warning so it does not flood the benchmark log.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=UserWarning)
            model = torch.ao.quantization.quantize_dynamic(
                model, {torch.nn.Linear}, dtype=torch.qint8, inplace=True
            )
        # The replaced FP32 layers sit in reference cycles, so Python only frees them when the
        # garbage collector runs. Run it now, or their 4 GB would stay in memory for a while.
        gc.collect()
    elif quantization != "fp32":
        raise ValueError(f"Unknown quantization for the HF backend: {quantization}")

    return tokenizer, model


class HFBackend:
    def __init__(self, model_dir: str, quantization: str = "fp32", batching: bool = False,
                 num_threads: int = 8):
        # Same thread count as the llama.cpp backend, so neither side gets more CPU cores.
        torch.set_num_threads(num_threads)
        self.quantization = quantization
        self.tokenizer, self.model = load_model(model_dir, quantization)
        # Only one generate() call runs at a time (the batcher's worker is also just one thread).
        # Without this lock, 4 concurrent requests would each start their own 4-thread math pool
        # (measured: ~11 CPU cores busy instead of 4), so "more concurrency" would secretly mean
        # "more cores". With it, every config uses the same 4 threads, just like llama.cpp, and
        # batching is the only way this backend works on several requests at once.
        self.generate_lock = threading.Lock()
        self.batcher = RequestBatcher(self) if batching else None

    def generate(self, prompt: str, max_new_tokens: int) -> str:
        if self.batcher is not None:
            return self.batcher.submit(prompt, max_new_tokens)
        with self.generate_lock:
            return self.generate_batch([prompt], max_new_tokens)[0]

    def stream(self, prompt: str, max_new_tokens: int):
        if self.batcher is not None:
            # One batched generate() call cannot stream to several callers at once,
            # so in batching mode the whole answer comes back as a single piece.
            yield self.generate(prompt, max_new_tokens)
            return

        # The lock is held until the whole answer has been streamed.
        with self.generate_lock:
            # The timeout stops us from waiting forever if generate() crashes in its thread.
            streamer = TextIteratorStreamer(
                self.tokenizer, skip_prompt=True, skip_special_tokens=True, timeout=300
            )
            inputs = self.tokenizer(prompt, return_tensors="pt")
            # generate() only returns when the answer is finished, so it runs in a helper thread
            # and pushes text into the streamer while this function reads from it.
            helper = threading.Thread(
                target=self._run_generate, args=(inputs, max_new_tokens, streamer)
            )
            helper.start()
            for text in streamer:
                yield text
            helper.join()

    def generate_batch(self, prompts: list[str], max_new_tokens: int) -> list[str]:
        inputs = self.tokenizer(prompts, return_tensors="pt", padding=True)
        output_ids = self._run_generate(inputs, max_new_tokens)
        # generate() returns prompt + answer; keep only the new tokens.
        prompt_length = inputs["input_ids"].shape[1]
        new_ids = output_ids[:, prompt_length:]
        return self.tokenizer.batch_decode(new_ids, skip_special_tokens=True)

    def _run_generate(self, inputs, max_new_tokens: int, streamer=None):
        with torch.inference_mode():
            return self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                # Forbid stopping early, so every request in every config produces the same
                # number of tokens and the speed numbers compare equal amounts of work.
                min_new_tokens=max_new_tokens,
                do_sample=False,  # greedy decoding: same input -> same output, no randomness
                pad_token_id=self.tokenizer.pad_token_id,
                streamer=streamer,
            )


# --- Concept: why batching raises throughput but can hurt per-request latency ---
# At every generation step the model reads all ~1.1B weights from memory. When 4 requests share
# one generate() call, the weights are read once per step for all 4, so we get up to 4 tokens for
# not much more than the cost of 1: higher throughput. But a request may wait up to 50 ms for
# others to join, and it only finishes when the whole batch finishes, so one request can be slower.
class RequestBatcher:
    def __init__(self, backend: HFBackend, max_batch_size: int = 4, window_ms: int = 50):
        self.backend = backend
        self.max_batch_size = max_batch_size
        self.window_seconds = window_ms / 1000
        self.request_queue = queue.Queue()
        # Kept so the benchmark can report how big the batches really were.
        self.batch_sizes = []
        # daemon=True: this thread never ends on its own, and it should not keep the program alive.
        worker = threading.Thread(target=self._worker_loop, daemon=True)
        worker.start()

    def submit(self, prompt: str, max_new_tokens: int) -> str:
        # The caller's thread puts its request in the queue and sleeps on the Event
        # until the worker thread has filled in the answer.
        request = {
            "prompt": prompt,
            "max_new_tokens": max_new_tokens,
            "done": threading.Event(),
            "text": None,
            "error": None,
        }
        self.request_queue.put(request)
        request["done"].wait()
        if request["error"] is not None:
            raise request["error"]
        return request["text"]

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
            max_new_tokens = max(request["max_new_tokens"] for request in batch)
            try:
                texts = self.backend.generate_batch(prompts, max_new_tokens)
                for request, text in zip(batch, texts):
                    request["text"] = text
            except Exception as error:
                # Hand the error to every waiting caller instead of letting this thread die silently.
                for request in batch:
                    request["error"] = error
            for request in batch:
                request["done"].set()
