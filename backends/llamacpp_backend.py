"""
llama.cpp backend (runs on the CPU), through the llama-cpp-python package.

Loads a GGUF file that is already quantized (Q8_0 or Q4_K_M) and offers:
  generate(prompt)  the whole answer at once
  stream(prompt)    the answer one token at a time (llama.cpp's stream=True generator)

There is no batcher here: a llama_cpp.Llama object holds a single KV cache and is not
thread-safe, so requests from several threads take turns using a lock.
"""

import threading

from llama_cpp import Llama


class LlamaCppBackend:
    def __init__(self, gguf_path: str, num_threads: int = 8, context_size: int = 1024):
        # context_size = longest prompt + answer we allow (our longest is about 200 tokens).
        self.llama = Llama(
            model_path=gguf_path,
            n_ctx=context_size,
            n_threads=num_threads,  # same thread count as the HF backend, for a fair comparison
            # By default llama.cpp memory-maps the file: weights are only counted in our memory
            # number once they are touched, and the OS may silently drop them under memory pressure.
            # Reading the file into normal memory (like the HF backend does) keeps the
            # peak_memory_mb comparison fair.
            use_mmap=False,
            verbose=False,
        )
        # Two threads must never use the Llama object at the same time; concurrent
        # requests wait here for their turn. This is why concurrency adds queueing time.
        self.lock = threading.Lock()
        # Ban the end-of-sequence token so every answer is exactly max_new_tokens long.
        # This matches min_new_tokens in the HF backend, so both do the same amount of work.
        self.ban_end_token = {self.llama.token_eos(): float("-inf")}

    def generate(self, prompt: str, max_new_tokens: int) -> str:
        with self.lock:
            self._forget_previous_prompt()
            output = self.llama(prompt, stream=False, **self._settings(max_new_tokens))
        return output["choices"][0]["text"]

    def stream(self, prompt: str, max_new_tokens: int):
        # The lock is held until the last token has been yielded.
        with self.lock:
            self._forget_previous_prompt()
            for chunk in self.llama(prompt, stream=True, **self._settings(max_new_tokens)):
                yield chunk["choices"][0]["text"]

    def _settings(self, max_new_tokens: int) -> dict:
        return {
            "max_tokens": max_new_tokens,
            "temperature": 0.0,      # greedy decoding, same as do_sample=False in the HF backend
            "repeat_penalty": 1.0,   # 1.0 = off; the HF backend does not use one either
            "logit_bias": self.ban_end_token,
        }

    def _forget_previous_prompt(self):
        # llama-cpp-python quietly reuses the KV cache when a new prompt starts with the same
        # tokens as the previous one (all our prompts share the chat header). The HF backend
        # has no such cache, so we reset to make both backends process every prompt in full.
        self.llama.reset()
