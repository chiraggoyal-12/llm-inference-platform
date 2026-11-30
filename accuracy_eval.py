"""
Accuracy check: the perplexity of each CPU config on the same piece of Wikipedia text.

    python accuracy_eval.py        (takes a few minutes; it does not touch the speed results)

--- Concept: perplexity ---
For every token of a known text, the model gives a probability to the token that really comes next.
Perplexity = exp(average negative log-probability). Lower is better: it is roughly "how many tokens
the model is choosing between" at each step. Quantization rounds the weights, which nudges these
probabilities, so the change in perplexity shows how much accuracy each config gives up.

To keep the comparison exact, every config scores the SAME token ids (TinyLlama's tokenizer runs
once; the GGUF files use the same vocabulary) with the same windows and the same log-probability code.
"""

import gc
import glob
import json
import math
import os
import time
from datetime import datetime

import numpy as np
import pandas as pd
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

from benchmark import CONFIGS, NUM_THREADS
from download_models import HF_MODEL_DIR, PROJECT_DIR

NUM_LINES = 100     # first 100 lines of the wikitext-2 test split
MAX_TOKENS = 2000   # cut the text to this many tokens
WINDOW = 512        # tokens the model sees at once
STRIDE = 256        # how far the window moves each step
RESULTS_DIR = os.path.join(PROJECT_DIR, "results")


def load_eval_text() -> str:
    # wikitext-2 (raw) is the standard text for perplexity. One parquet file from the Hugging Face
    # Hub, read with pandas, so we do not need the extra `datasets` package.
    path = hf_hub_download(
        repo_id="Salesforce/wikitext",
        repo_type="dataset",
        filename="wikitext-2-raw-v1/test-00000-of-00001.parquet",
    )
    lines = pd.read_parquet(path)["text"].tolist()[:NUM_LINES]
    # Joined the same way as in Hugging Face's perplexity guide.
    return "\n\n".join(lines)


def load_eval_tokens(text: str) -> list[int]:
    tokenizer = Tokenizer.from_file(os.path.join(HF_MODEL_DIR, "tokenizer.json"))
    text_ids = tokenizer.encode(text, add_special_tokens=False).ids[:MAX_TOKENS]
    # One beginning-of-text token at the very start, as the model saw in training.
    return [tokenizer.token_to_id("<s>")] + text_ids


def make_windows(num_tokens: int) -> list[tuple[int, int, int]]:
    # Sliding window: each window holds up to WINDOW tokens and moves STRIDE tokens at a time.
    # A window only scores the tokens no earlier window has scored, so every token is scored
    # once, with up to WINDOW - STRIDE tokens of earlier text in front of it as context.
    windows = []
    begin = 0
    first_unscored = 1  # token 0 is the start token; nothing predicts it
    while first_unscored < num_tokens:
        end = min(begin + WINDOW, num_tokens)
        windows.append((begin, end, first_unscored))
        first_unscored = end
        begin += STRIDE
    return windows


def negative_log_likelihood(logits: np.ndarray, targets: list[int]) -> float:
    # logits: one row of raw scores (one per vocabulary token) for each position.
    # targets: the token that really came next at each of those positions.
    logits = logits.astype(np.float64)
    # Log-softmax turns raw scores into log-probabilities. Subtracting the max first keeps exp() from overflowing.
    shifted = logits - logits.max(axis=1, keepdims=True)
    log_probs = shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))
    picked = log_probs[np.arange(len(targets)), targets]
    return float(-picked.sum())


def load_model_for_scoring(config_name: str):
    config = CONFIGS[config_name]
    if config["backend"] == "hf_transformers":
        import torch
        from backends.hf_backend import load_model

        torch.set_num_threads(NUM_THREADS)
        # The same loading code the benchmark uses: FP32, or FP32 + quantize_dynamic for INT8.
        _, model = load_model(config["model_path"], config["quantization"])
        return model

    from llama_cpp import Llama

    # The benchmark's llama.cpp backend only keeps scores for the last token. Perplexity needs
    # scores for every position, so the GGUF file is loaded here with logits_all=True.
    return Llama(
        model_path=config["model_path"],
        n_ctx=WINDOW,
        n_threads=NUM_THREADS,
        logits_all=True,
        use_mmap=False,
        verbose=False,
    )


def window_logits(config_name: str, model, tokens: list[int], begin: int, end: int) -> np.ndarray:
    # Returns one row of scores per position in tokens[begin:end]; row i predicts token begin + i + 1.
    if CONFIGS[config_name]["backend"] == "hf_transformers":
        import torch

        with torch.inference_mode():
            output = model(torch.tensor([tokens[begin:end]]))
        return output.logits[0].float().numpy()

    model.reset()  # start each window fresh (this also drops llama-cpp-python's prompt cache)
    model.eval(tokens[begin:end])
    return np.array(model.scores[: end - begin])


def perplexity(config_name: str, model, tokens: list[int]) -> tuple[float, int]:
    total_nll = 0.0
    scored = 0
    for begin, end, first_unscored in make_windows(len(tokens)):
        logits = window_logits(config_name, model, tokens, begin, end)
        # The row for position p predicts token p + 1, so the targets start one row later.
        rows = logits[first_unscored - 1 - begin : end - 1 - begin]
        targets = tokens[first_unscored:end]
        total_nll += negative_log_likelihood(rows, targets)
        scored += len(targets)
    return math.exp(total_nll / scored), scored


def latest_speed_results() -> tuple[str, dict]:
    # Memory and speed come from the newest CPU sweep (run_*.json), at 1 user with batching off,
    # the same rows as the main results table in the README.
    files = sorted(glob.glob(os.path.join(RESULTS_DIR, "run_*.json")))
    if not files:
        return None, {}
    with open(files[-1], encoding="utf-8") as f:
        rows = json.load(f)["results"]
    speed = {}
    for row in rows:
        if row["concurrency_level"] == 1 and row["batching"] == "off":
            speed[row["config_name"]] = row
    return os.path.basename(files[-1]), speed


def main():
    text = load_eval_text()
    tokens = load_eval_tokens(text)
    print(f"Text: wikitext-2 test, first {NUM_LINES} lines -> {len(tokens) - 1} tokens "
          f"(+1 start token), windows of {WINDOW} moving by {STRIDE}", flush=True)

    results = []
    for config_name in CONFIGS:
        start = time.perf_counter()
        model = load_model_for_scoring(config_name)
        notes = f"{CONFIGS[config_name]['backend']}, {CONFIGS[config_name]['quantization']}"
        if CONFIGS[config_name]["backend"] == "llama_cpp":
            notes += "; scored on the same token ids as the HF configs"
            # llama.cpp's own tokenizer uses the same 32,000-token vocabulary but sometimes splits a
            # word differently (e.g. "B|oul|ter" vs "Bou|lt|er"). Feeding the HF ids to every
            # config keeps the comparison exact; this just records whether the splits differ.
            own_tokens = model.tokenize(text.encode("utf-8"), add_bos=True)[: len(tokens)]
            if own_tokens != tokens:
                notes += " (llama.cpp's own tokenizer would split this text slightly differently)"

        value, scored = perplexity(config_name, model, tokens)
        seconds = time.perf_counter() - start
        print(f"  {config_name:<12} perplexity {value:8.4f}  ({scored} tokens scored, {seconds:.0f} s)", flush=True)
        results.append({"config": config_name, "perplexity": value, "notes": notes,
                        "scored_tokens": scored, "seconds": seconds})

        # Free this model before loading the next one (the FP32 model alone is ~4.5 GB).
        del model
        gc.collect()

    speed_file, speed = latest_speed_results()
    for result in results:
        row = speed.get(result["config"])
        result["memory_mb"] = row["peak_memory_mb"] if row else None
        result["tokens_per_sec"] = row["throughput_tokens_per_sec"] if row else None

    output = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "dataset": f"wikitext-2-raw-v1 test split, first {NUM_LINES} lines",
        "num_tokens": len(tokens) - 1,
        "window": WINDOW,
        "stride": STRIDE,
        "speed_and_memory_from": speed_file,
        "results": results,
    }
    os.makedirs(RESULTS_DIR, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = os.path.join(RESULTS_DIR, f"accuracy_{timestamp}.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)

    baseline = results[0]["perplexity"]  # hf_fp32 comes first in CONFIGS
    print(f"\n{'config':<12} {'perplexity':>10} {'vs FP32':>8} {'memory_mb':>10} {'tok/s':>7}")
    print("-" * 51)
    for result in results:
        change = (result["perplexity"] / baseline - 1) * 100
        memory = "n/a" if result["memory_mb"] is None else f"{result['memory_mb']:.0f}"
        toks = "n/a" if result["tokens_per_sec"] is None else f"{result['tokens_per_sec']:.1f}"
        print(f"{result['config']:<12} {result['perplexity']:>10.3f} {change:>+7.1f}% {memory:>10} {toks:>7}")
    print(f"\n(memory and tok/s: {speed_file}, 1 user, batching off)")
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
