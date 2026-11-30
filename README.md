# LLM Inference Platform

This project benchmarks one small chat model, TinyLlama-1.1B-Chat, on a CPU using two
inference backends (Hugging Face Transformers and llama.cpp) and four quantization settings
(FP32, INT8 dynamic, GGUF Q8_0, GGUF Q4_K_M). Every request goes through a LangChain `LLM`
wrapper. For 1, 2 and 4 concurrent users the benchmark measures throughput, time to first
token, P50/P95/P99 latency and peak memory, and it also measures what a simple request
batcher does to throughput. Results are saved as JSON and shown in a one-page Streamlit
dashboard.

## Architecture

```
  prompts.txt  (20 fixed prompts, same for every config)
       |
       v
  benchmark.py   N worker threads pull prompts from a queue (N = concurrency 1 / 2 / 4)
       |         and time every request: time to first token, total latency, output tokens
       v
  langchain_wrappers.py      HFLangChainLLM          LlamaCppLangChainLLM
  (same .invoke / .stream          |                         |
   interface for both)             v                         v
                         backends/hf_backend.py     backends/llamacpp_backend.py
                         FP32, or INT8 via          GGUF Q8_0 or Q4_K_M
                         quantize_dynamic           one request at a time
                         one generate() at a time,  (lock: the library is
                         or RequestBatcher:          not thread-safe)
                         <= 4 requests / 50 ms
                         in ONE generate() call
                                   |                         |
                                   +-----------+-------------+
                                               v
                       metrics:  per request  -> ttft, latency, tokens, tokens/sec
                                 per run      -> throughput, p50/p95/p99, peak RSS memory
                                               |
                                               v
                 run_all.py  ->  results/run_<timestamp>.json  ->  dashboard.py (Streamlit)
```

## Install and run

```
pip install -r requirements.txt --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu
python download_models.py
python run_all.py --concurrency 1,2,4 --batching on,off
```

Then open the dashboard with `streamlit run dashboard.py`.

Notes:
- **Why the extra index URL:** on PyPI, llama-cpp-python is source code only, so a plain
  `pip install` tries to compile llama.cpp and needs a C++ compiler. The extra URL is the
  project's own index of prebuilt CPU wheels. The version is pinned to **0.3.36** on purpose:
  these wheels are compiled for the build machine's CPU, and 0.3.38 (also 0.3.30 and 0.3.25)
  crashed on the test laptop with `0xc000001d` (illegal instruction). Most likely they use
  AVX-512, which this CPU does not have (it has AVX2). 0.3.36 works.
- `download_models.py` fetches about 4 GB (the 2.2 GB HF model plus the 1.1 GB and 0.6 GB GGUF files)
  into `./models`. Running it again skips files that are already there.
- One config can be run on its own: `python benchmark.py --config gguf_q4_k_m --concurrency 1`.
- Accuracy (perplexity) is a separate script: `python accuracy_eval.py` (about 7 minutes; it
  reads memory and speed from the newest `results/run_*.json` instead of re-measuring them).
- The full sweep runs 6 config/batching combinations (batching on and off for the two HF
  configs, off for the two llama.cpp configs) x 3 concurrency levels = 18 result rows. It took
  73 minutes on the test laptop, most of it the HF runs.

## How the measurement works (and why)

- **Same work for every config.** The same 20 prompts (`prompts.txt`, from one line to a
  paragraph long) are wrapped in TinyLlama's chat format, and every request generates exactly
  64 new tokens, with greedy decoding. Early stopping is switched off (`min_new_tokens` in HF,
  a ban on the end token in llama.cpp), so no config looks fast just because it wrote shorter answers.
- **Tokens are counted, not trusted.** Each answer is re-tokenized with TinyLlama's tokenizer.
  Decoding and re-encoding text is not perfectly reversible, so a 64-token answer sometimes
  counts as 62-65.
- **Concurrency** = N worker threads taking prompts from a queue, so N requests are always in
  flight. Throughput = all output tokens / wall-clock time for the 20 requests.
- **TTFT** (time to first token) comes from streaming: HF's `TextIteratorStreamer` and
  llama.cpp's `stream=True` generator. With batching on there is no streaming, so TTFT is `n/a`.
- **Memory** = the process's resident memory (RSS), sampled every 100 ms by a background thread
  while the requests run. The max is reported.
- **Each config runs in a fresh Python process**, so one model's leftover memory never counts
  against the next. llama.cpp runs never import PyTorch.
- **Same CPU budget:** 4 threads for both backends (the laptop has 4 performance cores, and
  4 threads beat 8 and 12 for both backends in a quick test). Each backend also runs only one
  generate call at a time. An early version let 4 HF requests call `generate()` in parallel
  threads, and each call started its own 4-thread pool: about 11 cores busy instead of 4. That
  made "no batching" look faster than batching only because it quietly used more of the CPU.
  With the lock, concurrency without batching means queueing, and batching is the only way
  to work on several requests at once.
- **90-second warm-up** before measuring. The laptop slows down after about a minute of full
  load, so without it the fast configs would be measured at turbo speed and the slow ones throttled.

## Honest limitations

- **One laptop, with other apps open.** i7-1260P (4 performance + 8 efficiency cores), 16 GB RAM,
  Windows 11, "Best performance" power mode, on AC power. Browser, editor and office apps stayed
  open, so only about 5 GB of RAM was free at the start and the CPU ran below its base clock
  under sustained load. Absolute numbers will be different on other machines; the comparisons
  between configs are what matter.
- **20 requests per run** means P99 is basically the slowest request, and P95 sits between
  the two slowest. Good enough to compare configs, but not a production SLO measurement.
- **No batching for llama.cpp.** A `llama_cpp.Llama` object is not thread-safe, so the backend
  serves one request at a time behind a lock. Concurrency there only adds queueing time, which
  shows up in TTFT. (A real server such as llama.cpp's own `llama-server` has continuous
  batching built in; this project only implements batching for HF, as the spec asks.)
- **HF TTFT is slightly pessimistic:** `TextIteratorStreamer` releases text a word at a time,
  so its first piece can arrive a token or two after the first token is actually generated.
- **Accuracy is measured one way only:** perplexity on 2,000 tokens of Wikipedia text
  (`accuracy_eval.py`). That is a small sample (the full wikitext-2 test set is ~280k tokens),
  and perplexity is not task accuracy. The answers themselves are not graded, but the JSON keeps
  every one (`output_text`) so the configs can be compared by eye.
- `torch.ao.quantization.quantize_dynamic` is deprecated in PyTorch 2.15 (it is moving to
  `torchao`) but still works. The INT8 memory number needed two fixes to be honest: PyTorch on
  Windows uses the mimalloc allocator, which kept the discarded FP32 weights in memory
  (`MIMALLOC_PURGE_DELAY=0`), and the old layers had to be garbage-collected right away.
  Before the fixes, INT8 showed 6.2 GB; after, about 2.2 GB.

## Results

From `results/run_20261126_230450.json` (i7-1260P laptop, 4 threads per backend, 20 prompts
x 64 new tokens). Main table: concurrency 1, batching off.

| Config | Backend | Quantization | Throughput (tok/s) | P95 latency (ms) | Peak memory (MB) | Tokens/s per request |
|---|---|---|---|---|---|---|
| hf_fp32 | Transformers | FP32 | 4.4 | 15,457 | 4,654 | 4.4 |
| hf_int8 | Transformers | INT8 dynamic | 4.3 | 18,775 | 2,253 | 4.4 |
| gguf_q8_0 | llama.cpp | GGUF Q8_0 | 13.4 | 5,924 | 1,280 | 13.7 |
| gguf_q4_k_m | llama.cpp | GGUF Q4_K_M | 18.6 | 4,043 | 808 | 18.8 |

P95 latency as concurrency grows (batching off; requests queue for the one model):

| Config | 1 user | 2 users | 4 users | TTFT P50 at 4 users |
|---|---|---|---|---|
| hf_fp32 | 15.5 s | 32.2 s | 87.5 s | 43.6 s |
| hf_int8 | 18.8 s | 32.0 s | 56.4 s | 25.3 s |
| gguf_q8_0 | 5.9 s | 16.6 s | 25.2 s | 18.2 s |
| gguf_q4_k_m | 4.0 s | 8.4 s | 15.8 s | 10.0 s |

Batching impact (HF FP32, concurrency 4): without batching **4.1 tok/s**, with batching
**5.5 tok/s** (+34%). P95 latency went from 87.5 s to 59.8 s, because without batching the
4th request in line waits for the 3 ahead of it. The batcher really did form batches of 4
(average batch size 4.0). For HF INT8 the same comparison gave 5.9 -> 10.6 tok/s.

### Accuracy vs quantization

From `results/accuracy_20261127_043735.json` (`python accuracy_eval.py`). Perplexity on the first
100 lines of the wikitext-2 test split, cut to 2,000 tokens. Sliding windows of 512 tokens
move 256 at a time. Every config scores the same token ids with the same code; for llama.cpp the
scores come from its own logits (`logits_all=True`). Lower perplexity is better. Memory and speed
are from the main table above. Two runs gave identical perplexity to every digit. (llama.cpp's
own tokenizer splits some words differently from the HF one, e.g. `Bou|lt|er` vs `B|oul|ter`,
which is why both backends are fed the HF token ids.)

| Config | Perplexity | vs FP32 | Peak memory (MB) | Throughput (tok/s) |
|---|---|---|---|---|
| hf_fp32 | 7.870 | baseline | 4,654 | 4.4 |
| hf_int8 | **56.06** | **+612%** | 2,253 | 4.3 |
| gguf_q8_0 | 7.869 | -0.01% | 1,280 | 13.4 |
| gguf_q4_k_m | 8.278 | +5.2% | 808 | 18.6 |

Q8_0 costs nothing measurable and Q4_K_M costs about 5%, the expected trade-off. **PyTorch's
dynamic INT8 is the outlier, and it is not a bug.** A one-off check quantized only some layers
(same tokens, same code):

| INT8 applied to | Perplexity |
|---|---|
| all 155 Linear layers (the hf_int8 config) | 56.06 |
| only the 22 `mlp.down_proj` layers | 49.22 |
| everything except `mlp.down_proj` (133 layers) | 8.43 |

The inputs to `down_proj` contain a few huge values: up to 40,176x the average size in the worst
layer, against at most 407x for the attention inputs. `quantize_dynamic` uses ONE scale per whole
tensor with only 256 levels, so the scale stretches to fit the giant value and the ordinary
values round to almost nothing. GGUF Q8_0 gives each block of 32 values its own scale, so an
outlier only affects its own block. This is the "outlier features" problem that LLM-specific
quantization methods (LLM.int8(), SmoothQuant, GGUF's block formats) are designed around.

How close the generated answers are to FP32 (same prompts, greedy decoding) tells the same
story from another angle:

| Config | Answers word-for-word identical to FP32 | First 10 words identical |
|---|---|---|
| hf_int8 (dynamic, one scale per tensor) | 0 / 20 | 1 / 20 |
| gguf_q8_0 (one scale per block of 32) | 3 / 20 | 8 / 20 |
| gguf_q4_k_m | 0 / 20 | 3 / 20 |

**How much to trust these numbers.** Runs that did identical work differed a lot between
processes: with only 1 user, batching on and off do the same thing, yet HF FP32 measured
2.8 vs 4.4 tok/s and HF INT8 measured 7.7 vs 4.3 tok/s (the gap goes both ways, so it is
machine noise, not the code). So the 3x gap between backends is solid, but differences under
about 1.8x, including INT8 vs FP32 speed and the +34% from batching, should be read as
"probably" and need repeated runs to confirm. The memory numbers are steadier.

Other details: HF INT8 sometimes wrote broken emoji bytes once it was not allowed to stop;
re-tokenizing those counts fewer than 64 tokens (1,262-1,282 instead of 1,280 per run, at
most a 1.4% undercount). For about 2 minutes the laptop briefly ran on battery, during the
HF FP32 batching-on run at 2 users (3.4 tok/s, in line with its neighbours).

## Extending to GPU with vLLM

The CPU benchmark is where the method was worked out: same prompts, a fixed 64 tokens, fair
thread budgets, warm-up, P95. vLLM is the GPU-native way to serve LLMs (PagedAttention for the
KV cache, plus its own batching scheduler). Its backend (`backends/vllm_backend.py`) is
benchmarked separately on a free Google Colab T4 with the same workload, to compare it with
the CPU-optimized paths above.

How to run it: open `notebooks/vllm_benchmark_colab.ipynb` in Colab, choose Runtime → Change
runtime type → T4 GPU, run all cells, upload `prompts.txt` when asked, and download the
`results/vllm_t4_<timestamp>.json` it produces into this project's `results/` folder. On any
machine with a GPU and vLLM installed, `python run_vllm_colab.py` does the same.

| config | hardware | tok/s | P95 ms | peak mem |
|---|---|---|---|---|
| vllm_fp16, batching off, 1 user | Colab T4 GPU | `<VLLM_TOKS_PER_SEC_C1>` | `<VLLM_P95_MS_C1>` | `<VLLM_PEAK_GPU_MB>` (GPU) |
| vllm_fp16, batching on, 4 users | Colab T4 GPU | `<VLLM_TOKS_PER_SEC_C4_BATCH>` | `<VLLM_P95_MS_C4_BATCH>` | `<VLLM_PEAK_GPU_MB_BATCH>` (GPU) |
| gguf_q4_k_m, 1 user | i7-1260P CPU | 18.6 | 4,043 | 808 MB (RAM) |
| hf_fp32, 1 user | i7-1260P CPU | 4.4 | 15,457 | 4,654 MB (RAM) |

vLLM results come from a different hardware class (GPU vs CPU); comparison is directional, not apples-to-apples.

Things to know when reading the vLLM numbers:
- **Peak memory means something different here.** `peak_memory_mb` is
  `torch.cuda.max_memory_allocated()` on the GPU, and `reserved_memory_mb` is the budget
  vLLM claims at start-up (`gpu_memory_utilization` x total GPU memory). The budget is set to
  0.30 of the T4, about 4.5 GB, instead of vLLM's default 0.9, because TinyLlama's fp16 weights
  are only about 2.2 GB. vLLM still fills the rest of its budget with KV-cache blocks right
  away, so expect the peak to land close to the reserved number. It is an upper bound set by
  this setting, not the model's minimum footprint. The script keeps vLLM's engine in the same
  process (`VLLM_ENABLE_V1_MULTIPROCESSING=0`); otherwise the peak would read close to zero.
- **How concurrency is handled.** vLLM's offline `LLM` object is not thread-safe, so the
  backend uses a lock, like the CPU backends. With batching off, the threads take turns. With
  batching on, the same 50 ms / up-to-4 batcher as the HF backend sends concurrent requests to
  vLLM in one `generate()` call. That is simple micro-batching. vLLM's full continuous
  batching (requests joining a batch that is already running) needs its async engine or its
  OpenAI-compatible server, which this project does not use.
- No streaming in this backend, so time to first token is `n/a`.

## What I learned

- **Quantization is mostly a memory win, and the format matters as much as the bits.** Going
  from FP32 to Q4_K_M cut memory from 4.65 GB to 0.81 GB (5.8x smaller) and roughly
  quadrupled throughput, because on a CPU each new token means reading every weight from RAM.
  But INT8 in PyTorch halved memory without a clear speed gain here, while llama.cpp's Q8_0, also
  8-bit, was 3x faster. Its GGUF kernels compute directly on packed weights; PyTorch's dynamic
  quantization re-quantizes the activations at every layer, on every step.
- **How you quantize matters more than how many bits you keep.** Q8_0 matched FP32 perplexity
  (7.869 vs 7.870) and Q4_K_M lost only 5.2% while using 5.8x less memory. But PyTorch's dynamic
  INT8, still 8 bits, went from 7.87 to 56.1. A layer-by-layer check traced almost all of
  that to the 22 MLP `down_proj` layers, whose inputs have outliers up to 40,000x the average
  value; one scale for the whole tensor cannot represent both. Block-wise scales (GGUF) avoid
  it. Lesson: measure accuracy after quantizing, because a "safe" 8-bit setting can quietly break a model.
- **Batching trades per-request latency for throughput.** In one generate() call, 4 requests
  share each read of the weights: HF FP32 went from 4.1 to 5.5 tok/s at 4 users. But a
  request inside a batch of 4 took about twice as long as when it ran alone (P95 31 s -> 60 s),
  because it waits for the whole batch to finish. Batching helps only when there is a queue.
- **P95 is the number users feel, and concurrency hurts it more than throughput shows.**
  With llama.cpp Q4_K_M, throughput was flat at about 19 tok/s from 1 to 4 users, yet P95
  went from 4.0 s to 15.8 s and the median time to first token from 0.7 s to 10 s. The
  average would hide that the unlucky 4th request in the queue waits for all the others.
- **A fair benchmark is harder than running a timer.** My first version let 4 HF threads call
  generate() at once; each started its own thread pool, used about 11 cores instead of 4, and
  "no batching" beat batching for the wrong reason. I also had to warm up past the laptop's
  turbo period, stop llama.cpp from silently reusing cached prompt prefixes, and fix memory
  numbers inflated by PyTorch's allocator. Each one would have put a wrong number on this page.
