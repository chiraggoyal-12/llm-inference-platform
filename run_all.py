"""
Runs the whole benchmark and saves ONE JSON file with every result:
all 4 configs x the concurrency levels, plus batching on/off for the Transformers configs.

    python run_all.py --concurrency 1,2,4 --batching on,off --out results/run_<timestamp>.json

--out is optional; by default the file is results/run_<date>_<time>.json.

Each config runs in its own fresh Python process (it calls benchmark.py), so memory left over
from one model can never inflate the next model's peak_memory_mb.
"""

import argparse
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
import time
from datetime import datetime

import psutil

from benchmark import CONFIGS, MAX_NEW_TOKENS, NUM_THREADS
from download_models import PROJECT_DIR

RESULTS_DIR = os.path.join(PROJECT_DIR, "results")
# Each config's results land here first, so a crash late in the run does not lose earlier configs.
PARTS_DIR = os.path.join(RESULTS_DIR, "_parts")


def machine_info() -> dict:
    # Saved with the results, because CPU benchmark numbers only mean something next to
    # the machine they came from (and laptops run slower on battery).
    battery = psutil.sensors_battery()
    return {
        "platform": platform.platform(),
        "processor": platform.processor(),
        "physical_cores": psutil.cpu_count(logical=False),
        "logical_cores": psutil.cpu_count(logical=True),
        "total_ram_mb": round(psutil.virtual_memory().total / 1024 / 1024),
        "available_ram_mb_at_start": round(psutil.virtual_memory().available / 1024 / 1024),
        "on_ac_power": battery.power_plugged if battery else None,
        "python": platform.python_version(),
        "threads_per_backend": NUM_THREADS,
        "package_versions": {
            name: importlib.metadata.version(name)
            for name in ["torch", "transformers", "llama-cpp-python", "langchain-core"]
        },
    }


def run_config_in_new_process(config_name: str, concurrency_text: str, batching: str) -> list[dict]:
    os.makedirs(PARTS_DIR, exist_ok=True)
    part_file = os.path.join(PARTS_DIR, f"{config_name}_batching_{batching}.json")
    command = [
        sys.executable, os.path.join(PROJECT_DIR, "benchmark.py"),
        "--config", config_name,
        "--concurrency", concurrency_text,
        "--batching", batching,
        "--out", part_file,
    ]
    # check=True: if a config crashes, stop here instead of saving a results file with a hole in it.
    subprocess.run(command, check=True)
    with open(part_file, encoding="utf-8") as f:
        return json.load(f)


def format_ms(value) -> str:
    return "n/a" if value is None else f"{value:.0f}"


def print_summary_table(rows: list[dict]):
    print("\n" + "=" * 104)
    print(f"{'config':<12} {'batching':<8} {'conc':>4} {'tok/s':>7} {'p50 ms':>8} {'p95 ms':>8} "
          f"{'p99 ms':>8} {'ttft p50':>8} {'tok/s/req':>9} {'peak MB':>8} {'batch':>6}")
    print("-" * 104)
    for row in rows:
        batch = "" if row["avg_batch_size"] is None else f"{row['avg_batch_size']:.1f}"
        print(f"{row['config_name']:<12} {row['batching']:<8} {row['concurrency_level']:>4} "
              f"{row['throughput_tokens_per_sec']:>7.1f} {row['p50_latency_ms']:>8.0f} "
              f"{row['p95_latency_ms']:>8.0f} {row['p99_latency_ms']:>8.0f} "
              f"{format_ms(row['p50_ttft_ms']):>8} {row['avg_tokens_per_sec_per_request']:>9.1f} "
              f"{row['peak_memory_mb']:>8.0f} {batch:>6}")
    print("=" * 104)


def main():
    parser = argparse.ArgumentParser(description="Benchmark all configs and save one JSON file.")
    parser.add_argument("--concurrency", default="1,2,4", help="comma-separated, e.g. 1,2,4")
    parser.add_argument("--batching", default="on,off",
                        help="on, off or on,off (only the Transformers configs have a batcher)")
    parser.add_argument("--configs", default=",".join(CONFIGS),
                        help="which configs to run, default: all four")
    parser.add_argument("--out", help="output JSON file (default: results/run_<timestamp>.json)")
    args = parser.parse_args()

    out_path = args.out
    if out_path is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_path = os.path.join(RESULTS_DIR, f"run_{timestamp}.json")

    batching_modes = args.batching.split(",")
    config_names = args.configs.split(",")
    info = machine_info()
    print(f"Machine: {info['processor']}, {info['physical_cores']} cores, "
          f"{info['total_ram_mb']} MB RAM ({info['available_ram_mb_at_start']} MB free), "
          f"on AC power: {info['on_ac_power']}", flush=True)
    # flush=True: print now, before benchmark.py's own output, even when stdout goes to a file.
    print(f"Configs: {config_names} | concurrency: {args.concurrency} | batching: {batching_modes} | "
          f"{MAX_NEW_TOKENS} new tokens per request | {NUM_THREADS} threads per backend", flush=True)

    run_start = time.perf_counter()
    all_rows = []
    for config_name in config_names:
        if CONFIGS[config_name]["backend"] == "hf_transformers":
            modes = batching_modes
        else:
            # llama.cpp has no batcher, so it always runs once, with batching off.
            modes = ["off"]
        for batching in modes:
            config_start = time.perf_counter()
            all_rows.extend(run_config_in_new_process(config_name, args.concurrency, batching))
            print(f"  ({config_name}, batching {batching} took "
                  f"{(time.perf_counter() - config_start) / 60:.1f} min)", flush=True)

    output = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "total_minutes": (time.perf_counter() - run_start) / 60,
        "settings": {
            "max_new_tokens": MAX_NEW_TOKENS,
            "concurrency_levels": [int(level) for level in args.concurrency.split(",")],
            "batching_modes": batching_modes,
        },
        "machine": info,
        "results": all_rows,
    }
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)

    print_summary_table(all_rows)
    print(f"\nSaved {out_path} (total {output['total_minutes']:.1f} min)")


if __name__ == "__main__":
    main()
