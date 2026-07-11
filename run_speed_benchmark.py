#!/usr/bin/env python3
"""Run Baseline, Medusa and Ours, then summarize inference throughput.

This script intentionally uses only the Python standard library. The actual
evaluation modules still require the dependencies listed in requirements.txt.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import time
from typing import Iterable


METHODS = (
    ("baseline", "Baseline"),
    ("medusa", "Medusa"),
    ("ours", "Ours"),
)

DATASETS = ("sqa",)

DATASET_NAMES = {
    "sqa": "SQA",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run autoregressive Baseline, Medusa and Ours on the same datasets "
            "and generate throughput comparison tables."
        )
    )
    parser.add_argument("--base-model", help="Base VLM path or Hugging Face repo ID.")
    parser.add_argument(
        "--baseline-model",
        help=(
            "A compatible speculative-model checkpoint used only to construct the "
            "existing baseline wrapper. Decoding itself is plain autoregressive. "
            "Defaults to --ours-model."
        ),
    )
    parser.add_argument("--medusa-model", help="Medusa checkpoint path or repo ID.")
    parser.add_argument("--ours-model", help="Our checkpoint path or repo ID.")
    parser.add_argument(
        "--bench-dir",
        default="vispec_data/bench_data",
        help="Benchmark data root (default: %(default)s).",
    )
    parser.add_argument(
        "--output-dir",
        default="benchmark_results",
        help="Raw results, logs and tables directory (default: %(default)s).",
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=DATASETS,
        default=list(DATASETS),
        help="Datasets to evaluate (default: all supported datasets).",
    )
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--depth", type=int, default=3)
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--total-token", type=int, default=30)
    parser.add_argument("--num-q", type=int, default=2)
    parser.add_argument("--model-id", default="test")
    parser.add_argument("--max-new-token", type=int, default=1024)
    parser.add_argument(
        "--warmup-runs",
        type=int,
        default=3,
        help="Warm-up generations per SQA method (default: %(default)s).",
    )
    parser.add_argument(
        "--display-name",
        help="Human-readable model name shown in the presentation banner.",
    )
    parser.add_argument("--python", default=sys.executable, help="Python executable.")
    parser.add_argument(
        "--question-begin",
        type=int,
        help="Optional first sample index, useful for a small smoke test.",
    )
    parser.add_argument(
        "--question-end",
        type=int,
        help="Optional exclusive final sample index, useful for a small smoke test.",
    )
    parser.add_argument(
        "--summarize-only",
        action="store_true",
        help="Do not run inference; summarize JSONL files already in --output-dir/raw.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print all inference commands without executing them.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace existing raw JSONL files instead of stopping.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Stream backend model logs to the terminal (they are always saved to log files).",
    )
    parser.add_argument(
        "--preview-chars",
        type=int,
        default=240,
        help="Maximum characters shown for each generated-output preview (default: %(default)s).",
    )
    parser.add_argument(
        "--preview-samples",
        type=int,
        default=2,
        help="Number of input/output examples shown in presentation mode (default: %(default)s).",
    )
    parser.add_argument(
        "--image-width",
        type=int,
        default=56,
        help="Terminal image width in characters (default: %(default)s).",
    )
    parser.add_argument(
        "--no-image-preview",
        action="store_true",
        help="Do not show the ScienceQA image/question input panel.",
    )
    args = parser.parse_args()

    if not args.summarize_only:
        missing = [
            flag
            for flag, value in (
                ("--base-model", args.base_model),
                ("--medusa-model", args.medusa_model),
                ("--ours-model", args.ours_model),
            )
            if not value
        ]
        if missing:
            parser.error("required for inference: " + ", ".join(missing))
        if args.baseline_model is None:
            args.baseline_model = args.ours_model
    if args.question_begin is not None and args.question_begin < 0:
        parser.error("--question-begin must be non-negative")
    if args.preview_chars < 1:
        parser.error("--preview-chars must be positive")
    if args.preview_samples < 1:
        parser.error("--preview-samples must be positive")
    if args.image_width < 16:
        parser.error("--image-width must be at least 16")
    if args.max_new_token < 1:
        parser.error("--max-new-token must be positive")
    if args.warmup_runs < 0:
        parser.error("--warmup-runs must be non-negative")
    if (
        args.question_begin is not None
        and args.question_end is not None
        and args.question_end <= args.question_begin
    ):
        parser.error("--question-end must be greater than --question-begin")
    return args


def answer_path(output_dir: Path, dataset: str, method_key: str) -> Path:
    return output_dir / "raw" / dataset / method_key / "answers.jsonl"


def log_path(output_dir: Path, dataset: str, method_key: str) -> Path:
    return output_dir / "logs" / f"{dataset}_{method_key}.log"


def dataset_args(dataset: str, bench_dir: Path, repo_root: Path) -> list[str]:
    if dataset != "sqa":
        raise ValueError(f"Unsupported presentation dataset: {dataset}")
    data_root = repo_root / "src" / "data" / "scienceqa"
    return [
        "--test_split",
        "test",
        "--test_number=-1",
        "--shot_number=0",
        "--prompt_format=QCM-ALE",
        "--data_root",
        str(data_root),
        "--caption_file",
        str(data_root / "captions.json"),
    ]


def build_command(
    args: argparse.Namespace,
    method_key: str,
    dataset: str,
    output_file: Path,
    repo_root: Path,
) -> list[str]:
    is_baseline = method_key == "baseline"
    module_kind = "baseline" if is_baseline else "spec"
    module = f"src.evaluation.gen_{module_kind}_answer_{dataset}"
    checkpoint = {
        "baseline": args.baseline_model,
        "medusa": args.medusa_model,
        "ours": args.ours_model,
    }[method_key]
    command = [
        args.python,
        "-m",
        module,
        "--base-model-path",
        args.base_model,
        "--spec-model-path",
        checkpoint,
        "--model-id",
        args.model_id,
        "--answer-file",
        str(output_file),
        "--temperature",
        str(args.temperature),
        "--max-new-token",
        str(args.max_new_token),
    ]
    command.extend(dataset_args(dataset, Path(args.bench_dir).resolve(), repo_root))
    if dataset == "sqa":
        command.extend(["--warmup-runs", str(args.warmup_runs)])
    if not is_baseline:
        command.extend(
            [
                "--depth",
                str(args.depth),
                "--top-k",
                str(args.top_k),
                "--total-token",
                str(args.total_token),
                "--num-q",
                str(args.num_q),
            ]
        )
        command.append("--use-medusa=True" if method_key == "medusa" else "--use-ours=True")
    if args.question_begin is not None:
        command.extend(["--question-begin", str(args.question_begin)])
    if args.question_end is not None:
        command.extend(["--question-end", str(args.question_end)])
    return command


def printable_command(command: Iterable[str]) -> str:
    return " ".join(shlex.quote(part) for part in command)


def run_command(
    command: list[str],
    log_file: Path,
    cwd: Path,
    verbose: bool,
    status_label: str,
    bench_dir: Path,
) -> None:
    log_file.parent.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["PYTHONPATH"] = str(cwd) + os.pathsep + env.get("PYTHONPATH", "")
    local_hf_cache = bench_dir / "huggingface_cache"
    if local_hf_cache.is_dir():
        env["HF_HOME"] = str(local_hf_cache)
        env["HF_HUB_CACHE"] = str(local_hf_cache / "hub")
        env["HUGGINGFACE_HUB_CACHE"] = str(local_hf_cache / "hub")
        env["HF_DATASETS_CACHE"] = str(local_hf_cache / "datasets")
    with log_file.open("w", encoding="utf-8") as log:
        log.write("$ " + printable_command(command) + "\n\n")
        log.flush()
        common_options = {
            "cwd": cwd,
            "env": env,
            "stderr": subprocess.STDOUT,
            "text": True,
            "encoding": "utf-8",
            "errors": "replace",
        }
        if verbose:
            process = subprocess.Popen(command, stdout=subprocess.PIPE, bufsize=1, **common_options)
            assert process.stdout is not None
            for line in process.stdout:
                print(line, end="", flush=True)
                log.write(line)
            return_code = process.wait()
        else:
            process = subprocess.Popen(command, stdout=log, **common_options)
            start = time.monotonic()
            while process.poll() is None:
                elapsed = int(time.monotonic() - start)
                print(f"\r  {status_label} - {elapsed}s elapsed", end="", flush=True)
                time.sleep(1)
            return_code = process.returncode
            elapsed = int(time.monotonic() - start)
            print(f"\r  {status_label} - finished in {elapsed}s" + " " * 16)
    if return_code:
        raise subprocess.CalledProcessError(return_code, command)


def first_text(value: object) -> str | None:
    if isinstance(value, str) and value.strip():
        return value.strip()
    if isinstance(value, list):
        for item in value:
            result = first_text(item)
            if result:
                return result
    return None


def output_previews(path: Path, max_chars: int, limit: int) -> list[tuple[str, str]]:
    previews: list[tuple[str, str]] = []
    with path.open("r", encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            item = json.loads(line)
            for choice in item.get("choices", []):
                preview = first_text(choice.get("turns"))
                if preview:
                    preview = " ".join(preview.split())
                    if len(preview) > max_chars:
                        preview = preview[: max_chars - 1].rstrip() + "…"
                    previews.append((str(item.get("question_id", "?")), preview))
                    break
            if len(previews) >= limit:
                break
    return previews or [("?", "(no textual output found)")]


def render_ansi_image(image: object, width: int) -> None:
    rgb = image.convert("RGB")
    height = max(2, round(rgb.height / max(rgb.width, 1) * width))
    if height % 2:
        height += 1
    rgb = rgb.resize((width, height))
    pixels = rgb.load()
    for y in range(0, height, 2):
        parts = []
        for x in range(width):
            upper = pixels[x, y]
            lower = pixels[x, y + 1]
            parts.append(
                f"\033[38;2;{upper[0]};{upper[1]};{upper[2]}m"
                f"\033[48;2;{lower[0]};{lower[1]};{lower[2]}m▀"
            )
        print("".join(parts) + "\033[0m")


def show_sqa_inputs(
    answer_file: Path,
    repo_root: Path,
    bench_dir: Path,
    output_dir: Path,
    limit: int,
    image_width: int,
    render_images: bool,
) -> None:
    question_ids = [qid for qid, _ in output_previews(answer_file, 1, limit)]
    scienceqa_root = repo_root / "src" / "data" / "scienceqa"
    problems = json.loads((scienceqa_root / "problems.json").read_text(encoding="utf-8"))
    splits = json.loads((scienceqa_root / "pid_splits.json").read_text(encoding="utf-8"))
    locations = {}
    for split_name in ("train", "val", "test"):
        dataset_split = "validation" if split_name == "val" else split_name
        for index, qid in enumerate(splits[split_name]):
            locations[str(qid)] = (dataset_split, index)

    from datasets import load_dataset

    cache_dir = bench_dir / "huggingface_cache" / "datasets"
    dataset = load_dataset(
        "derek-thomas/ScienceQA",
        cache_dir=str(cache_dir) if cache_dir.is_dir() else None,
    )
    image_dir = output_dir / "input_images"
    image_dir.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 72)
    print("MULTIMODAL INPUT")
    print("=" * 72)
    for number, qid in enumerate(question_ids, 1):
        if qid not in locations or qid not in problems:
            print(f"\nSample {number}: unable to locate ScienceQA question {qid}")
            continue
        split_name, index = locations[qid]
        image = dataset[split_name][index]["image"]
        image_path = image_dir / f"scienceqa_{qid}.png"
        image.save(image_path)
        problem = problems[qid]

        print(f"\nSample {number} / question_id={qid}")
        if render_images and sys.stdout.isatty():
            chafa = shutil.which("chafa")
            if chafa:
                subprocess.run(
                    [chafa, "--size", f"{image_width}x", str(image_path)],
                    check=False,
                )
            else:
                render_ansi_image(image, image_width)
        else:
            print(f"Image saved to: {image_path}")
        print(f"Question: {problem['question']}")
        print("Options:")
        for option, choice in zip("ABCDE", problem["choices"]):
            print(f"  ({option}) {choice}")
    print("\n" + "=" * 72)


def live_table(dataset: str, metrics_by_method: dict[str, dict[str, object]]) -> str:
    baseline = metrics_by_method.get("baseline")
    baseline_speed = float(baseline["tokens_per_second"]) if baseline else None
    complete = len(metrics_by_method) == len(METHODS)
    fastest = (
        max(metrics_by_method, key=lambda key: float(metrics_by_method[key]["tokens_per_second"]))
        if complete
        else None
    )
    lines = [
        f"\nSpeed comparison - {DATASET_NAMES[dataset]}",
        "+----------+------------------+---------+---------+",
        "| Method   | Speed (tokens/s) | Speedup | Result  |",
        "+----------+------------------+---------+---------+",
    ]
    for method_key, method_name in METHODS:
        metrics = metrics_by_method.get(method_key)
        if metrics is None:
            speed_text, speedup_text, result = "pending", "-", "-"
        else:
            speed = float(metrics["tokens_per_second"])
            speed_text = f"{speed:.2f}"
            speedup_text = f"{speed / baseline_speed:.2f}x" if baseline_speed else "-"
            result = "FASTEST" if method_key == fastest else ""
        lines.append(
            f"| {method_name:<8} | {speed_text:>16} | {speedup_text:>7} | {result:<7} |"
        )
    lines.append("+----------+------------------+---------+---------+")
    if fastest is not None:
        fastest_name = dict(METHODS)[fastest]
        fastest_speed = float(metrics_by_method[fastest]["tokens_per_second"])
        lines.append(f"Fastest: {fastest_name} at {fastest_speed:.2f} tokens/s")
    return "\n".join(lines)


def run_all(args: argparse.Namespace, output_dir: Path, repo_root: Path) -> None:
    total = len(METHODS) * len(args.datasets)
    completed = 0
    print("\n" + "=" * 72)
    title = args.display_name or args.base_model
    print(f"Inference Speed Showdown: {title}")
    print("Baseline vs Medusa vs Ours")
    print("=" * 72)
    for dataset_index, dataset in enumerate(args.datasets, 1):
        print(
            f"\nDataset {dataset_index}/{len(args.datasets)}: {DATASET_NAMES[dataset]}\n"
            + "-" * 72
        )
        live_metrics: dict[str, dict[str, object]] = {}
        for method_key, method_name in METHODS:
            completed += 1
            output_file = answer_path(output_dir, dataset, method_key)
            command = build_command(args, method_key, dataset, output_file, repo_root)
            print(f"\n[{completed}/{total}] Running {method_name} ...", flush=True)
            if args.dry_run:
                print(f"$ {printable_command(command)}")
                continue
            output_file.parent.mkdir(parents=True, exist_ok=True)
            if output_file.exists():
                if not args.overwrite:
                    raise FileExistsError(
                        f"{output_file} already exists; use --overwrite or --summarize-only"
                    )
                output_file.unlink()
            run_command(
                command,
                log_path(output_dir, dataset, method_key),
                repo_root,
                args.verbose,
                f"Running {method_name}",
                Path(args.bench_dir).resolve(),
            )
            metrics = read_metrics(output_file)
            live_metrics[method_key] = metrics
            if dataset == "sqa" and method_key == "baseline" and not args.no_image_preview:
                show_sqa_inputs(
                    output_file,
                    repo_root,
                    Path(args.bench_dir).resolve(),
                    output_dir,
                    args.preview_samples,
                    args.image_width,
                    True,
                )
            print(f"Generated outputs ({method_name}):")
            for qid, preview in output_previews(
                output_file, args.preview_chars, args.preview_samples
            ):
                print(f"  [{qid}] {preview}")
            print(
                f"Completed {method_name}: {float(metrics['tokens_per_second']):.2f} tokens/s "
                f"({metrics['tokens']} tokens in {float(metrics['seconds']):.2f}s)"
            )
        if not args.dry_run:
            print(live_table(dataset, live_metrics))


def numeric_values(value: object, field: str, location: str) -> list[float]:
    if isinstance(value, (int, float)):
        return [float(value)]
    if isinstance(value, list) and all(isinstance(item, (int, float)) for item in value):
        return [float(item) for item in value]
    raise ValueError(f"{location}: {field!r} must be a number or a list of numbers")


def read_metrics(path: Path) -> dict[str, float | int | None]:
    tokens = 0.0
    seconds = 0.0
    acceptance: list[float] = []
    samples = 0
    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            item = json.loads(line)
            choices = item.get("choices")
            if not isinstance(choices, list) or not choices:
                raise ValueError(f"{path}:{line_number}: missing non-empty 'choices'")
            for choice_number, choice in enumerate(choices):
                location = f"{path}:{line_number}:choice[{choice_number}]"
                choice_tokens = numeric_values(choice.get("new_tokens"), "new_tokens", location)
                choice_times = numeric_values(choice.get("wall_time"), "wall_time", location)
                if len(choice_tokens) != len(choice_times):
                    raise ValueError(f"{location}: new_tokens and wall_time lengths differ")
                tokens += sum(choice_tokens)
                seconds += sum(choice_times)
                if "acceptance_length" in choice:
                    acceptance.extend(
                        numeric_values(choice["acceptance_length"], "acceptance_length", location)
                    )
                samples += len(choice_tokens)
    if samples == 0 or seconds <= 0:
        raise ValueError(f"{path}: no valid timed generations found")
    return {
        "samples": samples,
        "tokens": int(tokens),
        "seconds": seconds,
        "tokens_per_second": tokens / seconds,
        "acceptance_length": sum(acceptance) / len(acceptance) if acceptance else None,
    }


def collect_rows(args: argparse.Namespace, output_dir: Path) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    totals = {
        key: {"samples": 0, "tokens": 0, "seconds": 0.0, "acceptance": []}
        for key, _ in METHODS
    }
    for dataset in args.datasets:
        metrics_by_method = {
            key: read_metrics(answer_path(output_dir, dataset, key)) for key, _ in METHODS
        }
        baseline_speed = float(metrics_by_method["baseline"]["tokens_per_second"])
        for method_key, method_name in METHODS:
            metrics = metrics_by_method[method_key]
            row = {
                "dataset": DATASET_NAMES[dataset],
                "method": method_name,
                **metrics,
                "speedup": float(metrics["tokens_per_second"]) / baseline_speed,
            }
            rows.append(row)
            total = totals[method_key]
            total["samples"] += int(metrics["samples"])
            total["tokens"] += int(metrics["tokens"])
            total["seconds"] += float(metrics["seconds"])
            if metrics["acceptance_length"] is not None:
                total["acceptance"].append(float(metrics["acceptance_length"]))

    overall_baseline_speed = totals["baseline"]["tokens"] / totals["baseline"]["seconds"]
    for method_key, method_name in METHODS:
        total = totals[method_key]
        speed = total["tokens"] / total["seconds"]
        rows.append(
            {
                "dataset": "Overall",
                "method": method_name,
                "samples": total["samples"],
                "tokens": total["tokens"],
                "seconds": total["seconds"],
                "tokens_per_second": speed,
                "speedup": speed / overall_baseline_speed,
                "acceptance_length": (
                    sum(total["acceptance"]) / len(total["acceptance"])
                    if total["acceptance"]
                    else None
                ),
            }
        )
    return rows


def markdown_table(rows: list[dict[str, object]]) -> str:
    lines = [
        "| Dataset | Method | Samples | Tokens | Time (s) | Speed (tokens/s) | Speedup | Avg. acceptance |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        acceptance = row["acceptance_length"]
        acceptance_text = "-" if acceptance is None else f"{float(acceptance):.2f}"
        lines.append(
            "| {dataset} | {method} | {samples} | {tokens} | {seconds:.2f} | "
            "{tokens_per_second:.2f} | {speedup:.2f}x | {acceptance} |".format(
                **row, acceptance=acceptance_text
            )
        )
    return "\n".join(lines)


def comparison_table(rows: list[dict[str, object]]) -> str:
    datasets: list[str] = []
    grouped: dict[str, dict[str, dict[str, object]]] = {}
    for row in rows:
        dataset = str(row["dataset"])
        if dataset not in grouped:
            datasets.append(dataset)
            grouped[dataset] = {}
        grouped[dataset][str(row["method"])] = row

    lines = [
        "| Dataset | Baseline | Medusa | **Ours** | Fastest |",
        "|---|---:|---:|---:|---|",
    ]
    for dataset in datasets:
        method_rows = grouped[dataset]
        fastest = max(
            ("Baseline", "Medusa", "Ours"),
            key=lambda name: float(method_rows[name]["tokens_per_second"]),
        )
        cells = []
        for method in ("Baseline", "Medusa", "Ours"):
            row = method_rows[method]
            value = f"{float(row['tokens_per_second']):.2f} tokens/s ({float(row['speedup']):.2f}x)"
            cells.append(f"**{value}**" if method == "Ours" else value)
        lines.append(f"| {dataset} | {cells[0]} | {cells[1]} | {cells[2]} | {fastest} |")
    return "\n".join(lines)


def terminal_comparison_table(rows: list[dict[str, object]]) -> str:
    datasets: list[str] = []
    grouped: dict[str, dict[str, dict[str, object]]] = {}
    for row in rows:
        dataset = str(row["dataset"])
        if dataset not in grouped:
            datasets.append(dataset)
            grouped[dataset] = {}
        grouped[dataset][str(row["method"])] = row

    headers = ["Dataset", "Baseline", "Medusa", "OURS", "Fastest"]
    table_rows: list[list[str]] = []
    for dataset in datasets:
        method_rows = grouped[dataset]
        fastest = max(
            ("Baseline", "Medusa", "Ours"),
            key=lambda name: float(method_rows[name]["tokens_per_second"]),
        )
        values = []
        for method in ("Baseline", "Medusa", "Ours"):
            row = method_rows[method]
            values.append(
                f"{float(row['tokens_per_second']):.2f} tokens/s "
                f"({float(row['speedup']):.2f}x)"
            )
        table_rows.append([dataset, *values, fastest])

    widths = [
        max(len(headers[index]), *(len(row[index]) for row in table_rows))
        for index in range(len(headers))
    ]
    divider = "+" + "+".join("-" * (width + 2) for width in widths) + "+"

    def format_row(values: list[str]) -> str:
        return "| " + " | ".join(
            value.ljust(widths[index]) for index, value in enumerate(values)
        ) + " |"

    lines = [divider, format_row(headers), divider]
    lines.extend(format_row(row) for row in table_rows)
    lines.append(divider)
    return "\n".join(lines)


def write_summaries(rows: list[dict[str, object]], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    comparison = comparison_table(rows)
    details = markdown_table(rows)
    metadata = (
        "# Inference speed comparison\n\n"
        "Speed is computed as total generated tokens divided by total wall-clock generation "
        "time. Speedup is relative to Baseline on the same dataset.\n\n"
        "## At-a-glance comparison\n\n"
    )
    report = metadata + comparison + "\n\n## Detailed measurements\n\n" + details + "\n"
    (output_dir / "summary.md").write_text(report, encoding="utf-8")
    with (output_dir / "summary.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    (output_dir / "summary.json").write_text(
        json.dumps(rows, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print("\n" + "=" * 72)
    print("FINAL INFERENCE SPEED COMPARISON")
    print("=" * 72)
    print("\n" + terminal_comparison_table(rows))
    print("\nEvery speed is total generated tokens / total generation time.")
    print(f"\nSaved: {output_dir / 'summary.md'}")
    print(f"Saved: {output_dir / 'summary.csv'}")
    print(f"Saved: {output_dir / 'summary.json'}")


def main() -> int:
    args = parse_args()
    repo_root = Path(__file__).resolve().parent
    output_dir = Path(args.output_dir).resolve()
    try:
        if not args.summarize_only:
            run_all(args, output_dir, repo_root)
        if args.dry_run:
            print("\nDry run complete; no inference or summary files were produced.")
            return 0
        rows = collect_rows(args, output_dir)
        write_summaries(rows, output_dir)
    except (FileNotFoundError, FileExistsError, ValueError, subprocess.CalledProcessError) as exc:
        print(f"\nERROR: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
