#!/usr/bin/env python3
"""Run the short Qwen2.5-VL multimodal ViSpec presentation."""

from __future__ import annotations

import argparse
from pathlib import Path
import shlex
import subprocess
import sys


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Show 1-2 ScienceQA images with Qwen2.5-VL-7B-Instruct, then compare "
            "Baseline, Medusa and Ours."
        )
    )
    parser.add_argument("--asset-root", default="/data/vispec")
    parser.add_argument("--bench-dir")
    parser.add_argument("--output-dir", default="qwen_demo_results")
    parser.add_argument("--samples", type=int, choices=(1, 2), default=2)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-new-token", type=int, default=256)
    parser.add_argument("--warmup-runs", type=int, default=1)
    parser.add_argument("--image-width", type=int, default=56)
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--base-model")
    parser.add_argument("--medusa-model")
    parser.add_argument("--ours-model")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if args.max_new_token < 1:
        parser.error("--max-new-token must be positive")
    if args.warmup_runs < 0:
        parser.error("--warmup-runs must be non-negative")
    if args.image_width < 16:
        parser.error("--image-width must be at least 16")

    asset_root = Path(args.asset_root)
    args.bench_dir = args.bench_dir or str(asset_root / "bench_data")
    args.base_model = args.base_model or str(
        asset_root / "models" / "base" / "Qwen2.5-VL-7B-Instruct"
    )
    args.medusa_model = args.medusa_model or str(
        asset_root / "models" / "medusa" / "Qwen2.5-VL-7B-Instruct"
    )
    args.ours_model = args.ours_model or str(
        asset_root / "models" / "ours" / "ViSpec-Qwen2.5-VL-7B-Instruct"
    )
    return args


def printable(command: list[str]) -> str:
    return " ".join(shlex.quote(part) for part in command)


def validate_checkpoint(label: str, path: Path) -> list[str]:
    missing = []
    if not path.is_dir():
        return [f"{label}: missing directory {path}"]
    if not (path / "config.json").is_file():
        missing.append(f"{label}: missing {path / 'config.json'}")
    weight_names = (
        "model.safetensors",
        "pytorch_model.bin",
        "pytorch_model_fsdp.bin",
        "model.safetensors.index.json",
    )
    if not any((path / name).is_file() for name in weight_names):
        missing.append(f"{label}: no supported model weight found in {path}")
    return missing


def validate_assets(args: argparse.Namespace) -> None:
    missing = []
    missing.extend(validate_checkpoint("Qwen base model", Path(args.base_model)))
    missing.extend(validate_checkpoint("Qwen Medusa", Path(args.medusa_model)))
    missing.extend(validate_checkpoint("Qwen Ours", Path(args.ours_model)))
    dataset_cache = Path(args.bench_dir) / "huggingface_cache" / "datasets"
    if not dataset_cache.is_dir():
        missing.append(f"ScienceQA cache: missing directory {dataset_cache}")
    if missing:
        raise FileNotFoundError("Required assets are missing:\n  - " + "\n  - ".join(missing))


def build_command(args: argparse.Namespace, repo_root: Path) -> list[str]:
    command = [
        args.python,
        str(repo_root / "run_speed_benchmark.py"),
        "--base-model",
        args.base_model,
        "--baseline-model",
        args.ours_model,
        "--medusa-model",
        args.medusa_model,
        "--ours-model",
        args.ours_model,
        "--display-name",
        "Qwen2.5-VL-7B-Instruct",
        "--bench-dir",
        str(Path(args.bench_dir).resolve()),
        "--output-dir",
        str(Path(args.output_dir).resolve()),
        "--datasets",
        "sqa",
        "--question-begin",
        "0",
        "--question-end",
        str(args.samples),
        "--preview-samples",
        str(args.samples),
        "--image-width",
        str(args.image_width),
        "--temperature",
        str(args.temperature),
        "--max-new-token",
        str(args.max_new_token),
        "--warmup-runs",
        str(args.warmup_runs),
    ]
    if args.overwrite:
        command.append("--overwrite")
    if args.verbose:
        command.append("--verbose")
    return command


def main() -> int:
    args = parse_args()
    repo_root = Path(__file__).resolve().parent
    command = build_command(args, repo_root)
    print("\n" + "=" * 72)
    print("QWEN2.5-VL MULTIMODAL SPEED DEMO")
    print("ScienceQA image input | Baseline vs Medusa vs Ours")
    print("=" * 72)
    try:
        if args.dry_run:
            print("\n$ " + printable(command))
            print("\nDry run complete; no inference was executed.")
            return 0
        validate_assets(args)
        subprocess.run(command, cwd=repo_root, check=True)
    except (FileNotFoundError, subprocess.CalledProcessError) as exc:
        print(f"\nERROR: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
