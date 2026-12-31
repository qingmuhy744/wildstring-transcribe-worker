#!/usr/bin/env python3
"""Compare a stored baseline with local PP-OCRv5 recognition on cropped text lines."""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import defaultdict
from collections.abc import Callable
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from statistics import median, quantiles
from time import perf_counter

MODEL_NAME = "PP-OCRv5_mobile_rec"


@dataclass(frozen=True)
class Sample:
    image: Path
    ground_truth: str
    baseline_text: str
    category: str


def read_manifest(path: Path) -> list[Sample]:
    samples = []
    with path.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            location = f"{path}:{number}"
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{location}: {exc.msg}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{location}: expected a JSON object")
            for key in ("image", "ground_truth", "baseline_text", "category"):
                value = row.get(key)
                if not isinstance(value, str) or (key != "baseline_text" and not value.strip()):
                    raise ValueError(f"{location}: missing or invalid {key}")
            image = path.parent / row["image"]
            if not image.is_file():
                raise ValueError(f"{location}: image not found: {image}")
            samples.append(
                Sample(image, row["ground_truth"], row["baseline_text"], row["category"])
            )
    return samples


def edit_distance(reference: str, text: str) -> int:
    """Character-level Levenshtein distance without case, punctuation or whitespace folding."""
    previous = list(range(len(text) + 1))
    for i, expected in enumerate(reference, 1):
        current = [i]
        for j, actual in enumerate(text, 1):
            current.append(
                min(current[-1] + 1, previous[j] + 1, previous[j - 1] + (actual != expected))
            )
        previous = current
    return previous[-1]


@dataclass(frozen=True)
class Measurement:
    characters: int
    baseline_errors: int
    model_errors: int | None
    latency_ms: float | None


def summarize(rows: list[Measurement]) -> dict:
    characters = sum(row.characters for row in rows)
    baseline = [row.baseline_errors for row in rows]
    model = [row.model_errors for row in rows if row.model_errors is not None]
    times = [row.latency_ms for row in rows if row.latency_ms is not None]
    p50 = median(times) if times else None
    p95 = quantiles(times, n=20, method="inclusive")[-1] if len(times) > 1 else p50
    return {
        "samples": len(rows),
        "characters": characters,
        "baseline_cer": sum(baseline) / characters if baseline else None,
        "baseline_exact_match": baseline.count(0) / len(baseline) if baseline else None,
        "model_cer": sum(model) / characters if model else None,
        "model_exact_match": model.count(0) / len(model) if model else None,
        "latency_p50_ms": p50,
        "latency_p95_ms": p95,
    }


def evaluate(samples: list[Sample], recognize: Callable[[Path], str] | None) -> dict:
    rows = []
    categories = defaultdict(list)
    for sample in samples:
        errors = latency = None
        if recognize is not None:
            start = perf_counter()
            text = recognize(sample.image)
            latency = (perf_counter() - start) * 1000
            errors = edit_distance(sample.ground_truth, text)
        row = Measurement(
            len(sample.ground_truth),
            edit_distance(sample.ground_truth, sample.baseline_text),
            errors,
            latency,
        )
        rows.append(row)
        categories[sample.category].append(row)
    return {
        "overall": summarize(rows),
        "by_category": {category: summarize(group) for category, group in categories.items()},
    }


def run_model(samples: list[Sample], model_dir: Path, device: str) -> dict:
    if not model_dir.is_dir():
        raise ValueError(f"Local {MODEL_NAME} inference directory not found: {model_dir}")
    os.environ["PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK"] = "True"
    try:
        import paddle
        from paddleocr import TextRecognition
    except ImportError as exc:
        raise RuntimeError(
            "Install paddleocr 3.x and paddlepaddle 3.x (paddlepaddle-gpu for CUDA) "
            f"in the OCR environment or use --dry-run. Import failed: {exc}"
        ) from exc

    model = TextRecognition(model_name=MODEL_NAME, model_dir=str(model_dir), device=device)

    def recognize(image: Path) -> str:
        (result,) = model.predict(input=str(image), batch_size=1)
        return result["rec_text"]

    report = evaluate(samples, recognize)
    if sys.platform in ("linux", "darwin"):
        import resource

        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        report["peak_rss_mib"] = rss / (1024**2 if sys.platform == "darwin" else 1024)
    elif sys.platform == "win32":
        with suppress(ImportError):
            import psutil

            report["peak_rss_mib"] = psutil.Process().memory_info().peak_wset / 1024**2
    if device.startswith("gpu:"):
        peak = paddle.device.cuda.max_memory_allocated(device)
        report["peak_vram_mib"] = peak / 1024**2 if peak else None
    return report


def markdown(report: dict) -> str:
    def metric(value: float | None, fmt: str = ".2%") -> str:
        return "未测" if value is None else format(value, fmt)

    mode = "dry-run，仅计算基线" if report["dry_run"] else report["device"]
    lines = [
        f"# {MODEL_NAME} 手写行评测",
        "",
        f"运行模式为 {mode}。" if report["overall"]["samples"] else "清单为空，未执行推理。",
        "",
        "| 类别 | 行数 | 真值字符数 | 基线 CER | 模型 CER | 基线完全匹配率 | 模型完全匹配率 | P50 (ms) | P95 (ms) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for category, stats in [("总体", report["overall"]), *report["by_category"].items()]:
        label = " ".join(category.splitlines()).replace("|", r"\|")
        lines.append(
            f"| {label} | {stats['samples']} | {stats['characters']} | "
            f"{metric(stats['baseline_cer'])} | {metric(stats['model_cer'])} | "
            f"{metric(stats['baseline_exact_match'])} | {metric(stats['model_exact_match'])} | "
            f"{metric(stats['latency_p50_ms'], '.2f')} | {metric(stats['latency_p95_ms'], '.2f')} |"
        )
    lines.extend(
        [
            "",
            f"- 进程峰值 RSS (MiB) 为 {metric(report['peak_rss_mib'], '.2f')}",
            f"- Paddle CUDA 张量峰值显存 (MiB) 为 {metric(report['peak_vram_mib'], '.2f')}",
            "",
            "CER 为逐行编辑距离之和除以真值字符总数。完全匹配按行计算，保留空格、标点和大小写。",
            "延迟统计单张图片的 predict 调用，包含首张图片和读图时间，排除模型初始化。",
            "",
        ]
    )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True, help="UTF-8 JSONL file")
    parser.add_argument(
        "--output-dir", type=Path, required=True, help="Write report.md and report.json here"
    )
    parser.add_argument("--device", default="cpu", help="cpu (default) or gpu:N")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--dry-run", action="store_true", help="Check inputs and score the baseline only"
    )
    mode.add_argument("--model-dir", type=Path, help=f"Local {MODEL_NAME} inference directory")
    args = parser.parse_args(argv)
    if not re.fullmatch(r"cpu|gpu:[0-9]+", args.device):
        parser.error("--device must be cpu or gpu:N")
    try:
        samples = read_manifest(args.manifest)
        report = {
            "model": MODEL_NAME,
            "dry_run": args.dry_run,
            "device": None if args.dry_run or not samples else args.device,
            "peak_rss_mib": None,
            "peak_vram_mib": None,
        }
        if args.dry_run or not samples:
            report.update(evaluate(samples, None))
        else:
            report.update(run_model(samples, args.model_dir, args.device))
        args.output_dir.mkdir(parents=True, exist_ok=True)
        (args.output_dir / "report.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        (args.output_dir / "report.md").write_text(markdown(report), encoding="utf-8")
    except (ValueError, OSError, RuntimeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
