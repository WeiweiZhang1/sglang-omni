from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path
from typing import Any


def _load_json(path: Path) -> dict[str, Any]:
    with path.open() as f:
        return json.load(f)


def _gpu_inventory() -> list[dict[str, str]]:
    query = "index,name,compute_cap,memory.total"
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                f"--query-gpu={query}",
                "--format=csv,noheader,nounits",
            ],
            text=True,
        )
    except Exception:
        return []

    rows = []
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) == 4:
            rows.append(
                {
                    "index": parts[0],
                    "name": parts[1],
                    "compute_capability": parts[2],
                    "memory_total_mb": parts[3],
                }
            )
    return rows


def _pick_metric(report: dict[str, Any], names: tuple[str, ...]) -> float | None:
    queue = [report]
    while queue:
        cur = queue.pop(0)
        for name in names:
            value = cur.get(name)
            if isinstance(value, (int, float)):
                return float(value)
            if isinstance(value, dict):
                queue.append(value)
        for value in cur.values():
            if isinstance(value, dict):
                queue.append(value)
    return None


def build_summary(args: argparse.Namespace) -> dict[str, Any]:
    bf16 = _load_json(Path(args.bf16_report))
    quant = _load_json(Path(args.quant_report))

    bf16_wer = _pick_metric(bf16, ("wer_corpus", "wer", "word_error_rate"))
    quant_wer = _pick_metric(quant, ("wer_corpus", "wer", "word_error_rate"))
    wer_delta = None
    if isinstance(bf16_wer, (int, float)) and isinstance(quant_wer, (int, float)):
        wer_delta = quant_wer - bf16_wer

    summary = {
        "hardware": _gpu_inventory(),
        "model": {
            "bf16": args.bf16_model,
            "quantized": args.quant_model,
            "quantization": "AutoRound MXFP4 experts + MXFP8 dense",
        },
        "reports": {
            "bf16": str(Path(args.bf16_report).resolve()),
            "quantized": str(Path(args.quant_report).resolve()),
        },
        "metrics": {
            "bf16_wer": bf16_wer,
            "quantized_wer": quant_wer,
            "wer_delta": wer_delta,
            "max_allowed_wer_delta": args.max_wer_delta,
        },
    }

    if wer_delta is not None and wer_delta > args.max_wer_delta:
        summary["status"] = "fail"
    else:
        summary["status"] = "pass"
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Summarize B200 Qwen3-Omni AutoRound MXFP benchmark results."
    )
    parser.add_argument("--bf16-model", required=True)
    parser.add_argument("--quant-model", required=True)
    parser.add_argument("--bf16-report", required=True)
    parser.add_argument("--quant-report", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--max-wer-delta", type=float, default=0.03)
    args = parser.parse_args()

    summary = build_summary(args)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0 if summary["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
