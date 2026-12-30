"""Run one system over the held-out test set and save every raw output.

    python -m ftlab.evaluate --system base
    python -m ftlab.evaluate --system few_shot
    python -m ftlab.evaluate --system lora --adapter adapter
    python -m ftlab.report                      # scores the saved outputs

Accuracy uses batches. Latency is a separate pass, one message at a time, because that is
what a user of the model would wait for. An interrupted run picks up where it stopped.
"""

from __future__ import annotations

import argparse
import json
import platform
from pathlib import Path

import torch

from . import data, modeling, prompts
from .metrics import LABELS


def cpu_name() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--system", choices=list(LABELS), required=True)
    parser.add_argument("--adapter", type=Path, help="LoRA adapter folder, for --system lora")
    parser.add_argument("--test-file", type=Path, default=Path("data/test.jsonl"))
    parser.add_argument(
        "--train-file", type=Path, default=Path("data/train.jsonl"), help="source of the few-shot examples"
    )
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--shots", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--latency-n", type=int, default=30)
    parser.add_argument("--limit", type=int, help="only the first N test examples, for a smoke test")
    args = parser.parse_args()
    if (args.system == "lora") != bool(args.adapter):
        parser.error("--adapter goes with --system lora")

    examples = data.load(args.test_file)[: args.limit]
    shots = prompts.pick_shots(data.load(args.train_file), args.shots) if args.system == "few_shot" else None
    tokenizer = modeling.load_tokenizer()
    model = modeling.load_model(adapter=args.adapter)

    def prompt(example: dict) -> str:
        return prompts.render(tokenizer, example["text"], shots)

    pred_path = args.out / "predictions" / f"{args.system}.jsonl"
    pred_path.parent.mkdir(parents=True, exist_ok=True)
    done = {row["id"] for row in data.load(pred_path)} if pred_path.exists() else set()
    todo = sorted((e for e in examples if e["id"] not in done), key=lambda e: len(e["text"]))
    with pred_path.open("a", encoding="utf-8") as f:
        for i in range(0, len(todo), args.batch_size):
            chunk = todo[i : i + args.batch_size]
            outputs = modeling.generate(model, tokenizer, [prompt(e) for e in chunk], args.max_new_tokens)
            for example, output in zip(chunk, outputs, strict=True):
                f.write(
                    json.dumps(
                        {"id": example["id"], "raw": output["raw"], "output_tokens": output["output_tokens"]},
                        ensure_ascii=False,
                    )
                    + "\n"
                )
            f.flush()
            print(f"{args.system}: {len(done) + i + len(chunk)}/{len(examples)}", flush=True)

    modeling.generate(model, tokenizer, [prompt(examples[0])], 8)  # warm up
    runs = [
        modeling.generate(model, tokenizer, [prompt(e)], args.max_new_tokens)[0]
        for e in examples[: args.latency_n]
    ]
    latency = {
        "hardware": torch.cuda.get_device_name()
        if torch.cuda.is_available()
        else f"{cpu_name()}, {torch.get_num_threads()} threads",
        "dtype": str(model.dtype).removeprefix("torch."),
        "runs": [{k: r[k] for k in ("seconds", "prompt_tokens", "output_tokens")} for r in runs],
    }
    lat_path = args.out / "latency" / f"{args.system}.json"
    lat_path.parent.mkdir(parents=True, exist_ok=True)
    lat_path.write_text(json.dumps(latency, indent=1))
    print(f"wrote {pred_path} and {lat_path}")


if __name__ == "__main__":
    main()
