"""Fine-tune with LoRA (any device) or QLoRA (4-bit base weights, CUDA GPU).

python -m ftlab.train --config configs/lora_cpu.yaml
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
import yaml
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    BitsAndBytesConfig,
    Trainer,
    TrainerCallback,
    TrainingArguments,
    set_seed,
)

from . import data, modeling, prompts


def encode(tokenizer, example: dict) -> dict:
    """Prompt + JSON + end-of-turn. Only the JSON and end-of-turn count toward the loss."""
    prompt = tokenizer(prompts.render(tokenizer, example["text"]), add_special_tokens=False).input_ids
    answer = tokenizer(
        prompts.target_json(example["target"]) + tokenizer.eos_token, add_special_tokens=False
    ).input_ids
    return {"input_ids": prompt + answer, "labels": [-100] * len(prompt) + answer}


class Collator:
    def __init__(self, pad_token_id: int):
        self.pad = pad_token_id

    def __call__(self, rows: list[dict]) -> dict[str, torch.Tensor]:
        width = max(len(r["input_ids"]) for r in rows)

        def pad(values, fill):
            return values + [fill] * (width - len(values))

        return {
            "input_ids": torch.tensor([pad(r["input_ids"], self.pad) for r in rows]),
            "attention_mask": torch.tensor([pad([1] * len(r["input_ids"]), 0) for r in rows]),
            "labels": torch.tensor([pad(r["labels"], -100) for r in rows]),
        }


class AnswerLossTrainer(Trainer):
    """Same cross-entropy as the default loss, without the wasted work.

    Only about one token in ten is part of the answer, but the default computes logits over
    Qwen's 151k-token vocabulary for the whole prompt. Skipping those cuts step time on a CPU.
    """

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        base = self.accelerator.unwrap_model(model).get_base_model()
        hidden = base.model(
            input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"]
        ).last_hidden_state
        labels = inputs["labels"][:, 1:]
        keep = labels != -100
        logits = base.lm_head(hidden[:, :-1][keep]).float()
        loss = torch.nn.functional.cross_entropy(logits, labels[keep], reduction="sum")
        loss = loss / (keep.sum() if num_items_in_batch is None else num_items_in_batch)
        return (loss, {"loss": loss}) if return_outputs else loss


class SaveLog(TrainerCallback):
    """Write the loss curve as it happens, so an interrupted run still leaves a record."""

    def __init__(self, path: Path):
        self.path = path

    def on_log(self, args, state, control, **kwargs):
        self.path.write_text(json.dumps(state.log_history, indent=1))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--max-steps", type=int, default=-1, help="stop early, for a smoke test")
    parser.add_argument("--out", type=Path, help="override output_dir")
    parser.add_argument("--resume", action="store_true", help="continue from the last checkpoint")
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    out = args.out or Path(cfg["output_dir"])
    out.mkdir(parents=True, exist_ok=True)
    set_seed(cfg["seed"])

    dev = modeling.device()
    dtype = modeling.dtype(dev)
    qlora = cfg.get("load_in_4bit", False)
    if qlora and dev != "cuda":
        raise SystemExit("QLoRA needs a CUDA GPU. Use configs/lora_cpu.yaml here.")
    tokenizer = modeling.load_tokenizer(cfg["model"], cfg.get("revision"))
    kwargs = {}
    if qlora:
        kwargs = {
            "quantization_config": BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=dtype,
            ),
            "device_map": {"": 0},
        }
    model = AutoModelForCausalLM.from_pretrained(
        cfg["model"], revision=cfg.get("revision"), dtype=dtype, **kwargs
    )
    if qlora:
        model = prepare_model_for_kbit_training(model)
    model = get_peft_model(
        model,
        LoraConfig(
            task_type="CAUSAL_LM",
            r=cfg["lora_r"],
            lora_alpha=cfg["lora_alpha"],
            lora_dropout=cfg["lora_dropout"],
            target_modules=cfg["target_modules"],
        ),
    )
    trainable, total = model.get_nb_trainable_parameters()
    print(f"trainable parameters: {trainable:,} of {total:,} ({trainable / total:.2%})")

    train = [encode(tokenizer, e) for e in data.load(cfg["train_file"])]
    val = [encode(tokenizer, e) for e in data.load(cfg["val_file"])]
    trainer = AnswerLossTrainer(
        model=model,
        args=TrainingArguments(
            output_dir=str(out / "checkpoints"),
            num_train_epochs=cfg["epochs"],
            max_steps=args.max_steps,
            per_device_train_batch_size=cfg["batch_size"],
            per_device_eval_batch_size=cfg["batch_size"],
            gradient_accumulation_steps=cfg["grad_accum"],
            learning_rate=float(cfg["learning_rate"]),
            lr_scheduler_type="cosine",
            warmup_steps=cfg["warmup_steps"],
            logging_steps=cfg["logging_steps"],
            eval_strategy="steps",
            eval_steps=cfg["eval_steps"],
            save_strategy="steps",
            save_steps=cfg["eval_steps"],
            save_total_limit=1,
            bf16=dtype == torch.bfloat16,
            fp16=dtype == torch.float16,
            use_cpu=dev == "cpu",
            seed=cfg["seed"],
            report_to="none",
            remove_unused_columns=False,
            label_names=["labels"],
            dataloader_pin_memory=dev == "cuda",
        ),
        train_dataset=train,
        eval_dataset=val,
        data_collator=Collator(tokenizer.pad_token_id),
        callbacks=[SaveLog(out / "log_history.json")],
    )
    start = time.time()
    trainer.train(resume_from_checkpoint=args.resume or None)
    minutes = (time.time() - start) / 60
    model.save_pretrained(out / "adapter")
    (out / "run.json").write_text(
        json.dumps(
            {
                "config": cfg,
                "method": "QLoRA" if qlora else "LoRA",
                "device": torch.cuda.get_device_name()
                if dev == "cuda"
                else f"{dev} ({torch.get_num_threads()} threads)",
                "dtype": str(dtype).removeprefix("torch."),
                "train_examples": len(train),
                "optimizer_steps": trainer.state.global_step,
                "trainable_parameters": trainable,
                "total_parameters": total,
                "minutes": round(minutes, 1),
                "resumed": args.resume,
                "torch": torch.__version__,
            },
            indent=1,
        )
    )
    print(f"trained {trainer.state.global_step} steps in {minutes:.1f} min; adapter in {out / 'adapter'}")


if __name__ == "__main__":
    main()
