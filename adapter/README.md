---
base_model: Qwen/Qwen3-0.6B
library_name: peft
pipeline_tag: text-generation
tags:
- lora
---

LoRA adapter for Qwen3-0.6B that extracts structured JSON from chat messages about video games.
Trained with `configs/lora_cpu.yaml` on 1,200 examples from ViGGO (CC BY-SA 4.0).
It expects the prompt in `src/ftlab/prompts.py`. Results and limits are in the main README.
