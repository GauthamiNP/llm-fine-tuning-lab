# LLM Fine-Tuning Laboratory

Fine-tuning a small open-weight model, Qwen3-0.6B, to turn chat messages about video games into structured JSON, and measuring what the fine-tuning bought.

![Results dashboard](docs/dashboard.png)

**Message:** "Payday 2 is a role-playing first person shooter that was released on a ton of different platforms, including PlayStation, Xbox, Nintendo Switch, and PC, basically everything but Mac and Linux. You can get it on Steam."

**Expected output:**

```json
{"intent": "inform", "name": "Payday 2", "genres": ["role-playing", "shooter"], "player_perspective": ["first person"],
 "platforms": ["PlayStation", "Xbox", "Nintendo Switch", "PC"], "available_on_steam": true,
 "has_linux_release": false, "has_mac_release": false}
```

## Results

All three systems answered the same 300 held-out messages.

| | Base, zero-shot | Base, 5-shot | Fine-tuned (LoRA) |
|---|---|---|---|
| Exact match (every field right) | 0.0% | 0.3% | **84.3%** (95% interval 80.3 to 88.3) |
| Exact match, ignoring intent | 0.0% | 4.3% | **86.3%** |
| Field F1 | 29.8% | 46.3% | **96.6%** (95% interval 95.6 to 97.6) |
| Schema compliance (Pydantic) | 0.0% | 80.3% | **98.7%** |
| Valid JSON | 96.7% | 100% | 100% |
| Median time per message | 7.8 s | 2.4 s | **1.8 s** |

Accuracy uses all 300 messages. Latency was measured on 30 of them, one at a time, on 4 threads of a 2.3 GHz Intel Xeon with no GPU. The fine-tuned model is faster because it writes about 35 tokens where the zero-shot base model writes about 178, and it doesn't need examples in its prompt.

**It isn't just remembering titles.** Twenty games were kept out of training. On the 69 test messages about them, the fine-tuned model scores 87.0% exact match, against 83.5% on the rest.

### Reading these numbers fairly

- The base model's zero-shot output fails the schema almost entirely for one reason: it leaves out `intent`, though the prompt says it is required. It also fills in fields that the message never mentions.
- The intent labels follow the dataset's own conventions, and the prompt lists them without defining them. The "ignoring intent" row removes that disadvantage.
- Nine examples in the prompt, one per intent, were also tried. Field F1 fell to 20.5% because the model tended to copy the last example, so the table uses the stronger 5-shot result. The outputs are in `results/variants/`.
- This is one training run with one seed. The intervals cover the choice of test messages, not differences between training runs.
- The fine-tuned model is weakest on `requested_attribute` (F1 66.7%), and some of its errors are close calls, such as `inform` against `give_opinion`.

## How it works

1. **Data.** [ViGGO](https://huggingface.co/datasets/GEM/viggo) pairs human-written sentences with a formal meaning. It was made for generating text; this project runs it backwards. `ftlab.data` samples 1,200 training, 150 validation and 300 test examples, with no sentence or meaning repeated anywhere.
2. **Schema.** `ftlab.schema` is a Pydantic model with 16 fields, closed lists of allowed values, and no extra keys.
3. **Training.** LoRA with rank 16 on the attention layers: 4.6 million trainable weights, 0.8% of the model. Two epochs, 300 steps, 44 minutes on 4 CPU threads. Loss is computed only on the JSON answer.
4. **Evaluation.** Every raw output is saved, then scored separately, so scoring can change without running the model again.

## Run it

**Dashboard only** (no PyTorch needed):

```bash
pip install -r requirements.txt
streamlit run app/streamlit_app.py
```

**Everything:**

```bash
pip install -e ".[train,dashboard,dev]"
python -m ftlab.data                                   # rebuild data/ (already committed)
python -m ftlab.train --config configs/lora_cpu.yaml   # writes runs/lora/adapter

python -m ftlab.evaluate --system base     --out results_new
python -m ftlab.evaluate --system few_shot --out results_new
python -m ftlab.evaluate --system lora     --out results_new --adapter runs/lora/adapter
python -m ftlab.report --results results_new
pytest
```

The trained adapter is in `adapter/`, so the dashboard's **Try it** tab works on your machine without training first. It downloads Qwen3-0.6B (1.5 GB) the first time.

**QLoRA on a free GPU:** open [`notebooks/qlora_colab.ipynb`](https://colab.research.google.com/github/GauthamiNP/llm-fine-tuning-lab/blob/main/notebooks/qlora_colab.ipynb) in Colab. The results above come from LoRA on a CPU. The QLoRA path needs a CUDA GPU and has not been run yet.

## Deploy the dashboard

On [Streamlit Community Cloud](https://share.streamlit.io), create an app from this repo with `app/streamlit_app.py` as the main file. It installs `requirements.txt`, which leaves out PyTorch, so the **Try it** tab shows setup instructions there instead of a live model.

## Layout

```
app/          Streamlit dashboard
src/ftlab/    data, schema, prompts, training, evaluation, scoring
configs/      LoRA (CPU) and QLoRA (GPU) settings
data/         the fixed splits
adapter/      the trained LoRA weights
results/      raw outputs, scores, latency and the training log
```

## What could come next

Quantizing the merged model for faster CPU use, distilling from a larger Qwen model, and adding a second extraction task.

## Credits

- Data: ViGGO, by Juraska, Bowden and Walker (2019), [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). The files in `data/` are a converted sample, shared under the same license.
- Model: [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B), Apache 2.0.
