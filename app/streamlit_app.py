"""Results dashboard. Reads the files in results/; PyTorch is only needed for the live tab.

streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ftlab import metrics  # noqa: E402
from ftlab.schema import FIELDS  # noqa: E402

st.set_page_config(page_title="LLM Fine-Tuning Laboratory", page_icon=":material/science:", layout="wide")

DARK = st.context.theme.type == "dark"
INK, MUTED, GRID = ("#efefef", "#9c9c9c", "#383838") if DARK else ("#191919", "#666666", "#e5e5e5")
COLORS = (
    {"base": "#e76624", "few_shot": "#00a888", "lora": "#338ced"}
    if DARK
    else {"base": "#f47230", "few_shot": "#00b894", "lora": "#257de0"}
)
HEADLINES = {
    "exact_match": "Exact match",
    "field_f1": "Field F1",
    "schema_compliance": "Schema compliance",
    "json_valid": "Valid JSON",
}
STATUS = {
    "correct": "✓ correct",
    "wrong": "✗ wrong value",
    "missing": "– missing",
    "extra": "+ not in message",
}


@st.cache_data
def load(name: str, _mtime: float):
    text = (ROOT / name).read_text(encoding="utf-8")
    return [json.loads(line) for line in text.splitlines()] if name.endswith(".jsonl") else json.loads(text)


def read(name: str):
    path = ROOT / name
    return load(name, path.stat().st_mtime) if path.exists() else None


def style(fig: go.Figure, height: int, percent_axis: str | None = None) -> go.Figure:
    fig.update_layout(
        height=height,
        margin=dict(l=0, r=16, t=36, b=0),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=INK, size=13),
        legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0, traceorder="normal"),
        bargap=0.35,
        bargroupgap=0.08,
        barcornerradius=4,
        hoverlabel=dict(font_size=13),
    )
    fig.update_xaxes(
        gridcolor=GRID, zeroline=False, automargin=True, tickfont_color=MUTED, title_font_color=MUTED
    )
    fig.update_yaxes(
        gridcolor=GRID, zeroline=False, automargin=True, tickfont_color=MUTED, title_font_color=MUTED
    )
    if percent_axis:
        axis = dict(range=[0, 1.08], tickformat=".0%", tickvals=[0, 0.25, 0.5, 0.75, 1])
        fig.update_layout({f"{percent_axis}axis": axis})
    return fig


def show(fig: go.Figure) -> None:
    st.plotly_chart(fig, width="stretch", theme=None, config={"displayModeBar": False})


summary = read("results/summary.json")
st.title("LLM Fine-Tuning Laboratory")
if not summary or "lora" not in summary["systems"]:
    st.info("No results yet. Run `python -m ftlab.evaluate` for each system, then `python -m ftlab.report`.")
    st.stop()

systems = summary["systems"]
lora = systems["lora"]
rival = max((s for k, s in systems.items() if k != "lora"), key=lambda s: s["exact_match"])
run = read("results/training/run.json")
st.markdown(
    f"Can a 0.6-billion-parameter model learn to turn chat messages about video games into clean JSON? "
    f"Qwen3-0.6B was fine-tuned with LoRA on {run['train_examples']:,} examples, then tested against its original "
    f"self on the same {lora['n']} messages, none of them used in training."
)

cards = st.columns(4)
for card, key in zip(cards[:3], ("exact_match", "field_f1", "schema_compliance"), strict=True):
    points = 100 * (lora[key] - rival[key])
    card.metric(
        HEADLINES[key], f"{lora[key]:.0%}", f"{points:+.0f} points vs {rival['label'].lower()}", border=True
    )
seconds = lora["latency"]["p50_seconds"]
cards[3].metric(
    "Median time per message",
    f"{seconds:.1f} s",
    f"{seconds - rival['latency']['p50_seconds']:+.1f} s vs {rival['label'].lower()}",
    delta_color="inverse",
    border=True,
)

overview, fields, examples_tab, latency_tab, training_tab, live = st.tabs(
    ["Overview", "By field", "Examples", "Latency", "Training", "Try it"]
)

with overview:
    st.subheader("Accuracy and schema compliance")
    fig = go.Figure()
    for key, system in systems.items():
        values = [system[m] for m in HEADLINES]
        low = [v - system["ci95"][m][0] for m, v in zip(HEADLINES, values, strict=True)]
        high = [system["ci95"][m][1] - v for m, v in zip(HEADLINES, values, strict=True)]
        fig.add_bar(
            name=system["label"],
            x=list(HEADLINES.values()),
            y=values,
            marker_color=COLORS[key],
            error_y=dict(type="data", array=high, arrayminus=low, color=MUTED, thickness=1.5, width=3),
            customdata=[system["ci95"][m] for m in HEADLINES],
            hovertemplate="%{x}: %{y:.1%}<br>95% interval %{customdata[0]:.1%} to %{customdata[1]:.1%}"
            f"<extra>{system['label']}</extra>",
        )
    fig = style(fig, 380, "y")
    fig.update_xaxes(showgrid=False, tickfont_color=INK)
    show(fig)
    more = {**HEADLINES, "exact_match_ignoring_intent": "Exact match, ignoring intent"}
    table = pd.DataFrame(
        {s["label"]: {name: f"{s[m]:.1%}" for m, name in more.items()} for s in systems.values()}
    )
    st.dataframe(table, width="stretch")
    st.markdown(
        "**Exact match**: every field right, nothing missing, nothing invented. "
        "**Field F1**: balance of precision and recall over individual fields. "
        "**Schema compliance**: the output passes Pydantic validation. "
        "Thin lines are 95% bootstrap intervals.\n\n"
        "The intent labels follow the dataset's own conventions, which the base model can only pick up from "
        "examples in its prompt. The last row leaves intent out, so it compares the extraction alone."
    )

    st.subheader("Games it never saw in training")
    counts = {k: lora["by_game"][k]["n"] for k in ("seen", "unseen")}
    st.markdown(
        f"Twenty games were removed from the training data. {counts['unseen']} test messages are about those games. "
        "A model that had only memorized titles would drop here."
    )
    rows = {
        s["label"]: {
            f"Exact match, games in training ({counts['seen']})": f"{s['by_game']['seen']['exact_match']:.1%}",
            f"Exact match, new games ({counts['unseen']})": f"{s['by_game']['unseen']['exact_match']:.1%}",
            "Field F1, games in training": f"{s['by_game']['seen']['field_f1']:.1%}",
            "Field F1, new games": f"{s['by_game']['unseen']['field_f1']:.1%}",
        }
        for s in systems.values()
    }
    st.dataframe(pd.DataFrame(rows), width="stretch")

with fields:
    st.subheader("F1 for each field")
    st.caption(
        "Sorted by the fine-tuned model's score. The number in brackets is how many test messages have the field."
    )
    order = sorted(FIELDS, key=lambda f: lora["per_field"][f]["f1"])
    fig = go.Figure()
    names = [f"{f} ({lora['per_field'][f]['support']})" for f in order]
    for i, name in enumerate(names):
        values = [s["per_field"][order[i]]["f1"] for s in systems.values()]
        fig.add_shape(
            type="line",
            x0=min(values),
            x1=max(values),
            y0=name,
            y1=name,
            line=dict(color=GRID, width=2),
            layer="below",
        )
    for key, system in systems.items():
        stats = [system["per_field"][f] for f in order]
        fig.add_scatter(
            name=system["label"],
            x=[s["f1"] for s in stats],
            y=names,
            mode="markers",
            marker=dict(
                color=COLORS[key], size=11, line=dict(width=2, color="#0e1117" if DARK else "#ffffff")
            ),
            customdata=[[s["precision"], s["recall"]] for s in stats],
            hovertemplate="F1 %{x:.1%}<br>precision %{customdata[0]:.1%}, recall %{customdata[1]:.1%}"
            f"<extra>{system['label']}</extra>",
        )
    fig = style(fig, 560, "x")
    fig.update_xaxes(range=[-0.03, 1.03])
    fig.update_yaxes(showgrid=False, tickfont_color=INK, ticksuffix="  ")
    show(fig)
    st.markdown("**What goes wrong in each field**")
    choice = st.selectbox(
        "Model", list(systems), index=len(systems) - 1, format_func=lambda k: systems[k]["label"]
    )
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "Field": f,
                    "F1": 100 * p["f1"],
                    "Correct": p["correct"],
                    "Wrong value": p["wrong"],
                    "Missing": p["missing"],
                    "Not in message": p["extra"],
                }
                for f, p in systems[choice]["per_field"].items()
            ]
        ),
        column_config={"F1": st.column_config.NumberColumn(format="%.1f%%")},
        hide_index=True,
        width="stretch",
    )
    errors = systems[choice]["schema_errors"]
    if errors:
        st.markdown("**Schema errors**")
        st.dataframe(
            pd.DataFrame({"Error": errors.keys(), "Messages": errors.values()}),
            hide_index=True,
            width="stretch",
        )

with examples_tab:
    st.subheader("Every test message and every answer")
    rows = read("results/examples.jsonl")
    left, middle, right = st.columns([2, 1, 2])
    views = {
        "All": lambda o: True,
        "Fine-tuned model got it wrong": lambda o: not o["lora"]["exact"],
        "Fine-tuning fixed it": lambda o: (
            o["lora"]["exact"] and not any(v["exact"] for k, v in o.items() if k != "lora")
        ),
        "Fine-tuning broke it": lambda o: (
            not o["lora"]["exact"] and any(v["exact"] for k, v in o.items() if k != "lora")
        ),
    }
    view = left.selectbox("Show", list(views))
    intents = sorted({r["target"]["intent"] for r in rows})
    intent = middle.selectbox("Intent", ["Any", *intents])
    query = right.text_input("Search the messages")
    hits = [
        r
        for r in rows
        if views[view](r["outputs"])
        and intent in ("Any", r["target"]["intent"])
        and query.lower() in r["text"].lower()
    ]
    st.caption(f"{len(hits)} of {len(rows)} messages")
    if hits:
        picked = st.selectbox("Message", range(len(hits)), format_func=lambda i: hits[i]["text"])
        row = hits[picked]
        st.markdown("> " + row["text"].replace("$", "\\$"))
        comparison = {
            "Correct answer": {k: json.dumps(v, ensure_ascii=False) for k, v in row["target"].items()}
        }
        for key, out in row["outputs"].items():
            pred = out["pred"] or {}
            comparison[systems[key]["label"]] = {
                f: f"{STATUS[s]}"
                + (f": {json.dumps(pred[f], ensure_ascii=False)}" if f in pred and s != "correct" else "")
                for f, s in out["fields"].items()
            }
        st.dataframe(pd.DataFrame(comparison).fillna(""), width="stretch")
        for column, (key, out) in zip(st.columns(len(row["outputs"])), row["outputs"].items(), strict=True):
            column.markdown(f"**{systems[key]['label']}**")
            column.caption(
                ("Exact match. " if out["exact"] else "Not an exact match. ")
                + ("Fits the schema." if out["schema"] else "Breaks the schema: " + "; ".join(out["errors"]))
            )
            column.code(out["raw"] or "(empty)", language="json", wrap_lines=True)

with latency_tab:
    st.subheader("Time to answer one message")
    lat = {k: s["latency"] for k, s in systems.items() if "latency" in s}
    first = next(iter(lat.values()))
    st.markdown(
        f"Measured one message at a time on {first['hardware']} in {first['dtype']}, {first['n']} messages per model. "
        "The adapter is merged into the weights, so each token costs the same as before. "
        "Differences come from how much each model has to read and write."
    )
    fig = go.Figure()
    for key, stats in lat.items():
        fig.add_bar(
            x=[stats["p50_seconds"]],
            y=[systems[key]["label"]],
            orientation="h",
            marker_color=COLORS[key],
            text=[f"{stats['p50_seconds']:.1f} s"],
            textposition="outside",
            textfont_color=INK,
            hovertemplate=f"median {stats['p50_seconds']:.2f} s<br>95th percentile {stats['p95_seconds']:.2f} s<extra></extra>",
            showlegend=False,
        )
    fig = style(fig, 200)
    fig.update_yaxes(autorange="reversed", showgrid=False, tickfont_color=INK, ticksuffix="  ")
    fig.update_xaxes(
        title="Median seconds per message", range=[0, 1.15 * max(s["p50_seconds"] for s in lat.values())]
    )
    show(fig)
    st.dataframe(
        pd.DataFrame(
            {
                systems[k]["label"]: {
                    "Median": f"{s['p50_seconds']:.2f} s",
                    "95th percentile": f"{s['p95_seconds']:.2f} s",
                    "Tokens read (average)": f"{s['mean_prompt_tokens']:.0f}",
                    "Tokens written (average)": f"{s['mean_output_tokens']:.0f}",
                }
                for k, s in lat.items()
            }
        ),
        width="stretch",
    )

with training_tab:
    log = read("results/training/log_history.json")
    cfg = run["config"]
    st.subheader("Loss during training")
    fig = go.Figure()
    for name, key, color, mode in (
        ("Training", "loss", COLORS["lora"], "lines"),
        ("Validation", "eval_loss", COLORS["base"], "lines+markers"),
    ):
        points = [(e["step"], float(e[key])) for e in log if key in e]
        fig.add_scatter(
            name=name,
            x=[p[0] for p in points],
            y=[p[1] for p in points],
            mode=mode,
            line=dict(color=color, width=2),
            marker_size=8,
            hovertemplate="step %{x}: %{y:.4f}<extra>" + name + "</extra>",
        )
    fig = style(fig, 360)
    fig.update_layout(hovermode="x unified")
    fig.update_xaxes(title="Optimizer step")
    fig.update_yaxes(title="Loss (log scale)", type="log", tickvals=[0.01, 0.03, 0.1, 0.3, 1])
    show(fig)
    details = {
        "Base model": cfg["model"],
        "Method": run["method"],
        "Weights trained": f"{run['trainable_parameters']:,} of {run['total_parameters']:,} "
        f"({run['trainable_parameters'] / run['total_parameters']:.1%})",
        "LoRA rank, alpha, dropout": f"{cfg['lora_r']}, {cfg['lora_alpha']}, {cfg['lora_dropout']}",
        "Layers adapted": ", ".join(cfg["target_modules"]),
        "Learning rate": str(cfg["learning_rate"]),
        "Epochs, steps": f"{cfg['epochs']}, {run['optimizer_steps']}",
        "Hardware": f"{run['device']}, {run['dtype']}",
        "Time": f"{run['minutes']:.0f} minutes",
    }
    st.table(pd.DataFrame({"": details}))

with live:
    st.subheader("Run the fine-tuned model on your own message")
    packages = all(importlib.util.find_spec(m) for m in ("torch", "transformers", "peft"))
    adapter = ROOT / "adapter"
    if not packages or not (adapter / "adapter_config.json").exists():
        st.info(
            "This tab needs the model, which is too large for a small hosted dashboard. To use it, clone the repo, "
            'run `pip install -e ".[train,dashboard]"`, then `streamlit run app/streamlit_app.py`.'
        )
    else:

        @st.cache_resource(show_spinner="Loading Qwen3-0.6B and the adapter")
        def load_live():
            from ftlab import modeling

            return modeling.load_model(adapter=adapter), modeling.load_tokenizer()

        with st.form("live"):
            text = st.text_area(
                "Message",
                "Have you tried Stardew Valley? It's a really good indie simulation game from 2016, and it's on Steam.",
            )
            submitted = st.form_submit_button("Extract", type="primary")
        if submitted and text.strip():
            from ftlab import modeling, prompts

            model, tokenizer = load_live()
            with st.spinner("Extracting"):
                out = modeling.generate(model, tokenizer, [prompts.render(tokenizer, text.strip())])[0]
            score = metrics.score_one(out["raw"], {})
            if score["schema"]:
                st.success(f"Fits the schema. {out['seconds']:.1f} s.")
            else:
                st.error("Breaks the schema: " + "; ".join(score["errors"]))
            st.code(out["raw"], language="json", wrap_lines=True)
