"""Publish a trained LoRA adapter to the Hugging Face Hub with a model card built from the run's own results.

    HF_TOKEN=... python push_to_hub.py --run runs/qwen05b-lora --repo khush-ahuja/qwen2.5-0.5b-text2sql-lora
    python push_to_hub.py --run runs/qwen05b-lora --dry-run   # write the model card only

The card's numbers come from eval.json and train_summary.json in the run folder, so what is published is
exactly what that run measured. The prompted baselines come from results/eval_few_shot.json,
scored with the same harness on the same 500 questions.
"""
import argparse
import json
import os
from pathlib import Path

GITHUB = "https://github.com/khush-ahuja/Text2SQL-LoRA"
BASELINES = Path(__file__).parent / "results" / "eval_few_shot.json"


def pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def model_card(repo: str, run: Path) -> str:
    ev = json.loads((run / "eval.json").read_text())
    tr = json.loads((run / "train_summary.json").read_text())
    base, lora = ev["base"], ev["lora"]
    def row(name: str, r: dict) -> str:
        return f"| {name} | {pct(r['execution_accuracy'])} | {pct(r['exact_match'])} | {pct(r['valid_sql'])} |"

    rows = [row(f"{ev['base_model'].split('/')[-1]}, no examples", base)]
    if BASELINES.exists():
        b = json.loads(BASELINES.read_text())
        if b["n_test"] == ev["n_test"]:
            for name, r in b["models"].items():
                short = name.split("/")[-1]
                if name != ev["base_model"]:
                    rows.append(row(f"{short}, no examples", r["zero_shot"]))
                rows.append(row(f"{short}, 8 examples in the prompt", r["8_shot"]))
    share = 100 * tr["trainable_params"] / tr["total_params"]
    rows.append(f"| **This adapter** ({tr['trainable_params'] / 1e6:.1f}M parameters trained, {share:.2f}%) | "
                f"**{pct(lora['execution_accuracy'])}** | **{pct(lora['exact_match'])}** | "
                f"**{pct(lora['valid_sql'])}** |")
    table = "\n".join(rows)
    return f"""---
base_model: {tr['base_model']}
library_name: peft
license: apache-2.0
datasets:
  - b-mc2/sql-create-context
language:
  - en
pipeline_tag: text-generation
tags:
  - text-to-sql
  - sql
  - lora
  - peft
  - qwen2.5
---

# {repo.split('/')[-1]}

A LoRA adapter that turns natural-language questions into SQLite queries, given the table schema
(`CREATE TABLE ...`). It fine-tunes **{tr['base_model']}** and was trained on a single T4 GPU.

Code, training and evaluation: [{GITHUB.removeprefix('https://')}]({GITHUB})

## Results

{ev['n_test']} held-out questions ({lora['n_scored']} scored; {lora['skipped_bad_gold']} skipped because
their reference SQL does not run), same questions and greedy decoding for every model:

| Model | Execution accuracy | Exact match | Valid SQL |
|---|---|---|---|
{table}

**Execution accuracy** runs the predicted and reference queries on three differently seeded SQLite databases built
from the schema, and counts a prediction correct only if the results match on all three. Exact string match
undercounts correct SQL, so it is shown for reference only.

**What the numbers do and don't mean.** Part of the gain is the model learning this dataset's conventions (for
example copying literal values exactly as written in the question), which transfers less to databases with
different conventions. Many remaining "failures" are noise in the WikiSQL-derived reference SQL. Error analysis
is in the GitHub README.

## Use it

```python
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

base = "{tr['base_model']}"
tok = AutoTokenizer.from_pretrained(base)
model = AutoModelForCausalLM.from_pretrained(base, torch_dtype=torch.float16, device_map="auto")
model = PeftModel.from_pretrained(model, "{repo}").eval()

schema = "CREATE TABLE employees (name VARCHAR, dept VARCHAR, salary INTEGER)"
question = "Which department has the highest average salary?"
system = ("You translate questions into SQLite queries. "
          "Reply with a single SQL query and nothing else.")
messages = [
    {{"role": "system", "content": system}},
    {{"role": "user", "content": f"Schema:\\n{{schema}}\\n\\nQuestion: {{question}}"}},
]
prompt = tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
enc = tok(prompt, return_tensors="pt").to(model.device)
out = model.generate(**enc, max_new_tokens=128, do_sample=False)
print(tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True))
```

Use the same system and user prompt format as above; the adapter was trained on it.

## Training

- Data: [b-mc2/sql-create-context](https://huggingface.co/datasets/b-mc2/sql-create-context), {tr['n_train']:,} training
  examples; train/test split by hashing question + schema, so no example appears in both
- LoRA rank {tr['lora_rank']}, alpha {tr['lora_alpha']}, on all attention and MLP projections; base model frozen
- {tr['epochs']:g} epoch, learning rate {tr['lr']}, cosine schedule; loss on the SQL answer only (prompt tokens masked)
- fp32 master weights with fp16 autocast and gradient checkpointing on a single T4 GPU; {tr['minutes']} minutes;
  final train loss {tr['train_loss']:.3f}

## Limitations

Trained on single-table questions with short schemas. It has not been evaluated on multi-table joins, long
schemas or other SQL dialects, and it should not be pointed at a production database without review of the
generated SQL.
"""


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", default="runs/qwen05b-lora", help="run folder with adapter/, eval.json, train_summary.json")
    p.add_argument("--repo", default="khush-ahuja/qwen2.5-0.5b-text2sql-lora")
    p.add_argument("--private", action="store_true")
    p.add_argument("--dry-run", action="store_true", help="only write the model card into the adapter folder")
    a = p.parse_args()

    run = Path(a.run)
    adapter = run / "adapter"
    if not (adapter / "adapter_config.json").exists():
        raise SystemExit(f"no adapter at {adapter}; run train.py first")
    if not (run / "eval.json").exists():
        raise SystemExit(f"no eval.json in {run}; run evaluate.py first so the card has real numbers")
    (adapter / "README.md").write_text(model_card(a.repo, run))
    print(f"wrote {adapter / 'README.md'}")
    if a.dry_run:
        return

    from huggingface_hub import HfApi

    api = HfApi(token=os.environ.get("HF_TOKEN"))
    api.create_repo(a.repo, private=a.private, exist_ok=True)
    api.upload_folder(repo_id=a.repo, folder_path=str(adapter),
                      commit_message="Add LoRA adapter and model card")
    for name in ("eval.json", "train_summary.json"):
        api.upload_file(path_or_fileobj=str(run / name), path_in_repo=f"results/{name}", repo_id=a.repo)
    print(f"published https://huggingface.co/{a.repo}")


if __name__ == "__main__":
    main()
