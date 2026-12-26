# Text2SQL-LoRA

[![tests](https://github.com/khush-ahuja/Text2SQL-LoRA/actions/workflows/tests.yml/badge.svg)](https://github.com/khush-ahuja/Text2SQL-LoRA/actions/workflows/tests.yml)
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/khush-ahuja/Text2SQL-LoRA/blob/main/colab_train.ipynb)
[![Model on Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Model-qwen2.5--0.5b--text2sql--lora-yellow)](https://huggingface.co/khush-ahuja/qwen2.5-0.5b-text2sql-lora)

**Live demo: [huggingface.co/spaces/khush-ahuja/text2sql-lora](https://huggingface.co/spaces/khush-ahuja/text2sql-lora)** (compare the model before and after fine-tuning on your own schema) · **Adapter: [khush-ahuja/qwen2.5-0.5b-text2sql-lora](https://huggingface.co/khush-ahuja/qwen2.5-0.5b-text2sql-lora)**

Fine-tuning a small open LLM (**Qwen2.5-0.5B-Instruct**) to turn questions into SQL with **LoRA** on a single T4 GPU, and measuring whether it actually got better.

```
Schema:   CREATE TABLE head (name VARCHAR, born_state VARCHAR, age INTEGER)
Question: How many heads of departments are older than 56?
SQL:      SELECT COUNT(*) FROM head WHERE age > 56
```

## Results

500 held-out questions (489 scored; 11 skipped because their gold SQL doesn't run), greedy decoding for every model, one T4 GPU:

| Model | Examples in the prompt | Execution accuracy | Exact match | Valid SQL |
|---|---|---|---|---|
| Qwen2.5-0.5B-Instruct | 0 | 50.7% | 44.6% | 94.3% |
| Qwen2.5-0.5B-Instruct | 8 | 56.0% | 49.1% | 93.9% |
| Qwen2.5-3B-Instruct (6x larger) | 0 | 57.3% | 57.7% | 97.1% |
| Qwen2.5-3B-Instruct (6x larger) | 8 | 60.9% | 58.5% | 97.5% |
| **Qwen2.5-0.5B-Instruct + LoRA** (published adapter) | **0** | **84.9%** | **74.0%** | **98.8%** |

- **Training beats prompting here.** Eight solved examples in the prompt add 5 points to the 0.5B model and 4 to the 3B one. Fine-tuning 1.75% of the small model's weights (8.8M parameters) adds 34, which leaves it 24 points ahead of the best 3B result. Three examples helped neither model ([`results/eval_few_shot.json`](results/eval_few_shot.json), 27 Dec 2026).
- **It is not remembering table layouts.** 463 of the 489 test questions use a schema that never appears in training. On those the adapter scores **85.3%**.
- The first training run, with the same settings, scored 86.5% ([`results/eval.json`](results/eval.json)). The published one scored 84.9%, so expect about 2 points of variation between runs.
- Training: 20,000 examples, 1 epoch, LoRA rank 16 on all attention and MLP projections, **18.8 minutes** on a single T4 GPU (16 GB). Train loss went from 0.148 to 0.036. Details in [`results/`](results/).

**What the numbers do and don't mean.** Looking at the predictions (`eval_samples.jsonl`):

- The 0.5B model has seen 20,000 examples from this dataset and the 3B model at most eight. The comparison says that a small amount of training beats size and prompting on this dataset. It does not say that a 0.5B model is better than a 3B one in general. A fine-tuned 3B model was not tested, and only one fixed set of examples was tried in the prompt. Reproduce it with `evaluate.py --shots 0 3 8` or [`baselines_colab.ipynb`](baselines_colab.ipynb).
- Part of the gain is the model learning this dataset's conventions, for example copying the question's literal values exactly as written (`"april 2"` rather than reformatting it to `'04-02'`). That is real improvement on this data, but it would transfer less to a database with different conventions.
- Many of the first run's 66 "failures" are noise in the reference SQL, which is derived from WikiSQL. For example, "What year had the chassis March 762?" has the reference answer `SELECT COUNT(year) ...`, and the model's `SELECT year ...` is marked wrong.
- In that run only 5 of the 489 queries were invalid SQL.

## How it works

**Data.** [`b-mc2/sql-create-context`](https://huggingface.co/datasets/b-mc2/sql-create-context): ~78k (question, `CREATE TABLE` schema, SQL) examples. The train/test split is made by hashing each question + schema, so it is deterministic and no example appears in both. A test question can still ask about a schema that other training questions used, so `evaluate.py` also reports accuracy separately for schemas seen and not seen in training.

**Training** (`train.py`)
- LoRA adapters (rank 16, alpha 32) on all attention and MLP projections; the 0.5B base model stays frozen
- Loss only on the SQL answer: prompt tokens are masked with `-100`, so the model learns to write SQL, not to repeat the schema
- fp32 master weights with fp16 autocast and gradient checkpointing, which fits a T4 (no bf16 support) without fp16-gradient errors
- Prompts use the model's own chat template; a check refuses templates that would make the prompt mask wrong

**Evaluation** (`evaluate.py`, `text2sql/sqlexec.py`)

Exact string match undercounts correct SQL (`COUNT(*)` vs `count(name)`, swapped conditions, `'x'` vs `"x"`), so the main metric is **execution accuracy**:

1. The dataset has schemas but no data, so the evaluator builds small SQLite databases from each schema, seeded with the literals that appear in the gold query (so `WHERE state = "California"` matches some rows) plus random values.
2. The predicted and gold queries are run on **three differently seeded databases**. A prediction counts as correct only if the results match on all three (order-insensitive unless the gold query has `ORDER BY`). This makes lucky matches much less likely, the same idea as test-suite accuracy (Zhong et al., 2020).
3. Gold queries that don't run are skipped and reported, not counted against the model.

Every prediction is saved to `eval_samples.jsonl` for error analysis.

## Run it

**Colab (T4 GPU, about 25 minutes):** click the badge above, then Runtime → Run all. The last-but-one cell publishes the adapter to the Hugging Face Hub with a model card built from that run's `eval.json` (`push_to_hub.py`; needs an `HF_TOKEN` secret with write access).

**Locally (GPU):**
```bash
pip install -r requirements.txt
python train.py --n-train 20000 --epochs 1 --out runs/qwen05b-lora
python evaluate.py --adapter runs/qwen05b-lora/adapter --n-test 500
python evaluate.py --model Qwen/Qwen2.5-3B-Instruct --shots 0 3 8 --out-dir runs/qwen3b-base   # zero-shot and few-shot
python infer.py --adapter runs/qwen05b-lora/adapter \
  --schema "CREATE TABLE employees (name VARCHAR, dept VARCHAR, salary INTEGER)" \
  --question "Which department has the highest average salary?"
```

## Tests

```bash
pytest
```

21 offline tests (no GPU or downloads) cover the evaluator (equivalent queries pass, wrong filters fail, invalid SQL, broken gold queries or schemas, ordering, float noise, SQL extraction from chatty replies) and the training data path (prompt masking, truncation, padding, deterministic split, few-shot prompts, the seen/unseen schema split). CI runs ruff and the tests on Python 3.10–3.12.

## Limitations

- The published numbers predate the few-shot baseline and the seen/unseen schema split, so neither is in the table yet.
- Single-table-heavy dataset with simple queries; this is not Spider/BIRD-level SQL.
- Synthetic databases can't catch every wrong query, so execution accuracy here is an upper bound on true correctness (checking on three databases makes this much tighter than one).
- 489 scored questions gives roughly ±3–4 points of uncertainty on each accuracy number.

## Project layout

```
text2sql/
  data.py      dataset split, chat prompts, prompt masking, padding
  sqlexec.py   synthetic databases, execution match, exact match, SQL extraction
  metrics.py   aggregate scores
train.py       LoRA fine-tuning (transformers + peft)
evaluate.py    base vs LoRA comparison, few-shot baselines
infer.py       ask the model about your own schema
colab_train.ipynb
baselines_colab.ipynb   few-shot 3B baseline and unseen schemas, no training
tests/
```

## Tech

Python · PyTorch · Hugging Face Transformers · PEFT (LoRA) · Datasets · SQLite · pytest · GitHub Actions · Google Colab
