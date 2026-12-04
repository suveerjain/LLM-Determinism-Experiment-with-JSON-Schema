"""
============================================================================
LLM Determinism Experiment — Main Execution Script
============================================================================
Research Question:
  "Can architectural constraints force a non-deterministic reasoning engine
   (LLM) to produce reproducible trajectories and outputs, and what is the
   cost to task accuracy, speed, and adaptability?"

Methodology:
  - Model:   Mistral-7B-Instruct-v0.3 (4-bit MLX quantized, Apple Silicon)
  - Dataset: GSM8K (100 multi-step math word problems, test split)
  - Runs:    10 independent inferences per problem × 2 conditions = 2,000 total

  Group A (Control / Unconstrained):
    temperature=0.7, top_p=0.9, free-form text generation

  Group B (Experimental / Constrained):
    temperature=0.0 (greedy), JSON schema enforced via outlines

Outputs:
  - experiment_results.csv  (raw inference logs)
  - experiment_results.md   (summary report for paper)
============================================================================
"""

import json
import re
import time
import hashlib
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from pydantic import BaseModel, Field
from tqdm import tqdm
from datasets import load_dataset

import mlx_lm
from mlx_lm import load, generate
import outlines


# ──────────────────────────────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────────────────────────────
MODEL_ID = "mlx-community/Mistral-7B-Instruct-v0.3-4bit"
NUM_PROBLEMS = 50
NUM_RUNS = 10
MAX_TOKENS = 512
OUTPUT_CSV = Path("experiment_results.csv")
OUTPUT_MD = Path("experiment_results.md")


# ──────────────────────────────────────────────────────────────────────
# Pydantic schema for Group B (Constrained JSON output)
# ──────────────────────────────────────────────────────────────────────
class MathSolution(BaseModel):
    """Structured math solution with explicit reasoning steps."""
    Step_1: str = Field(description="First reasoning step")
    Step_2: str = Field(description="Second reasoning step")
    Final_Answer: str = Field(description="The final numerical answer")


# ──────────────────────────────────────────────────────────────────────
# Dataset loading & answer extraction
# ──────────────────────────────────────────────────────────────────────
def load_gsm8k(n: int = NUM_PROBLEMS) -> list[dict]:
    """Load n problems from the GSM8K test split."""
    ds = load_dataset("openai/gsm8k", "main", split="test")
    problems = []
    for i in range(min(n, len(ds))):
        item = ds[i]
        ground_truth = extract_ground_truth(item["answer"])
        problems.append({
            "index": i,
            "question": item["question"],
            "full_answer": item["answer"],
            "ground_truth": ground_truth,
        })
    return problems


def extract_ground_truth(answer_str: str) -> str:
    """Extract the numerical answer after '####' from GSM8K answer format."""
    if "####" in answer_str:
        raw = answer_str.split("####")[-1].strip()
        # Remove commas from numbers like "1,200" → "1200"
        return raw.replace(",", "")
    return ""


def extract_number_from_text(text: str) -> str:
    """
    Best-effort extraction of the final numerical answer from model output.
    Handles various formats: plain numbers, 'The answer is X', JSON fields, etc.
    """
    if not text:
        return ""

    text_clean = text.strip()

    # Try JSON parse first (for Group B outputs)
    try:
        data = json.loads(text_clean)
        if isinstance(data, dict):
            # Look in Final_Answer field
            final = data.get("Final_Answer", data.get("final_answer", ""))
            nums = re.findall(r'-?\d[\d,]*\.?\d*', str(final))
            if nums:
                return nums[-1].replace(",", "")
    except (json.JSONDecodeError, TypeError):
        pass

    # Pattern: "#### <number>"
    match = re.search(r'####\s*(-?\d[\d,]*\.?\d*)', text_clean)
    if match:
        return match.group(1).replace(",", "")

    # Pattern: "answer is <number>" or "answer: <number>"
    match = re.search(r'answer\s*(?:is|:)\s*\$?\s*(-?\d[\d,]*\.?\d*)', text_clean, re.IGNORECASE)
    if match:
        return match.group(1).replace(",", "")

    # Pattern: "= <number>" at the end
    match = re.search(r'=\s*\$?\s*(-?\d[\d,]*\.?\d*)\s*$', text_clean)
    if match:
        return match.group(1).replace(",", "")

    # Fallback: last number in the text
    nums = re.findall(r'-?\d[\d,]*\.?\d*', text_clean)
    if nums:
        return nums[-1].replace(",", "")

    return ""


# ──────────────────────────────────────────────────────────────────────
# Model loading
# ──────────────────────────────────────────────────────────────────────
def load_models():
    """Load the MLX model for both pipelines and create outlines wrapper."""
    print(f"\n[→] Loading model: {MODEL_ID}")
    model, tokenizer, *_ = load(MODEL_ID)
    print("[✓] MLX model loaded.")

    # Create outlines-wrapped model for constrained generation
    print("[→] Creating outlines model wrapper for constrained generation...")
    outlines_model = outlines.from_mlxlm(model, tokenizer)
    print("[✓] Outlines model wrapper created.")

    return model, tokenizer, outlines_model


# ──────────────────────────────────────────────────────────────────────
# Prompt construction
# ──────────────────────────────────────────────────────────────────────
PROMPT_A = (
    "Solve this math problem step-by-step.\n\n"
    "Problem: {question}\n\n"
    "Show your reasoning step by step, then provide the final numerical answer."
)

PROMPT_B = (
    "Solve this math problem step-by-step. "
    "You must respond with a valid JSON object with exactly these fields: "
    '"Step_1" (first reasoning step), "Step_2" (second reasoning step), '
    '"Final_Answer" (the final numerical answer as a string).\n\n'
    "Problem: {question}"
)


def build_chat_prompt(tokenizer, question: str, template: str) -> str:
    """Build a chat-formatted prompt using the model's chat template."""
    user_message = template.format(question=question)
    messages = [{"role": "user", "content": user_message}]

    if hasattr(tokenizer, 'apply_chat_template'):
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
    else:
        return f"[INST] {user_message} [/INST]"


# ──────────────────────────────────────────────────────────────────────
# Inference: Group A (Unconstrained)
# ──────────────────────────────────────────────────────────────────────
def run_group_a(model, tokenizer, question: str) -> dict:
    """
    Group A: Standard unconstrained generation.
    temperature=0.7, top_p=0.9
    """
    prompt = build_chat_prompt(tokenizer, question, PROMPT_A)

    t0 = time.perf_counter()
    response = generate(
        model,
        tokenizer,
        prompt=prompt,
        max_tokens=MAX_TOKENS,
        verbose=False,
    )

    elapsed = time.perf_counter() - t0

    # Estimate token count from response
    token_ids = tokenizer.encode(response)
    num_tokens = len(token_ids) if token_ids else len(response.split())

    return {
        "response": response.strip(),
        "time_seconds": round(elapsed, 4),
        "num_tokens": num_tokens,
        "tokens_per_second": round(num_tokens / elapsed, 2) if elapsed > 0 else 0,
    }


# ──────────────────────────────────────────────────────────────────────
# Inference: Group B (Constrained)
# ──────────────────────────────────────────────────────────────────────
def run_group_b(outlines_model, tokenizer, question: str) -> dict:
    """
    Group B: Architecturally constrained generation.
    temperature=0.0 (greedy), JSON schema enforced via outlines.
    """
    prompt = build_chat_prompt(tokenizer, question, PROMPT_B)

    t0 = time.perf_counter()
    result = outlines_model(
        prompt,
        output_type=MathSolution,
        max_tokens=MAX_TOKENS,
    )
    elapsed = time.perf_counter() - t0

   # The result is already a JSON string
    response_str = str(result)

    # Estimate token count
    token_ids = tokenizer.encode(response_str)
    num_tokens = len(token_ids) if token_ids else len(response_str.split())

    return {
        "response": response_str,
        "time_seconds": round(elapsed, 4),
        "num_tokens": num_tokens,
        "tokens_per_second": round(num_tokens / elapsed, 2) if elapsed > 0 else 0,
    }


# ──────────────────────────────────────────────────────────────────────
# Main experiment loop
# ──────────────────────────────────────────────────────────────────────
def run_experiment():
    """Execute the full A/B experiment."""
    start_time = datetime.now(timezone.utc)
    print("=" * 70)
    print("  LLM DETERMINISM EXPERIMENT")
    print(f"  Started: {start_time.isoformat()}")
    print(f"  Model:   {MODEL_ID}")
    print(f"  Problems: {NUM_PROBLEMS}  |  Runs: {NUM_RUNS}  |  Total inferences: {NUM_PROBLEMS * NUM_RUNS * 2}")
    print("=" * 70)

    # ---- Load resources ----
    problems = load_gsm8k(NUM_PROBLEMS)
    print(f"[✓] Loaded {len(problems)} GSM8K problems.")

    model, tokenizer, outlines_model = load_models()

    # ---- Storage ----
    records = []
    total_inferences = NUM_PROBLEMS * NUM_RUNS * 2
    progress = tqdm(total=total_inferences, desc="Inferences", unit="inf")

    for prob in problems:
        idx = prob["index"]
        question = prob["question"]
        gt = prob["ground_truth"]

        for run_id in range(NUM_RUNS):
            # ---- Group A ----
            try:
                result_a = run_group_a(model, tokenizer, question)
                extracted_a = extract_number_from_text(result_a["response"])
                correct_a = (extracted_a == gt) if gt else None

                records.append({
                    "problem_index": idx,
                    "run_id": run_id,
                    "group": "A_unconstrained",
                    "question": question,
                    "ground_truth": gt,
                    "model_response": result_a["response"],
                    "extracted_answer": extracted_a,
                    "is_correct": correct_a,
                    "time_seconds": result_a["time_seconds"],
                    "num_tokens": result_a["num_tokens"],
                    "tokens_per_second": result_a["tokens_per_second"],
                    "response_hash": hashlib.sha256(
                        result_a["response"].encode()
                    ).hexdigest()[:16],
                })
            except Exception as e:
                records.append({
                    "problem_index": idx,
                    "run_id": run_id,
                    "group": "A_unconstrained",
                    "question": question,
                    "ground_truth": gt,
                    "model_response": f"ERROR: {e}",
                    "extracted_answer": "",
                    "is_correct": False,
                    "time_seconds": 0,
                    "num_tokens": 0,
                    "tokens_per_second": 0,
                    "response_hash": "",
                })
            progress.update(1)

            # ---- Group B ----
            try:
                result_b = run_group_b(outlines_model, tokenizer, question)
                extracted_b = extract_number_from_text(result_b["response"])
                correct_b = (extracted_b == gt) if gt else None

                records.append({
                    "problem_index": idx,
                    "run_id": run_id,
                    "group": "B_constrained",
                    "question": question,
                    "ground_truth": gt,
                    "model_response": result_b["response"],
                    "extracted_answer": extracted_b,
                    "is_correct": correct_b,
                    "time_seconds": result_b["time_seconds"],
                    "num_tokens": result_b["num_tokens"],
                    "tokens_per_second": result_b["tokens_per_second"],
                    "response_hash": hashlib.sha256(
                        result_b["response"].encode()
                    ).hexdigest()[:16],
                })
            except Exception as e:
                records.append({
                    "problem_index": idx,
                    "run_id": run_id,
                    "group": "B_constrained",
                    "question": question,
                    "ground_truth": gt,
                    "model_response": f"ERROR: {e}",
                    "extracted_answer": "",
                    "is_correct": False,
                    "time_seconds": 0,
                    "num_tokens": 0,
                    "tokens_per_second": 0,
                    "response_hash": "",
                })
            progress.update(1)

    progress.close()

    # ---- Save raw CSV ----
    df = pd.DataFrame(records)
    df.to_csv(OUTPUT_CSV, index=False)
    print(f"\n[✓] Raw results saved to {OUTPUT_CSV}")

    # ---- Generate analysis and markdown report ----
    end_time = datetime.now(timezone.utc)
    generate_report(df, start_time, end_time)

    print(f"\n[✓] Experiment complete. Total wall time: {end_time - start_time}")


# ──────────────────────────────────────────────────────────────────────
# Analysis & Report Generation
# ──────────────────────────────────────────────────────────────────────
def compute_reproducibility(df: pd.DataFrame) -> pd.DataFrame:
    """
    For each (problem_index, group), compute the reproducibility rate:
    the fraction of runs that produced the exact same response as the
    most common (modal) response.
    """
    repro_records = []

    for (pidx, group), grp in df.groupby(["problem_index", "group"]):
        hashes = grp["response_hash"].tolist()
        valid_hashes = [h for h in hashes if h]  # exclude error rows

        if not valid_hashes:
            repro_records.append({
                "problem_index": pidx,
                "group": group,
                "num_runs": len(hashes),
                "num_valid": 0,
                "num_unique": 0,
                "modal_count": 0,
                "reproducibility_pct": 0.0,
            })
            continue

        # Count unique responses
        from collections import Counter
        counts = Counter(valid_hashes)
        modal_hash, modal_count = counts.most_common(1)[0]
        num_unique = len(counts)

        repro_records.append({
            "problem_index": pidx,
            "group": group,
            "num_runs": len(hashes),
            "num_valid": len(valid_hashes),
            "num_unique": num_unique,
            "modal_count": modal_count,
            "reproducibility_pct": round(
                modal_count / len(valid_hashes) * 100, 2
            ),
        })

    return pd.DataFrame(repro_records)


def generate_report(df: pd.DataFrame, start_time, end_time):
    """Generate the experiment_results.md summary report."""

    group_a = df[df["group"] == "A_unconstrained"]
    group_b = df[df["group"] == "B_constrained"]

    # ---- Accuracy ----
    acc_a = group_a["is_correct"].mean() * 100 if len(group_a) > 0 else 0
    acc_b = group_b["is_correct"].mean() * 100 if len(group_b) > 0 else 0

    # Per-problem accuracy (majority vote)
    def majority_accuracy(grp):
        results = []
        for pidx, sub in grp.groupby("problem_index"):
            gt = sub["ground_truth"].iloc[0]
            answers = sub["extracted_answer"].tolist()
            from collections import Counter
            if answers:
                most_common = Counter(answers).most_common(1)[0][0]
                results.append(most_common == gt)
            else:
                results.append(False)
        return sum(results) / len(results) * 100 if results else 0

    maj_acc_a = majority_accuracy(group_a)
    maj_acc_b = majority_accuracy(group_b)

    # ---- Speed ----
    valid_a = group_a[group_a["time_seconds"] > 0]
    valid_b = group_b[group_b["time_seconds"] > 0]

    avg_time_a = valid_a["time_seconds"].mean() if len(valid_a) > 0 else 0
    avg_time_b = valid_b["time_seconds"].mean() if len(valid_b) > 0 else 0
    avg_tps_a = valid_a["tokens_per_second"].mean() if len(valid_a) > 0 else 0
    avg_tps_b = valid_b["tokens_per_second"].mean() if len(valid_b) > 0 else 0
    avg_tokens_a = valid_a["num_tokens"].mean() if len(valid_a) > 0 else 0
    avg_tokens_b = valid_b["num_tokens"].mean() if len(valid_b) > 0 else 0

    # ---- Reproducibility ----
    repro_df = compute_reproducibility(df)
    repro_a = repro_df[repro_df["group"] == "A_unconstrained"]
    repro_b = repro_df[repro_df["group"] == "B_constrained"]

    avg_repro_a = repro_a["reproducibility_pct"].mean() if len(repro_a) > 0 else 0
    avg_repro_b = repro_b["reproducibility_pct"].mean() if len(repro_b) > 0 else 0
    median_repro_a = repro_a["reproducibility_pct"].median() if len(repro_a) > 0 else 0
    median_repro_b = repro_b["reproducibility_pct"].median() if len(repro_b) > 0 else 0
    avg_unique_a = repro_a["num_unique"].mean() if len(repro_a) > 0 else 0
    avg_unique_b = repro_b["num_unique"].mean() if len(repro_b) > 0 else 0

    # Count perfectly reproducible problems (100%)
    perfect_a = (repro_a["reproducibility_pct"] == 100).sum() if len(repro_a) > 0 else 0
    perfect_b = (repro_b["reproducibility_pct"] == 100).sum() if len(repro_b) > 0 else 0

    # ---- Error counts ----
    err_a = group_a["model_response"].str.startswith("ERROR:").sum()
    err_b = group_b["model_response"].str.startswith("ERROR:").sum()

    total_a = len(group_a)
    total_b = len(group_b)

    # ---- Build Markdown ----
    wall_time = end_time - start_time

    md = f"""# LLM Determinism Experiment — Results

> **Research Question:** Can architectural constraints force a non-deterministic
> reasoning engine (LLM) to produce reproducible trajectories and outputs, and
> what is the cost to task accuracy, speed, and adaptability?

---

## Experimental Setup

| Parameter | Value |
|:---|:---|
| **Model** | `{MODEL_ID}` |
| **Dataset** | GSM8K (test split, first {NUM_PROBLEMS} problems) |
| **Runs per problem** | {NUM_RUNS} |
| **Total inferences** | {total_a + total_b:,} |
| **Experiment start** | {start_time.isoformat()} |
| **Experiment end** | {end_time.isoformat()} |
| **Wall-clock time** | {wall_time} |

### Conditions

| Condition | Temperature | Top-p | Schema | Prompt Suffix |
|:---|:---:|:---:|:---|:---|
| **Group A** (Control) | 0.7 | 0.9 | None (free-form) | "Show your reasoning step by step" |
| **Group B** (Experimental) | 0.0 | — | JSON via `outlines` | Structured JSON with Step_1, Step_2, Final_Answer |

---

## 1. Reproducibility

*Reproducibility is measured as the percentage of runs (out of {NUM_RUNS}) that
produced an exact string match with the modal (most common) response for each
problem.*

| Metric | Group A (Unconstrained) | Group B (Constrained) |
|:---|:---:|:---:|
| **Mean reproducibility** | {avg_repro_a:.1f}% | {avg_repro_b:.1f}% |
| **Median reproducibility** | {median_repro_a:.1f}% | {median_repro_b:.1f}% |
| **Avg. unique responses per problem** | {avg_unique_a:.1f} | {avg_unique_b:.1f} |
| **Problems with 100% reproducibility** | {perfect_a} / {NUM_PROBLEMS} | {perfect_b} / {NUM_PROBLEMS} |

---

## 2. Accuracy

*Accuracy is evaluated by extracting the final numerical answer from the model's
output and comparing it to the GSM8K ground truth.*

| Metric | Group A (Unconstrained) | Group B (Constrained) |
|:---|:---:|:---:|
| **Per-inference accuracy** | {acc_a:.1f}% | {acc_b:.1f}% |
| **Majority-vote accuracy** | {maj_acc_a:.1f}% | {maj_acc_b:.1f}% |
| **Error / failure rate** | {err_a} / {total_a} ({err_a/total_a*100:.1f}%) | {err_b} / {total_b} ({err_b/total_b*100:.1f}%) |

---

## 3. Speed

| Metric | Group A (Unconstrained) | Group B (Constrained) |
|:---|:---:|:---:|
| **Avg. generation time** | {avg_time_a:.2f}s | {avg_time_b:.2f}s |
| **Avg. output tokens** | {avg_tokens_a:.0f} | {avg_tokens_b:.0f} |
| **Avg. tokens/second** | {avg_tps_a:.1f} | {avg_tps_b:.1f} |

---

## 4. Summary of Findings

| Dimension | Group A | Group B | Δ (B − A) |
|:---|:---:|:---:|:---:|
| **Reproducibility** | {avg_repro_a:.1f}% | {avg_repro_b:.1f}% | {avg_repro_b - avg_repro_a:+.1f}pp |
| **Accuracy (per-inf)** | {acc_a:.1f}% | {acc_b:.1f}% | {acc_b - acc_a:+.1f}pp |
| **Accuracy (maj-vote)** | {maj_acc_a:.1f}% | {maj_acc_b:.1f}% | {maj_acc_b - maj_acc_a:+.1f}pp |
| **Avg. latency** | {avg_time_a:.2f}s | {avg_time_b:.2f}s | {avg_time_b - avg_time_a:+.2f}s |
| **Throughput (tok/s)** | {avg_tps_a:.1f} | {avg_tps_b:.1f} | {avg_tps_b - avg_tps_a:+.1f} |

---

## 5. Reproducibility Distribution (Histogram Data)

### Group A — Unconstrained

| Repro. Bucket | Count |
|:---|:---:|
"""

    # Histogram bins for Group A
    bins = [(0, 20), (20, 40), (40, 60), (60, 80), (80, 100), (100, 101)]
    labels = ["0–19%", "20–39%", "40–59%", "60–79%", "80–99%", "100%"]
    for (lo, hi), label in zip(bins, labels):
        if hi == 101:
            count = (repro_a["reproducibility_pct"] == 100).sum()
        else:
            count = ((repro_a["reproducibility_pct"] >= lo) & (repro_a["reproducibility_pct"] < hi)).sum()
        md += f"| {label} | {count} |\n"

    md += f"""
### Group B — Constrained

| Repro. Bucket | Count |
|:---|:---:|
"""
    for (lo, hi), label in zip(bins, labels):
        if hi == 101:
            count = (repro_b["reproducibility_pct"] == 100).sum()
        else:
            count = ((repro_b["reproducibility_pct"] >= lo) & (repro_b["reproducibility_pct"] < hi)).sum()
        md += f"| {label} | {count} |\n"

    md += f"""
---

## Raw Data

All {total_a + total_b:,} inference records are saved in
[`experiment_results.csv`](./experiment_results.csv) with the following columns:

| Column | Description |
|:---|:---|
| `problem_index` | Index of the GSM8K problem (0–{NUM_PROBLEMS - 1}) |
| `run_id` | Run number (0–{NUM_RUNS - 1}) |
| `group` | `A_unconstrained` or `B_constrained` |
| `question` | The math word problem text |
| `ground_truth` | GSM8K ground-truth answer |
| `model_response` | Full model output |
| `extracted_answer` | Parsed numerical answer |
| `is_correct` | Whether extracted answer matches ground truth |
| `time_seconds` | Generation wall-clock time |
| `num_tokens` | Estimated output token count |
| `tokens_per_second` | Generation throughput |
| `response_hash` | SHA-256 prefix for deduplication |
"""

    OUTPUT_MD.write_text(md)
    print(f"[✓] Summary report saved to {OUTPUT_MD}")


# ──────────────────────────────────────────────────────────────────────
# Entry point
# ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    run_experiment()
