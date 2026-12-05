# Impact of a Rigid Two-Step JSON Schema on Mathematical Reasoning Accuracy and Generation Throughput in a 4-Bit Quantized Mistral-7B-Instruct Model

This repository contains the experiment code (`experiment.py`) and raw execution logs (`experiment_results.csv`) evaluating how state-machine-guided JSON schema decoding affects multi-step mathematical reasoning accuracy, deterministic repeatability, and token generation throughput on local Apple Silicon hardware.

---

## Overview

Developers frequently use finite-state-machine-guided decoding (such as [Outlines](https://github.com/dottxt-ai/outlines)) to guarantee syntactically valid JSON outputs from Large Language Models (LLMs). While structured decoding eliminates syntax errors, forcing intermediate reasoning into rigid JSON fields can degrade multi-step problem-solving performance.

This paired within-subjects experiment compares two decoding conditions on the first 50 problems (indices 0–49) of the GSM8K test split using a 4-bit quantized `Mistral-7B-Instruct-v0.3`** model running locally via Apple MLX:

* **Group A (Unconstrained Baseline):** Free-form natural language Chain-of-Thought (CoT) reasoning followed by a final numerical answer (`mlx_lm.generate`).
* **Group B (Two-Step JSON Schema):** Outlines-constrained decoding (`outlines.from_mlxlm`) enforcing a Pydantic `MathSolution` schema with exactly three string keys: `Step_1`, `Step_2`, and `Final_Answer`.

Each problem was executed **10 times** per condition (500 total inferences per group) under greedy decoding (`Temperature = 0.0`) to verify deterministic repeatability across runs.

---

## Key Results

| Metric | Group A (Unconstrained CoT) | Group B (Two-Step JSON Schema) | Difference (Group B − Group A) |
| :--- | :---: | :---: | :---: |
| **Exact-Match Accuracy (Automated Parser)** | 34.0% (17/50) | 8.0% (4/50) | −26.0 percentage points |
| **Exact-Match Accuracy (Manual Audit)** | 58.0% (29/50) | 14.0% (7/50) | −44.0 percentage points |
| **Valid JSON Syntax Compliance** | N/A (Free Text) | 100.0% (50/50) | — |
| **Deterministic Repeatability (10 Runs)** | 100.0% (500/500) | 100.0% (500/500) | 0.0 percentage points |
| **Mean Generation Throughput** | 14.03 ± 0.33 tokens/s | 11.73 ± 2.76 tokens/s | −2.30 tokens/s (−16.4%) |
| **Mean Wall-Clock Time per Problem** | 19.40 ± 7.29 s | 15.32 ± 8.15 s | −4.08 s (−21.0%) |
| **Mean Output Length per Problem** | 273.82 ± 107.01 tokens | 161.58 ± 52.46 tokens | −112.24 tokens (−41.0%) |

* **Statistical Significance:** Under exact two-sided McNemar's tests across the n = 50 paired problems, the accuracy reduction is statistically significant for both automated scoring (p = 2.44 × 10⁻⁴, 95% CI [-38.2%, -13.8%]) and manually audited scoring (p = 4.77 × 10⁻⁷, 95% CI [-57.8%, -30.2%]).
* **Primary Failure Mode:** Although Group B achieved 100% valid JSON syntax, 32.6% (14/43) of its manually audited errors resulted from **premature reasoning termination**—where the model used `Step_1` to paraphrase the prompt, performed one intermediate calculation in `Step_2`, and emitted that incomplete intermediate quantity as `Final_Answer`.

---

## Repository Structure

```text
├── experiment.py           # Main benchmark script running Group A & Group B across GSM8K (indices 0–49)
├── experiment_results.csv  # Raw inference logs, timings, token counts, model responses, and extracted answers
└── README.md               # Experimental methodology, setup instructions, and summary of findings
