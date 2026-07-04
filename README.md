# Prometeia Financial Benchmark

Benchmarking of Large Language Models in the Italian financial domain, with a systematic comparison of different prompting techniques on a multiple-choice question dataset.

## Overview

This project evaluates the financial reasoning capabilities of **Mistral-7B-Instruct-v0.3** and **Llama-3.1-8B-Instruct** on the _Prometeia Financial Benchmark_ (subtask 1, Italian dataset). Both models run in inference with 4-bit quantization (QLoRA/NF4) on Google Colab, and all results are tracked via Weights & Biases.

Questions are split across three thematic categories (`FINANCIALS`, `BOOKS`, `PAPER`) and three difficulty levels (`easy`, `medium`, `hard`).

---

## Prompting Techniques

| Technique | Description |
|---|---|
| **Zero-Shot** | Direct answer with no in-context examples |
| **Zero-Shot + Preprocessing** | Zero-shot with automatic question-type classification (theoretical, assertion-based, numerical) and targeted instructions |
| **Fixed Few-Shot** | 2 examples selected with a constant seed |
| **Random Few-Shot** | 2 examples selected deterministically per question via SHA-256 hash |
| **Chain of Thought (CoT)** | Step-by-step reasoning with explicit extraction of the final answer |
| **Automatic Prompt Optimization (APO)** | 5 iterative optimization cycles using Qwen2.5-72B-Instruct as an external optimizer |
| **Combined Pipeline** | APO + category-matched few-shot + CoT, with dynamic or manually crafted examples |
| **Open-Ended Generation** | Free-form generation evaluated via cosine similarity with SentenceTransformer |

---

## Project Structure

```
Project/
├── data/
│   └── subtask_1/
│       ├── sample_data_ITA.tsv         # Few-shot source examples
│       └── validation_set_IT.tsv       # Evaluation dataset
├── data/processed_data/
│   ├── validation_enriched.tsv         # Dataset enriched with question type
│   └── sample_data_enriched.tsv
├── models_cache/                       # HuggingFace cache
├── results/                            # JSON output for each run
└── shared.ipynb                        # Main notebook
```

---

## Requirements

### Python Dependencies

```bash
pip install transformers datasets accelerate evaluate bitsandbytes
pip install faiss-cpu tokenizers sentence-transformers
pip install wandb weave huggingface_hub --upgrade
pip install scikit-learn matplotlib seaborn pandas numpy tqdm
```

### Credentials

Set the following secrets in Google Colab (`Tools > Secrets`):

| Secret | Purpose |
|---|---|
| `TOKEN_HF` | Access to models on HuggingFace Hub |
| `WANDB_API_KEY` | Logging to Weights & Biases |

### Model Access

Both models require accepting their licenses on HuggingFace before use:
- [`mistralai/Mistral-7B-Instruct-v0.3`](https://huggingface.co/mistralai/Mistral-7B-Instruct-v0.3)
- [`meta-llama/Llama-3.1-8B-Instruct`](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct)

---

## Usage

1. Upload `shared.ipynb` to Google Colab with a GPU runtime enabled (A100 recommended).
2. Configure the HuggingFace and W&B secrets.
3. Mount Google Drive and set `GLOBAL_PATH` to the correct directory.
4. Run cells in order: dependency installation → login → data loading → model loading → prompting techniques.

Each prompting technique saves results to `results/` as a JSON file and syncs them to W&B for comparative analysis.

---

## Evaluation Metrics

For multiple-choice questions:

- **Accuracy** — percentage of correct answers (N/A counts as an error)
- **Macro F1-Score** — average F1 across all classes (A–E)
- **Fail Ratio** — percentage of unparsable responses (N/A)
- **Confusion Matrix** — full distribution of predictions

For open-ended generation, cosine similarity between embeddings (`all-MiniLM-L6-v2`):
- **Similarity to Correct** — semantic proximity to the ground-truth answer
- **Similarity to Question** — relevance of the generated answer to the question

### Visualizations

- Accuracy by difficulty level (line plot)
- Accuracy by category × difficulty (heatmap)
- Response length distribution by correctness (boxplot)

---

## Robustness Analysis (CoT on Llama-3)

The notebook includes a stress test of the CoT technique across four scenarios:

| Scenario | Perturbation |
|---|---|
| Baseline | No modification |
| Shuffled Options | Answer choices A–E presented in random order |
| Distractor Injection | Irrelevant financial text appended to the question |
| Format Alteration | Adversarial single-line layout |

---

## Experiment Tracking

All runs are logged to the W&B project `BigDataProject/BigData_project`. Run IDs are defined in the `run_ids` dictionary inside the notebook and are used to reload saved results for analysis.

---
