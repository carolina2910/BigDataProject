# Prometeia Financial Benchmark — Benchmarking Language Models in the Financial Domain

## Overview

This repository contains the notebooks, data references, and experimental analysis for our project on the **Prometeia Financial Benchmark**, focusing on evaluating and benchmarking Large Language Models (LLMs) in the financial domain. Developed for the **Big Data and Text Mining** course at **Alma Mater Studiorum - University of Bologna**, The project explores various techniques and specific prompt engineering approaches, to assess the capabilities of models on financial datasets. Additionally to the standard prompting techinques, we tested Automatic Prompt Optimization (APO), Generate & Read, and Agentic RAG on Italian multiple-choice financial questions.

## Project and Data Description

The goal of this project is to tackle **Subtask 1 of the Prometeia Financial Benchmark**, which evaluates LLMs on multiple-choice questions concerning finance and macroeconomics in Italian.

### The Dataset

The repository's `data/` directory contains the benchmark files. Our experiments focus on **Subtask 1** (`data/subtask_1/`):

- `sample_data_ITA.tsv`: Sample set of Italian multiple-choice questions used for preliminary testing, exploratory analysis, and prompt construction.
- `validation_set_IT.tsv`: Main validation set (500 questions across `BOOKS`, `PAPER`, and `FINANCIALS` categories, with `easy`, `medium`, and `hard` difficulty levels) used to evaluate model accuracy and reasoning capabilities.

_(Note: `test_set_unlabelled_IT.tsv` and `data/subtask_2/` are also present in `data/`, but are outside the scope of the evaluated runs below.)_

The task requires the evaluated models, in our case **`mistralai/Mistral-7B-Instruct-v0.3`** and **`meta-llama/Llama-3.1-8B-Instruct`**, to act as finance and macroeconomics experts and output the letter corresponding to the correct option (`A`–`E`). In addition, `Qwen/Qwen2.5-72B-Instruct` is used as a prompt-optimizer model in the APO experiments in `Shared.ipynb`.

## Repository Structure

The project is organized into three main Jupyter Notebooks, each implementing different strategies to solve the task:

- **`Shared.ipynb`**: Serves as the core baseline evaluation notebook. It contains the fundamental setup for executing standard zero-shot, fixed and random few-shot, Automatic Prompt Optimization (APO), Chain-of-Thought (CoT) with robustness stress tests, a zero-shot data preprocessing case study, an open-ended semantic similarity case study, and combined pipelines (Examples + CoT + APO).
- **`Generate&Read.ipynb`**: Implements the two-step **Generate and Read (G&R)** strategy, category/difficulty error analysis, option-shuffling evaluation, and an Adaptive CoT (`ACoT`) variant.
- **`Agentic_RAG.ipynb`**: Implements a dynamic **Agentic Web-RAG** framework built with **LangGraph** and DuckDuckGo Search, traced with **W&B Weave**, together with four adversarial robustness tests (option shuffling, distractor injection, contradiction injection, and document truncation).

## Requirements and Environment

The notebooks were originally developed and executed in **Google Colab**. For best reproducibility and to minimize environment inconsistencies, running them in Colab is recommended.

- **Compute:** A GPU is strongly recommended (e.g., NVIDIA T4 on Google Colab).
- **Python Version:** Earlier runs recorded Python 3.12, later preprocessing runs recorded Python 3.13. Match the environment to the target experiment rather than assuming the current Colab default.

### Main Python Packages

The libraries below are the main packages actively used in the notebook code.

- `transformers` (`>= 5.0.0`): _model loading, tokenization, and inference_
- `torch`: _GPU execution (match the PyTorch/CUDA stack to the target run's logged environment)_
- `bitsandbytes` (`>= 0.49.2`): _4-bit quantization via `BitsAndBytesConfig`_
- `accelerate` (`>= 1.13.0`): _automatic device placement (`device_map="auto"`)_
- `huggingface_hub`: _authentication and Inference API (`InferenceClient` for APO)_
- `wandb`: _logging experiment runs, metrics, and prediction tables_
- `weave` (`>= 0.52.41`): _LLM tracing and evaluation in `Agentic_RAG.ipynb`_
- `langgraph`: _stateful agentic workflow (`StateGraph`) in `Agentic_RAG.ipynb`_
- `ddgs`: _DuckDuckGo web search in `Agentic_RAG.ipynb`_
- `sentence-transformers`: _semantic similarity embeddings in `Shared.ipynb` (open-ended study)_
- `tabulate`: _formatted summary tables in `Shared.ipynb` and `Agentic_RAG.ipynb`_
- `pandas`, `numpy`, `scikit-learn`, `matplotlib`, `seaborn`, `tqdm`: _data handling, metrics, and visualization_

_(Note: The notebooks include setup cells to install the required dependencies via `pip`.)_

## Reproducibility and Setup Instructions

To successfully run the notebooks and reproduce the results, please follow these setup steps:

1. **Tokens and API Keys:** The project interacts with external services to download models and track experiments. Therefore, the notebooks require two credentials:
   - **Hugging Face token (`TOKEN_HF`):** Required to download gated models (e.g., Llama-3.1) and datasets.
   - **Weights & Biases API key (`WANDB_API_KEY`):** Required to log runs, tables, and Weave traces.

   _How to configure them:_
   - **Google Colab (recommended):** Store both keys in the Colab **Secrets** tab using the exact names `TOKEN_HF` and `WANDB_API_KEY` (the notebook setup cells call `userdata.get('TOKEN_HF')` and `userdata.get('WANDB_API_KEY')`).
   - **Locally:** Export them as environment variables (e.g., using a `.env` file modeled on `.env.example`) or enter them when prompted.

2. **Google Drive and Data Paths Setup:** By default, the notebooks mount Google Drive at `/content/drive` and define a root directory via `GLOBAL_PATH` (e.g., `GLOBAL_PATH = "/content/drive/MyDrive/Università/BigData/Project"`), expecting:
   - `/data/subtask_1/` (`sample_data_ITA.tsv`, `validation_set_IT.tsv`)
   - `/results/` (saved prediction JSON files)
   - `/models_cache/` (cached Hugging Face weights)

   You can either recreate this folder structure on Google Drive (**Option A**) or update `GLOBAL_PATH`, or the individual `DATA_PATH`, `RESULTS_PATH`, and `MODELS_CACHE` variables, in the setup cell to match your Drive or local directory (**Option B**).

3. **Execution Order and GPU Memory Management:**
   - **Run cells sequentially:** Execute the setup cells first (dependencies, Drive mount, HF/W&B login) and follow the top-to-bottom order within each section.
     Always run setup cells first (installing dependencies, mounting Google Drive, configuring HF and W&B credentials) before executing model loading or inference. Furthermore, maintain strict sequential execution within each individual section: prompt templates, parsing logic, inference loops, and W&B metrics logging depend directly on variables generated by immediately preceding cells.
   - **Load one model at a time:** Although each notebook includes loading cells for both Mistral-7B and Llama-3.1-8B, **load only ONE model per session**, especially for memory-intensive pipelines (CoT, APO, Generate & Read, Agentic RAG). Keeping both models in VRAM on a Colab GPU can trigger CUDA Out-of-Memory (OOM) errors.
   - **Restart runtime between models:** Before switching from Mistral to Llama (or vice versa), restart the Colab runtime (`Runtime -> Restart session`) to release GPU memory.

## Experiment Tracking with Weights & Biases (W&B)

All experiments are logged to the W&B project **`BigData_project`** to maintain observability across runs, metrics, confusion matrices, and prediction tables. To ensure a centralized, transparent, and unified analysis of our experiments, we created a comprehensive **W&B Report** containing all the necessary evaluation tables, confusion matrices, and performance metrics. This provides a single **"common interface"** for analysis, ensuring that the results are consistently accessible to anyone, regardless of their individual W&B workspace views or configurations.

**[View the Prometeia Benchmark Experimental Report on W&B](https://forge.coreweave.com/wandb/BigDataProject)**

Additionally, in `Agentic_RAG.ipynb`, **W&B Weave** is used to trace individual LLM calls, retrieval queries, and LangGraph node transitions.

## Results and Conclusions

The results below summarize the recorded experiments in `BigData_project`. Performance is evaluated using **Accuracy** (exact match across all questions, counting invalid `N/A` outputs as incorrect), **Macro-F1** (averaged over labels `A`–`E` with `zero_division=0`, excluding `N/A`), and **Fail Ratio** (share of unparseable `N/A` outputs, not overall error rate). Differences between runs are **descriptive observations**, not claims of statistical significance or causal effects.

### Main Validation Results (`N = 500`)

| Notebook              | Strategy                               | Model            |  Accuracy  |  Macro-F1  | Fail Ratio (`N/A`) |
| :-------------------- | :------------------------------------- | :--------------- | :--------: | :--------: | :----------------: |
| `Shared.ipynb`        | Zero-Shot (Baseline)                   | Llama-3.1-8B     |   44.60%   |   0.3965   |       1.00%        |
| `Shared.ipynb`        | Zero-Shot (Baseline)                   | Mistral-7B       |   38.80%   |   0.3114   |       6.00%        |
| `Shared.ipynb`        | Zero-Shot + Preprocessing (`4o1m20tk`) | Llama-3.1-8B     |   39.20%   |   0.3523   |       3.00%        |
| `Shared.ipynb`        | Zero-Shot + Preprocessing (`7d3bg0v1`) | Mistral-7B       |   44.00%   |   0.3620   |       6.80%        |
| `Shared.ipynb`        | Fixed Few-Shot                         | Llama-3.1-8B     |   43.00%   |   0.3611   |       5.40%        |
| `Shared.ipynb`        | Fixed Few-Shot                         | Mistral-7B       |   33.60%   |   0.3070   |       15.00%       |
| `Shared.ipynb`        | Random Few-Shot                        | Llama-3.1-8B     |   39.60%   |   0.3458   |       12.00%       |
| `Shared.ipynb`        | Random Few-Shot                        | Mistral-7B       |   24.60%   |   0.2455   |       31.00%       |
| `Shared.ipynb`        | Chain-of-Thought (CoT)                 | Llama-3.1-8B     |   48.60%   |   0.4004   |       2.00%        |
| `Shared.ipynb`        | Chain-of-Thought (CoT)                 | Mistral-7B       |   40.20%   |   0.3359   |       7.20%        |
| `Shared.ipynb`        | Combined: Manual Examples + CoT + APO  | Llama-3.1-8B     |   46.40%   |   0.3958   |       2.20%        |
| `Shared.ipynb`        | Combined: Sampled Examples + CoT + APO | Llama-3.1-8B     |   30.80%   |   0.2952   |       18.20%       |
| `Generate&Read.ipynb` | **Generate & Read (G&R)**              | **Llama-3.1-8B** | **54.00%** | **0.4340** |     **0.00%**      |
| `Generate&Read.ipynb` | Generate & Read (G&R)                  | Mistral-7B       |   47.00%   |   0.3774   |       0.00%        |
| `Generate&Read.ipynb` | G&R — Shuffled Options                 | Llama-3.1-8B     |   49.40%   |   0.4949   |       0.00%        |
| `Generate&Read.ipynb` | Advanced G&R (Adaptive CoT)            | Llama-3.1-8B     |   52.00%   |   0.4329   |       0.00%        |
| `Agentic_RAG.ipynb`   | Agentic Web-RAG (LangGraph)            | Llama-3.1-8B     |   42.00%   |   0.3501   |       3.60%        |
| `Agentic_RAG.ipynb`   | Agentic Web-RAG (LangGraph)            | Mistral-7B       |   40.80%   |   0.3251   |       0.80%        |

### Key Observations

- **Model gap and reasoning (`Shared.ipynb`):** Llama-3.1-8B consistently beats Mistral-7B in both accuracy and format reliability. Explicit CoT reasoning improves both models, with Llama CoT strongest on easier `FINANCIALS` questions (`58.1%` easy vs. `50.0%` medium).
- **Prompt length hurts stability (`Shared.ipynb`):** Random few-shot and long sampled demonstrations degrade accuracy and spike `N/A` failures. Short, manually curated category examples keep combined pipelines (APO + CoT) accurate and stable.
- **Preprocessing is not uniformly helpful (`Shared.ipynb`):** On the exact same 500 IDs, preprocessing helps Mistral but hurts Llama, while raising invalid outputs on both. Differences should be audited alongside prompt and generation settings before attributing them solely to preprocessing.
- **Generate and Read is the best trade-off (`Generate&Read.ipynb`):** Separating knowledge generation from answer selection yields the top accuracy on both models and eliminates formatting failures. More complex Adaptive CoT prompts and option shuffling score slightly lower, though causal explanations (e.g., instruction overfitting or positional bias) require controlled follow-up tests.
- **Noisy web context limits Agentic RAG (`Agentic_RAG.ipynb`):** External retrieval helps Mistral slightly over zero-shot, but trails parametric reasoning (CoT and G&R) on Llama. On specialized Italian finance questions, noisy web snippets often interfere with internal knowledge.
- **Accuracy alone hides fragility (`N = 100` robustness suites):** Across CoT and Agentic RAG stress tests, perturbed runs (shuffling, contradictions, truncation) sometimes show higher aggregate accuracy than their 100-question baselines, yet the subset answered correctly in both runs drops sharply. Evaluating robustness and positional bias therefore requires response-consistency analysis, not headline accuracy alone.

## Key Resources & References

**Challenge and Dataset**

- [Prometeia Financial Benchmark — Benchmarking Language Models in the Financial Domain](https://www.prometeia.com/it/about-us/insights/article/prometeia-financial-benchmark-benchmarking-language-models-in-the-financial-domain-26892170) (Prometeia, 2026)

**Models**

- Jiang, A. Q., et al. (2023). [Mistral 7B](https://arxiv.org/abs/2310.06825). _arXiv:2310.06825_.
- Grattafiori, A., et al. (2024). [The Llama 3 Herd of Models](https://arxiv.org/abs/2407.21783). _arXiv:2407.21783_.

**Methodologies (Prompting, G&R & RAG)**

- Wei, J., et al. (2022). _Chain-of-Thought Prompting Elicits Reasoning in Large Language Models_. NeurIPS.
- Lewis, P., et al. (2020). _Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks_. NeurIPS.
- Zhou, Y., et al. (2022). [Large Language Models Are Human-Level Prompt Engineers](https://arxiv.org/abs/2211.01910). _arXiv:2211.01910_.
- Yu, W., et al. (2023). [Generate rather than Retrieve: Large Language Models are Strong Context Generators](https://arxiv.org/abs/2209.10063). _ICLR 2023_.

**Frameworks and Tools**

- [LangGraph: Build Resilient Language Agents as Graphs](https://github.com/langchain-ai/langgraph) (LangChain, 2024)
- [DuckDuckGo Search](https://duckduckgo.com/)
- [Weave: LLM Tracing and Evaluation](https://wandb.github.io/weave/) (Weights & Biases, 2024)
