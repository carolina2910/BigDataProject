# Prometeia Financial Benchmark - Benchmarking language models in the financial domain

## Overview

This repository contains the notebooks and the data for the project "Prometeia Financial Benchmark," which focuses on evaluating and benchmarking Large Language Models (LLMs) specifically within the financial domain. The project explores various techniques and specific prompt engineering approaches, to assess the capabilities of models on financial datasets.

## Project and data description

The goal of this project is to tackle **Subtask 1 of the Prometeia Financial Benchmark**, which consists of evaluating Large Language Models (LLMs) on multiple-choice questions concerning finance and macroeconomics in Italian.

### The dataset

The project utilizes datasets containing financial domain questions with standard multiple choices. Specifically:

- `sample_data_ITA.tsv`: A sample set of Italian multiple-choice questions used for preliminary testing, analysis, and prompt construction.
- `validation_set_IT.tsv`: The main validation set used to evaluate the final accuracy and reasoning capabilities of the models.

The task requires the models (in our case `Mistral-7B-Instruct` and `Llama-3.1-8B-Instruct`) to act as experts in finance and macroeconomics, ultimately selecting only the correct letter corresponding to the right answer.

## Repository structure

The project is divided into three main Jupyter Notebooks, each implementing different strategies to solve the task:

- **`shared.ipynb`**: Serves as the core baseline evaluation notebook. It contains the fundamental setup for executing standard zero-shot, few-shot, and Chain-of-Thought (CoT) prompts, the Automatic Prompt Optimization (APO) loop, unified combined pipelines, and an **exploratory open-ended semantic similarity study** using sentence embeddings.
- **`Generate&Read.ipynb`**: Implements an advanced **"Generate and Read" strategy**.
- **`Agentic_RAG.ipynb`**: Focuses on an advanced **Agentic RAG framework** (built with LangGraph)

## Requirements and environment

The notebooks were originally developed and executed in **Google Colab**. For the best reproducibility and to avoid environment inconsistencies, we recommend running these notebooks in Colab.

- **Compute:** A GPU is highly recommended (e.g., NVIDIA T4, available in the free tier of Colab).
- **Python Version:** Python 3.12 (as provided by default in recent Colab environments).

### Main python packages

The following main libraries are required (versions reflect the Colab environment at the time of execution):

- `transformers` (>= 5.0.0)
- `datasets` (>= 4.0.0)
- `accelerate` (>= 1.13.0)
- `evaluate` (>= 0.4.6)
- `bitsandbytes` (>= 0.49.2) - _for model quantization_
- `faiss-cpu` (>= 1.14.2) - _for vector search/retrieval_
- `sentence-transformers` - _for semantic text embeddings_
- `tabulate` - _for formatting summary tables_
- `weave` (>= 0.52.41) - _for experiment tracking with Weights & Biases_
- `torch` (compatible with CUDA 12)

_(Note: The notebooks include cells to automatically install the required dependencies using `pip`.)_

## Reproducibility and setup instructions

To successfully run the notebooks and reproduce the results, please follow these setup steps:

1.  **Tokens and API keys:** The project interacts with external services to download models and track experiments. You will need to configure the following credentials:
    - **Hugging Face token (`TOKEN_HF`):** Required to authenticate and download the models (e.g., Llama-3) and datasets.
    - **Weights & Biases API key (`WANDB_API_KEY`):** Required to authenticate with W&B for logging runs and tracking graphs with Weave.

    _How to configure them:_
    - **On Google Colab:** We strongly recommend storing these securely in the Colab **"Secrets"** tab. Alternatively, the notebooks will prompt you to enter them manually during execution.
    - **Locally:** If you run the notebooks on your local machine, you can export them as environment variables (e.g., using a `.env` file) or simply paste them into the standard input prompt when the authentication cells are executed.

    _(Note: you should name the tokens respectively `TOKEN_HF` and `WANDB_API_KEY`, as our setup cells explicitly fetch them using these exact variable names.)_

2.  **Google Drive and data paths setup:** The notebooks are designed to interact with Google Drive for loading datasets and saving results/models. By default, the notebooks mount Google Drive at `/content/drive` and use a specific root directory defined by the `GLOBAL_PATH` variable (e.g., `GLOBAL_PATH = "/content/drive/MyDrive/Università/BigData/Project"`).
    - **Option A (recreate structure):** You can create the same folder structure in your Google Drive and upload the required files there. The notebooks expect the following subdirectories inside the `GLOBAL_PATH`:
      - `/data`: For the datasets (e.g., you should place data in `/data/subtask_1/sample_data_ITA.tsv` and `validation_set_IT.tsv`).
      - `/results`: Where output predictions and JSON files will be saved.
      - `/models_cache`: For storing cached language models.
    - **Option B (customize paths):** If you prefer to use a different Google Drive folder, or if you run the notebooks locally, simply find the setup cell in the notebooks where `GLOBAL_PATH` is defined and update the string to point to your actual working directory. Additionally, if you wish to load data or save results and models in completely separate locations outside the main project folder, you can directly modify the individual path variables (`DATA_PATH`, `RESULTS_PATH`, `MODELS_CACHE`) to suit your specific needs and preferences.
3.  **Execution Order and GPU Memory Management:**
    - **Follow Cell Execution Order:** Strictly follow the sequential order of cells from top to bottom. Always run setup cells first (installing dependencies, mounting Google Drive, configuring HF and W&B credentials) before executing model loading or inference. Furthermore, maintain strict sequential execution within each individual section: prompt templates, parsing logic, inference loops, and W&B metrics logging depend directly on variables generated by immediately preceding cells.
    - **Load One Model at a Time per Technique:** While the notebooks provide loading cells for both Mistral-7B-Instruct-v0.3 and Llama-3.1-8B-Instruct, **it is strongly recommended for all techniques, and particularly crucial for memory-heavy approaches like Chain-of-Thought (CoT), APO, Generate & Read, or Agentic RAG, to load only ONE model at a time per experiment.**
    - **Google Colab GPU Constraints:** Due to Colab GPU VRAM limitations, attempting to keep both models loaded simultaneously or running full evaluation passes for both models back-to-back within the same session can easily cause CUDA Out of Memory (OOM) errors and session crashes.
    - **Pre-evaluate Experiment Selection:** Evaluate and plan beforehand what type of technique and experiment you wish to run. Recommended workflow:
      1. Choose the specific technique and model (e.g., Mistral or Llama) to test.
      2. Load only that model and execute the technique cells.
      3. If you want to evaluate the other model on the same technique, restart the Colab runtime (Runtime -> Restart session) to release all VRAM before loading the next model.

## Experiment tracking with Weights & Biases (W&B)

Throughout the project, we rely on **Weights & Biases (W&B)** to maintain rigorous observability of our experiments. We use W&B to log runs, track evaluation metrics across different prompting strategies, and keep a structured record of our predictions and results.

To ensure a centralized, transparent, and unified analysis of our experiments, we created a comprehensive **W&B Report** containing all the necessary evaluation tables, confusion matrices, and performance metrics. This provides a single **"common interface"** for analysis, ensuring that the results are consistently accessible to anyone, regardless of their individual W&B workspace views or configurations.

**[View the Prometeia Benchmark Experimental Dashboard on W&B](https://forge.coreweave.com/wandb/BigDataProject)**

Additionally, in the `Agentic_RAG.ipynb` notebook, we used **Weave** (a specialized W&B toolkit) specifically to trace LLM calls and monitor Agentic Graphs, to track the execution paths and node transitions within our dynamic LangGraph implementation.

## Results and conclusions

The experiments conducted highlight significant differences between models and the impact of advanced strategies on the Prometeia Financial Benchmark:

- **Baseline, Prompting, and Combined Pipelines (`shared.ipynb`):** Both Llama-3.1-8B (`44.60%` Zero-Shot) and Mistral-7B (`38.80%` Zero-Shot) show a solid baseline. While naive Random Few-Shot degrades accuracy (`39.60%` Llama, `24.60%` Mistral), Chain-of-Thought (CoT) prompting acts as a major performance booster for Llama-3.1, reaching **48.60% accuracy** (`0.400` F1-Macro, `2.0%` Fail Ratio). Combining APO, Category-Matched Manual Examples, and Constrained CoT in a unified pipeline achieves **46.40% accuracy** (`0.396` F1-Macro), whereas pairing APO and CoT with long sampled examples causes severe context overload (**30.80% accuracy**, `18.2%` Fail Ratio).
- **Generate and Read (`Generate&Read.ipynb`):** Implementing a two-step knowledge generation and reasoning approach yielded the **state-of-the-art result** of our benchmark, achieving **54.00% accuracy** (`0.434` F1-Macro) with Llama-3.1-8B and **47.00% accuracy** (`0.377` F1-Macro) with Mistral-7B, with a **0.0% Fail Ratio** on both models. Interestingly, hyper-specialized Adaptive CoT prompts (`ACoT`) caused a slight performance drop (**52.00% accuracy**) due to instruction overfitting.
- **Agentic RAG (`Agentic_RAG.ipynb`):** We developed a dynamic LangGraph state-machine RAG (**42.00% accuracy** on Llama-3.1, **40.80%** on Mistral-7B) and stress-tested it across four adversarial perturbations. Llama-3.1 demonstrated strong resilience to context truncation (`49.00%`, `+7.0%`) and contradiction injection (`48.00%`, `+6.0%`), experiencing only a minor `-2.0%` drop (`40.00%`) when distracting financial noise was injected, while option shuffling revealed a `33.00%` strictly robust intersection.
- **Exploratory Open-Ended Generation (`shared.ipynb`):** Benchmarking models on free-form generation without candidate choices (evaluated via `all-MiniLM-L6-v2` dense cosine similarity under a 15-word constraint) eliminates positional shortcuts. While both models maintain solid context anchoring to the question (`0.731` Mistral, `0.686` Llama), generating factual answers autonomously proves significantly more demanding than option recognition, with Llama-3.1-8B achieving higher semantic proximity to ground truth (`0.359` vs. `0.344`) than Mistral-7B.

## References and acknowledgements

This project was developed for the Big Data and Text Mining course at Alma Mater Studiorum - University of Bologna.

This project builds upon the following challenge, models, methodologies, and tools:

**Challenge and Dataset**

- [Prometeia Financial Benchmark - Benchmarking Language Models in the Financial Domain](https://www.prometeia.com/it/about-us/insights/article/prometeia-financial-benchmark-benchmarking-language-models-in-the-financial-domain-26892170) (Prometeia, 2026)

**Models**

- Jiang, A. Q., et al. (2023). [Mistral 7B](https://arxiv.org/abs/2310.06825). _arXiv preprint arXiv:2310.06825_.
- Grattafiori, A., et al. (2024). [The Llama 3 Herd of Models](https://arxiv.org/abs/2407.21783). _arXiv preprint arXiv:2407.21783_.

**Methodologies (Prompting & RAG)**

- Wei, J., et al. (2022). Chain-of-thought prompting elicits reasoning in large language models. _NeurIPS_.
- Lewis, P., et al. (2020). Retrieval-augmented generation for knowledge-intensive nlp tasks. _NeurIPS_.
- Zhou, Y., et al. (2022). [Large language models are human-level prompt engineers](https://arxiv.org/abs/2211.01910). _arXiv preprint arXiv:2211.01910_.

**Frameworks and Tools**

- [LangGraph: Build Resilient Language Agents as Graphs](https://github.com/langchain-ai/langgraph) (LangChain, 2024)
- [DuckDuckGo Search API](https://duckduckgo.com/) (2026)
- [Weave: A system for tracking machine learning artifacts](https://wandb.github.io/weave/) (Weights & Biases, 2024)
