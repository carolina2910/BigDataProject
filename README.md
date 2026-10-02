# Prometeia Financial Benchmark - Benchmarking Language Models in the Financial Domain

## Overview

This repository contains the code and notebooks for the project "Prometeia Financial Benchmark," which focuses on evaluating and benchmarking Large Language Models (LLMs) specifically within the financial domain. The project explores various techniques and specific prompt engineering approaches, to assess the capabilities of models on financial datasets.

## Project and Data Description

The goal of this project is to tackle **Subtask 1 of the Prometeia Financial Benchmark**, which consists of evaluating Large Language Models (LLMs) on multiple-choice questions concerning finance and macroeconomics in Italian.

### The Dataset

The project utilizes datasets containing financial domain questions with standard multiple choices. Specifically:

- `sample_data_ITA.tsv`: A sample set of Italian multiple-choice questions used for preliminary testing, analysis, and prompt construction.
- `validation_set_IT.tsv`: The main validation set used to evaluate the final accuracy and reasoning capabilities of the models.

The task requires the models (such as `Mistral-7B-Instruct` and `Llama-3.1-8B-Instruct`) to act as experts in finance and macroeconomics, ultimately selecting only the correct letter corresponding to the right answer.

## Repository Structure

The project is divided into three main Jupyter Notebooks, each implementing different strategies to solve the task:

- **`shared.ipynb`**: Serves as the core baseline evaluation notebook. It contains the fundamental setup for executing standard and advanced zero-shot or few-shot prompts to establish the initial capabilities of the LLMs on the financial Italian task.
- **`Generate&Read.ipynb`**: Implements an advanced **"Generate & Read" strategy**.
- **`Bonafe.ipynb`**: Focuses on an advanced **Agentic RAG framework** (built with LangGraph)

## Requirements and Environment

The notebooks were originally developed and executed in **Google Colab**. For the best reproducibility and to avoid environment inconsistencies, we recommend running these notebooks in Colab.

- **Compute:** A GPU is highly recommended (e.g., NVIDIA T4, available in the free tier of Colab).
- **Python Version:** Python 3.12 (as provided by default in recent Colab environments).

### Main Python Packages

The following main libraries are required (versions reflect the Colab environment at the time of execution):

- `transformers` (>= 5.0.0)
- `datasets` (>= 4.0.0)
- `accelerate` (>= 1.13.0)
- `evaluate` (>= 0.4.6)
- `bitsandbytes` (>= 0.49.2) - _for model quantization_
- `faiss-cpu` (>= 1.14.2) - _for vector search/retrieval_
- `weave` (>= 0.52.41) - _for experiment tracking with Weights & Biases_
- `torch` (compatible with CUDA 12)

_(Note: The notebooks include cells to automatically install the required dependencies using `pip`.)_

## Reproducibility & Setup Instructions

To successfully run the notebooks and reproduce the results, please follow these setup steps:

1.  **Hugging Face Token:** You will need a Hugging Face account and an access token to download the models and datasets. When prompted by the notebook (or inside the specific configuration cells), insert your `HF_TOKEN`.
2.  **Weights & Biases (W&B) API Key:** We use `weave` for tracking experiments. You will need a W&B account. When running the cells, authenticate by providing your W&B API key.
3.  **Google Drive & Data Paths Setup:** The notebooks are designed to interact with Google Drive for loading datasets and saving results/models. By default, the notebooks mount Google Drive at `/content/drive` and use a specific root directory defined by the `GLOBAL_PATH` variable (e.g., `GLOBAL_PATH = "/content/drive/MyDrive/Università/BigData/Project"`).
    - **Option A (Recreate structure):** You can create the same folder structure in your Google Drive and upload the required files there. The notebooks expect the following subdirectories inside the `GLOBAL_PATH`:
      - `/data`: For the datasets (e.g., you should place data in `/data/subtask_1/sample_data_ITA.tsv` and `validation_set_IT.tsv`).
      - `/results`: Where output predictions and JSON files will be saved.
      - `/models_cache`: For storing cached language models.
    - **Option B (Customize paths):** If you prefer to use a different Google Drive folder, or if you run the notebooks locally, simply find the setup cell in the notebooks where `GLOBAL_PATH` is defined and update the string to point to your actual working directory. Additionally, if you wish to load data or save results and models in completely separate locations outside the main project folder, you can directly modify the individual path variables (`DATA_PATH`, `RESULTS_PATH`, `MODELS_CACHE`) to suit your specific needs and preferences.
4.  **Execution Order:** Run the setup cells first to install the dependencies, mount Google Drive, and log in to HF/W&B before executing the model inference or evaluation cells.

## Results Summary

The experiments conducted in these notebooks demonstrate the models' capabilities on the Prometeia Financial Benchmark. The use of advanced prompting and retrieval strategies ("Generate & Read") typically yields improved factual accuracy and reasoning on domain-specific financial tasks compared to the baseline models. _(Note: You can expand this section with specific metrics or conclusions from your final runs)._

## References & Acknowledgements

This project was developed for the Big Data and Text Mining course at Alma Mater Studiorum - Università di Bologna.

This project builds on a challenge designed by Prometeia. For full background and details, check out the official article:

- [Prometeia Financial Benchmark - Benchmarking Language Models in the Financial Domain](https://www.prometeia.com/it/about-us/insights/article/prometeia-financial-benchmark-benchmarking-language-models-in-the-financial-domain-26892170)
