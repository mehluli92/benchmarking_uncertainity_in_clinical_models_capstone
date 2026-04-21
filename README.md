# Benchmarking and Calibrating Stochastic Uncertainty in Clinical LLMs Using the MedMCQA Dataset

**Student:** Mehluli Nokwara  
**Course:** Capstone  
**Advisor:** Julia Fang

## Description

This capstone project implements a comprehensive pipeline for measuring and calibrating **semantic uncertainty** in large language models (LLMs) when applied to medical multiple-choice questions. The key innovation is using **semantic entropy** to quantify disagreement not just in raw predictions but in the semantic meaning of model outputs across stochastic samples.

The project enables LLM systems to:
- Generate multiple diverse samples (n=12) for each medical question
- Cluster semantically similar answers despite surface-level text differences
- Compute semantic entropy from clustered answers and their logit scores
- Train calibration models (Logistic Regression & LightGBM) to predict when the model should abstain
- Provide interactive uncertainty visualization through a web API

## Features

- **Data Pipeline:** Loads and processes 1,200 samples from the MedMCQA dataset with structured prompts.
- **Stochastic Inference:** Uses Mistral-7B-Instruct-v0.2 to generate 12 samples per question with robust parsing.
- **Semantic Entropy Computation:** Employs BioBERT for clustering and entropy calculation with threshold sensitivity analysis.
- **Calibration Training:** Trains Logistic Regression and LightGBM models for abstention decisions.
- **Demo Backend:** FastAPI server for interactive uncertainty predictions and visualizations.

## Technologies Used

- **Deep Learning:** PyTorch, Transformers (HuggingFace), LightGBM
- **LLM Models:** Mistral-7B-Instruct-v0.2, BioBERT
- **Data Handling:** Datasets (HuggingFace), Pandas, NumPy
- **ML/Calibration:** Scikit-learn, SentenceTransformers
- **API:** FastAPI, Pydantic
- **Visualization:** Matplotlib
- **Serialization:** JSON, Joblib

**Python Version:** 3.12

## Installation

1. **Create Virtual Environment:**
   ```
   python3.12 -m venv .venv
   source .venv/bin/activate
   ```

2. **Install Dependencies:**
   No `requirements.txt` is provided. Install the following packages:
   ```
   pip install torch transformers datasets sentence-transformers lightgbm scikit-learn pandas numpy matplotlib fastapi uvicorn pydantic huggingface-hub joblib
   ```

3. **HuggingFace Authentication:**
   Log in to HuggingFace for model access:
   ```
   huggingface_hub.login()
   ```

## Usage

### Run Pipeline

Execute the notebook `capstone.ipynb` sequentially:
- **Stage 1:** Data preparation (~1 min)
- **Stage 2:** Stochastic inference (~12 hours on GPU)
- **Stage 3:** Semantic entropy computation (~30 min)
- **Stage 4:** Calibration training (~5 min)

Ensure CUDA is available for GPU acceleration.

### Run Demo Backend

1. Navigate to the demo directory:
   ```
   cd demo/backend
   ```

2. Start the server:
   ```
   uvicorn main:app --host 0.0.0.0 --port 8000
   ```

The API provides endpoints for health checks, question listing, and uncertainty predictions.

## Project Structure

- `capstone.ipynb`: Main notebook with the 4-stage pipeline.
- `artifacts/medmcqa_pipeline/`: Pre-computed results and models.
- `demo/backend/main.py`: FastAPI server for the demo.
- `.gitignore`: Excludes virtual environments and cache files.

## Key Results

- **Accuracy:** ~71% on MedMCQA validation set.
- **Semantic Entropy:** Mean ~0.85 (max ~1.39).
- **Calibration:** LightGBM outperforms Logistic Regression on Brier score and ECE.
- **Parse Failure Rate:** <5%.

## Contributing

This is a capstone project. For questions, contact the student or advisor.