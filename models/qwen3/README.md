# Qwen3 — Climate Stance Detection

## 1. Model Overview

Qwen3 is a transformer-based large language model used in this project for multilingual climate stance detection. The model processes Hindi and Bengali social media comments and identifies their stance towards climate change and global warming.

## 2. Project Objective

The objective is to evaluate the effectiveness of large language models in understanding multilingual text and performing climate stance classification.

### Target Claim

Climate change and global warming is a serious concern.

### Classification Labels

| Label | Description |
|---|---|
| Favour | Supports the target claim |
| Against | Opposes the target claim |
| None | Does not express a clear stance |

## 3. Model Architecture

Qwen3 uses a decoder-only transformer architecture with attention mechanisms to understand contextual relationships in input text.

Its multilingual language understanding and text generation capabilities are utilized for stance prediction.

## 4. Implementation Workflow

1. Load the multilingual climate stance dataset.
2. Prepare and preprocess Hindi and Bengali text.
3. Format and tokenize the input text.
4. Adapt the Qwen3 model for stance classification.
5. Generate stance predictions.
6. Evaluate model performance.
7. Analyze incorrect predictions.
8. Save model artifacts and evaluation results.

## 5. Model Files

This directory stores the available Qwen3 model artifacts, including:

- Model configuration files
- Tokenizer files
- Adapter configuration, if applicable
- Inference configuration, if available
- Model documentation

Large model weights exceeding GitHub's browser upload limit are maintained separately.

## 6. Evaluation Metrics

The model performance is evaluated using:

- Accuracy
- Precision
- Recall
- F1-score
- Macro F1-score
- Classification reports
- Confusion matrices
- Error analysis

## 7. Technologies Used

- Python
- PyTorch
- Hugging Face Transformers
- Pandas
- NumPy
- Scikit-learn
- Google Colab

## 8. Supported Languages

- Hindi
- Bengali

## 9. Project Resources

- [Qwen3 Training Notebook](../Qwen3.ipynb)
- [Qwen3 Evaluation Results](../../results/Qwen3/)
- [Project Repository](../../README.md)

## 10. Contributor

Shagun — Qwen3 model implementation, training, evaluation, model configuration and performance analysis.
