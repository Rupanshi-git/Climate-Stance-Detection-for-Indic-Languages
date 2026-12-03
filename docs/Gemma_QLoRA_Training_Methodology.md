# Gemma 3 12B QLoRA Training Methodology

## 1. Introduction

Gemma 3 12B is a large language model fine-tuned for multilingual climate stance detection in Hindi and Bengali. The model identifies whether a given comment supports, opposes or expresses no clear stance towards climate change and global warming.

## 2. Model Configuration

| Parameter | Configuration |
|---|---|
| Base Model | unsloth/gemma-3-12b-it-unsloth-bnb-4bit |
| Model Size | 12 Billion Parameters |
| Fine-tuning Method | QLoRA |
| Quantization | 4-bit |
| LoRA Rank | 16 |
| LoRA Alpha | 32 |
| Languages | Hindi and Bengali |
| Output Classes | Favour, Against, None |
| Frameworks | PyTorch, Transformers, Unsloth and PEFT |

## 3. QLoRA Fine-Tuning

Quantized Low-Rank Adaptation (QLoRA) enables efficient fine-tuning of large language models by combining low-bit quantization with trainable low-rank adapters.

The pretrained base model remains frozen while the adapter parameters are optimized. This reduces memory requirements and makes fine-tuning more computationally efficient.

## 4. Training Workflow

The training and evaluation workflow includes:

1. Loading and preparing the multilingual climate stance dataset.
2. Loading the quantized pretrained Gemma model.
3. Configuring LoRA adapters.
4. Performing baseline validation.
5. Fine-tuning using the full training dataset.
6. Evaluating the model after each training epoch.
7. Performing additional fine-tuning using human-labelled data.
8. Comparing validation performance across training stages.
9. Selecting the best-performing adapter.
10. Evaluating the selected model on the test dataset.

## 5. Model Selection

The validation results include the following stages:

- Baseline model
- Full dataset training — Epoch 1
- Full dataset training — Epoch 2
- Human-labelled dataset training — Epoch 1

The best-performing adapter is selected based on validation Macro F1-score and saved in the best adapter directory.

The model selection information is available in `best_selection.json`.

## 6. Evaluation Metrics

The model performance is assessed using:

- Accuracy
- Precision
- Recall
- F1-score
- Macro F1-score
- Classification reports
- Confusion matrices
- Validation performance comparison
- Test prediction analysis

## 7. Error Analysis

Incorrect predictions are examined to identify limitations in multilingual stance classification. Separate validation and test error reports are maintained for further analysis.

## 8. Model Storage

The trained adapter weights and complete tokenizer are hosted on Hugging Face because of GitHub's browser upload size limitations.

Model repository:

https://huggingface.co/rupanshi-dhanger/climate-stance-detection

Training checkpoints are retained separately for reproducibility and potential future training.

## 9. Project Resources

- [Training Notebook](../models/Gemma3_12B_QLoRA.ipynb)
- [Model Configuration](../models/gemma_qlora/)
- [Evaluation Results](../results/Gemma_QLoRA/)
- [Best Model Selection](../results/Gemma_QLoRA/best_selection.json)
- [Evaluation Metrics](../results/Gemma_QLoRA/metrics.csv)
- [Validation Comparison](../results/Gemma_QLoRA/validation_comparison.png)

## 10. Contributor

Moksh — Gemma 3 12B QLoRA model fine-tuning, training, evaluation, model selection and error analysis.
