# MuRIL — Climate Stance Detection

## Overview

MuRIL (Multilingual Representations for Indian Languages) is a pretrained multilingual language model developed by Google for understanding Indian languages.

In this project, MuRIL is fine-tuned for climate stance detection in Hindi and Bengali social media comments.

## Target Claim

Climate change and global warming is a serious concern.

## Classification Labels

- Favour
- Against
- None

## Model Architecture

MuRIL uses a transformer-based encoder architecture that generates contextual representations of input text. A sequence classification head predicts the corresponding stance category.

## Training Workflow

- Multilingual dataset preparation
- Text tokenization
- Stance label encoding
- Model fine-tuning
- Validation and performance evaluation
- Model and tokenizer storage
- Prediction and error analysis

## Evaluation Metrics

- Accuracy
- Precision
- Recall
- Macro F1-score
- Confusion matrix
- Classification report

## Training Notebook

[MuRIL Training Notebook](../MuRIL_Climate_Stance_Detection%20(1).ipynb)

## Contributor

Shagun — MuRIL model training, fine-tuning, evaluation and performance analysis.
