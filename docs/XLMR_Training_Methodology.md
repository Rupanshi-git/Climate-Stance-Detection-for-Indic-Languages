# XLM-RoBERTa Training Methodology

## 1. Introduction

XLM-RoBERTa is a multilingual transformer-based language model used for climate stance detection in Hindi and Bengali social media comments.

## 2. Problem Statement

The objective is to identify the stance expressed in a given comment towards climate change and global warming.

The classification categories are:

- Favour
- Against
- None

## 3. Model Architecture

XLM-RoBERTa uses a transformer encoder architecture with multilingual contextual representations. A sequence classification head is used to predict the stance category.

## 4. Training Workflow

The general training pipeline consists of:

1. Loading the multilingual climate stance dataset.
2. Preparing text and corresponding stance labels.
3. Tokenizing the input text using the XLM-RoBERTa tokenizer.
4. Encoding stance labels into numerical representations.
5. Fine-tuning the pretrained model for sequence classification.
6. Evaluating model performance.
7. Saving the trained model and tokenizer.
8. Generating evaluation reports and performance visualizations.

## 5. Evaluation Metrics

The model evaluation includes:

- Accuracy
- Precision
- Recall
- F1-score
- Class-wise performance
- Language-wise performance
- Confusion matrix
- Training and validation performance

## 6. Error Analysis

Correctly classified and misclassified samples are examined to understand model performance across different stance categories and languages.

## 7. Implementation and Results

- [Training Notebook](../models/XLMR_Climate_Stance_Detection.ipynb)
- [Model Configuration](../models/xlmr/)
- [Evaluation Results](../results/XLMR/)

The training notebook contains the implementation details, while the evaluation directory contains numerical results, prediction files and performance visualizations.

## 8. Contributor

Molly Agarwal — XLM-RoBERTa model training, evaluation, performance analysis and documentation.
