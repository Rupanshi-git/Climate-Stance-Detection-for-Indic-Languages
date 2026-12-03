# XLM-RoBERTa — Climate Stance Detection

## Overview

XLM-RoBERTa is a multilingual transformer-based model fine-tuned for climate stance detection in Hindi and Bengali social media comments.

## Classification Labels

- Favour
- Against
- None

## Model Files

- `config.json`: Model architecture and configuration.
- `inference_config.json`: Inference configuration.
- `label_mapping.json`: Mapping between class labels and numerical IDs.
- `tokenizer.json`: Tokenizer vocabulary and processing configuration.
- `tokenizer_config.json`: Tokenizer settings.
- `special_tokens_map.json`: Special token mappings.
- `sentencepiece.bpe.model`: SentencePiece tokenization model.
- `training_args.bin`: Saved training arguments.

## Training Implementation

The training notebook is available in the parent models directory as `XLMR_Climate_Stance_Detection.ipynb`.

## Model Weights

The trained model weights are stored separately due to their large size. The configuration and tokenizer files alone are not sufficient to reproduce the trained model's predictions.

## Contributor

Molly Agarwal — XLM-RoBERTa model training, evaluation and documentation.
