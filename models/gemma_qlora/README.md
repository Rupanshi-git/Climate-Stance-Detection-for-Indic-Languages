## Project Overview

This model is a fine-tuned Gemma 3 12B instruction-tuned language model for multilingual climate stance detection in Hindi and Bengali.

### Model Configuration

- Base model: unsloth/gemma-3-12b-it-unsloth-bnb-4bit
- Fine-tuning technique: QLoRA
- Quantization: 4-bit
- LoRA rank: 16
- LoRA alpha: 32
- Frameworks: PyTorch, Transformers, PEFT and Unsloth

### Classification Labels

- Favour
- Against
- None

### Target Claim

Climate change and global warming is a serious concern.

### Trained Model

The trained adapter weights are hosted on Hugging Face due to their large size.

https://huggingface.co/rupanshi-dhanger/climate-stance-detection

### Training Notebook

[Gemma 3 12B QLoRA Training Notebook](../Gemma3_12B_QLoRA.ipynb)

### Contributor

Moksh Varshney — Gemma model fine-tuning, training and evaluation.
