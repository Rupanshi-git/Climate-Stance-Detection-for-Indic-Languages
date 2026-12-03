# FastAPI Backend – Indic Climate Stance Detection

## Overview

This backend provides real-time multilingual climate stance
classification using a fine-tuned Gemma 3 12B QLoRA model.

It processes Hindi and Bengali comments and classifies them
into three stance categories:

- Favour
- Against
- None

The target claim is:
"Climate change and global warming is a serious concern."

## Technologies Used

- Python
- FastAPI
- Uvicorn
- PyTorch
- Transformers
- Unsloth
- PEFT
- BitsAndBytes
- Pandas
- Pydantic
- Google Colab
- Cloudflare Tunnel

## Model Configuration

- Base Model: unsloth/gemma-3-12b-it-unsloth-bnb-4bit
- Fine-tuning Technique: QLoRA
- Quantization: 4-bit
- LoRA Rank: 16
- LoRA Alpha: 32
- Supported Languages: Hindi and Bengali
- GPU Environment: NVIDIA Tesla T4

## Trained Model Repository

https://huggingface.co/rupanshi-dhanger/climate-stance-detection

The trained adapter is hosted on Hugging Face.
The backend loads the base model and applies the fine-tuned
QLoRA adapter during inference.

No retraining is required.

## API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| / | GET | Backend homepage |
| /health | GET | Backend and model status |
| /predict | POST | Single-text prediction |
| /predict_batch | POST | Batch text prediction |
| /predict_csv | POST | CSV file prediction |
| /docs | GET | Interactive API documentation |
| /openapi.json | GET | OpenAPI schema |

## Single Prediction Example

Request:

```json
{
  "text": "जलवायु परिवर्तन एक गंभीर समस्या है।"
}
```

Example response:

```json
{
  "predicted_stance": "Favour",
  "confidence": 99.96
}
```

The confidence value represents an individual prediction,
not the overall model accuracy.

## Batch Prediction

The backend supports batch prediction with a maximum
of eight comments per request.

The frontend automatically divides larger CSV files
into smaller batches.

### Input CSV

- id
- text

### Output CSV

- id
- predicted_stance

## Deployment Architecture

User
  -> Hugging Face Static Frontend
  -> Cloudflare HTTPS Tunnel
  -> FastAPI Backend on Google Colab
  -> Gemma 3 12B + QLoRA Adapter
  -> Stance Prediction
  -> Frontend Response

## How to Run the Backend

1. Open Climate_Stance_Deployment.ipynb in Google Colab.
2. Select a GPU runtime, preferably NVIDIA Tesla T4.
3. Install the dependencies using the notebook cells.
4. Load the base model and trained QLoRA adapter.
5. Initialize the prediction functions.
6. Start the FastAPI server using Uvicorn.
7. Run the backend compatibility update cells.
8. Test the health and prediction endpoints.
9. Start the Cloudflare Tunnel.
10. Copy the generated public backend URL.
11. Update API_BASE_URL in the frontend script.js.
12. Test single-text and bulk CSV predictions.

## Public Application

https://rupanshi-dhanger-climate-stance-detection.hf.space

## Deployment Limitations

- The current deployment is an academic demonstration.
- The backend requires an active GPU runtime.
- Cloudflare Quick Tunnel URLs are temporary.
- Predictions stop when the Colab runtime disconnects.
- Permanent 24/7 availability is not guaranteed.
- Free managed Colab restricts public web-service hosting.
- API authentication and production security improvements
  are required before permanent public deployment.

## Contribution

Backend deployment, API integration, frontend-backend
communication and application deployment: Rupanshi.

