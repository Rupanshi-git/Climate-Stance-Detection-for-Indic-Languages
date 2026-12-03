# Deployment Guide

## Indic Climate Stance Detection

## 1. Introduction

The Indic Climate Stance Detection application is designed
to identify the stance of Hindi and Bengali comments
towards climate change and global warming.

The application classifies input text into three categories:

- Favour
- Against
- None

The deployed application uses a fine-tuned Gemma 3 12B
model with QLoRA-based parameter-efficient fine-tuning.

## 2. Deployment Objectives

- Provide a publicly accessible web interface.
- Enable real-time stance prediction.
- Support Hindi and Bengali text.
- Support individual text prediction.
- Support bulk CSV file prediction.
- Allow users to download prediction results.
- Avoid retraining the model during deployment.

## 3. Technology Stack

| Component | Technology |
|-----------|------------|
| Frontend | HTML, CSS, JavaScript |
| Frontend Hosting | Hugging Face Static Spaces |
| Backend | FastAPI |
| API Server | Uvicorn |
| Computing Environment | Google Colab |
| GPU | NVIDIA Tesla T4 |
| Public Backend Connection | Cloudflare Tunnel |
| Base Model | Gemma 3 12B |
| Fine-tuning | QLoRA |
| Model Storage | Hugging Face Hub |
| Data Processing | Pandas |
| Source Code Management | GitHub |

## 4. System Architecture

```mermaid
flowchart TD
    A[User] --> B[Hugging Face Frontend]
    B --> C[Cloudflare HTTPS Tunnel]
    C --> D[FastAPI Backend]
    D --> E[Google Colab GPU Runtime]
    E --> F[Gemma 3 12B Base Model]
    G[Hugging Face QLoRA Adapter] --> F
    F --> H[Stance Prediction]
    H --> I[API Response]
    I --> B
    B --> J[Display or Download Results]
```

## 5. Model Deployment

The trained QLoRA adapter is hosted in a Hugging Face
model repository.

Model repository:

https://huggingface.co/rupanshi-dhanger/climate-stance-detection

During backend initialization:

1. The required Python libraries are installed.
2. The Gemma 3 12B base model is loaded.
3. The trained QLoRA adapter is applied.
4. The tokenizer is initialized.
5. The model is prepared for inference.
6. Prediction functions are initialized.

This approach allows the trained model to be reused
without repeating the training process.

## 6. Backend Deployment

The backend is implemented using FastAPI and executed
in a Google Colab GPU environment for demonstration.

Backend source:

[Backend Notebook](../deployment/backend/Climate_Stance_Deployment.ipynb)

### API Endpoints

| Endpoint | Method | Purpose |
|----------|--------|---------|
| /health | GET | Check backend availability |
| /predict | POST | Predict stance for one comment |
| /predict_batch | POST | Predict multiple comments |
| /predict_csv | POST | Process CSV input |
| /docs | GET | Interactive API documentation |

The backend receives user input, processes it through
the trained model and returns the predicted stance.

## 7. Cloudflare Tunnel Integration

The FastAPI server runs inside the computing environment.

Cloudflare Tunnel provides a temporary public HTTPS URL
through which the frontend can communicate with the backend.

The generated URL is configured in the frontend JavaScript
file using the API_BASE_URL variable.

Whenever the tunnel is restarted, the frontend configuration
must be updated with the newly generated URL.

## 8. Frontend Deployment

The frontend is hosted using Hugging Face Static Spaces.

Frontend source files:

- index.html
- style.css
- script.js
- README.md

[Frontend Source Code](../deployment/huggingface/)

Public application:

https://rupanshi-dhanger-climate-stance-detection.hf.space

The frontend provides two prediction modes.

### 8.1 Single Text Prediction

1. Enter a Hindi or Bengali comment.
2. Click the prediction button.
3. The frontend sends the input to the backend API.
4. The trained model predicts the stance.
5. The result is displayed on the webpage.

### 8.2 Bulk CSV Prediction

1. Upload a CSV file containing id and text columns.
2. Start the prediction process.
3. The frontend sends comments to the backend in batches.
4. The backend predicts the stance of each comment.
5. The application generates an output CSV file.
6. Download the prediction results.

### Input CSV Format

```csv
id,text
1,जलवायु परिवर्तन एक गंभीर समस्या है।
2,জলবায়ু পরিবর্তন একটি গুরুতর সমস্যা।
```

### Example Output CSV Format

```csv
id,predicted_stance
1,Favour
2,Favour
```

## 9. How to Run the Application

### Backend Setup

1. Open the backend deployment notebook.
2. Select a compatible GPU environment.
3. Install the dependencies specified in the notebook.
4. Load the base model and trained adapter.
5. Initialize the prediction functions.
6. Start the FastAPI server.
7. Test the health endpoint.
8. Establish the Cloudflare Tunnel where permitted.
9. Copy the generated backend URL.

### Frontend Setup

1. Open the Hugging Face Space.
2. Navigate to Files and versions.
3. Open script.js.
4. Update API_BASE_URL with the active backend URL.
5. Save and commit the changes.
6. Open the application.
7. Test individual and CSV-based predictions.

## 10. Deployment Testing

The following functionality should be verified:

- Backend health endpoint
- Model loading
- Hindi text prediction
- Bengali text prediction
- Favour, Against and None classification
- Frontend-backend communication
- CSV file upload
- Batch prediction
- CSV result generation
- Result download
- Invalid input handling
- Backend connection error handling

## 11. Deployment Limitations

- The backend requires an active computing environment.
- GPU resources are required for the current configuration.
- Cloudflare Quick Tunnel URLs are temporary.
- Predictions are unavailable when the backend stops.
- Permanent 24/7 availability is not guaranteed.
- Free managed Google Colab restricts web-service hosting.
- Persistent deployment requires a suitable hosting service.
- Production deployment requires authentication, rate
  limiting and additional security measures.

## 12. Security Considerations

- Access tokens must not be committed to GitHub.
- Credentials must be stored securely.
- User input should be validated before inference.
- Uploaded CSV files should be processed securely.
- Model access must comply with the original model license.

## 13. Future Improvements

- Streamlit-based alternative frontend.
- Persistent GPU backend hosting.
- Permanent API endpoint.
- Improved inference speed.
- Enhanced multilingual support.
- API authentication and monitoring.
- Improved scalability for large CSV files.

## 14. Project Links

### GitHub Repository

https://github.com/Rupanshi-git/Climate-Stance-Detection-for-Indic-Languages

### Hugging Face Model

https://huggingface.co/rupanshi-dhanger/climate-stance-detection

### Hugging Face Application

https://rupanshi-dhanger-climate-stance-detection.hf.space

## 15. Contribution

Deployment and Application Integration: Rupanshi

Responsibilities:

- Trained model deployment
- Hugging Face model repository setup
- FastAPI backend deployment
- GPU-based inference integration
- Cloudflare Tunnel configuration
- Frontend-backend API integration
- Public web application deployment
- Single and bulk CSV prediction integration
- Deployment documentation

## 16. Conclusion

The deployment integrates a fine-tuned multilingual
language model with a user-friendly web interface.

It enables users to perform climate stance detection
without requiring local model training or installation
of machine learning libraries.

The system demonstrates the practical application of
large language models, parameter-efficient fine-tuning,
REST APIs and web-based machine learning deployment.
