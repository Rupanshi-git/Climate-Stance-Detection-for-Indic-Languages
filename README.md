# Climate Stance Detection for Indic Languages

### Multilingual Climate Stance Classification using Transformers and Large Language Models

**Team Code Minions**

**Faculty Mentor:** Dr. Supriya Chanda

---

## 1. Project Overview

Climate Stance Detection for Indic Languages is a Natural Language Processing project designed to identify public opinions towards climate change and global warming in Hindi and Bengali.

The project investigates the effectiveness of multilingual transformer-based models and large language models for understanding climate-related discussions, including native-script, Romanised and code-mixed comments.

The system classifies input text into three stance categories using pretrained language models, task-specific fine-tuning and multilingual contextual representations.

Six different models are explored, including multilingual transformer encoders and QLoRA-fine-tuned large language models. Gemma 3 12B QLoRA is selected as the final deployed model.

The project also provides a public web application supporting individual text predictions and bulk CSV-based stance classification.

## 2. Problem Statement

Climate change discussions increasingly occur in regional languages across social media platforms. However, most existing stance detection datasets and NLP systems primarily focus on English.

Hindi and Bengali climate-related comments present several challenges:

- Limited availability of annotated regional-language datasets.
- Complex linguistic and grammatical structures.
- Romanised and code-mixed text.
- Sarcasm, negation and implicit opinions.
- Difficulty distinguishing neutral statements from opposing viewpoints.
- Limited computational resources for training large language models.

This project addresses these challenges by developing and evaluating multilingual climate stance detection models.

## 3. Target Claim and Classification Labels

The system identifies the stance of an input comment towards the following claim:

**“Climate change and global warming is a serious concern.”**

| Label   | Description                                                                              |
| ------- | ---------------------------------------------------------------------------------------- |
| Favour  | Supports the claim, expresses concern or acknowledges climate change as a serious issue. |
| Against | Opposes, denies, dismisses or mocks the seriousness of climate change.                   |
| None    | Does not express a clear stance towards the target claim.                                |

### Example Predictions

| Input Text                                  | Language | Expected Stance |
| ------------------------------------------- | -------- | --------------- |
| जलवायु परिवर्तन एक गंभीर समस्या है।         | Hindi    | Favour          |
| ग्लोबल वार्मिंग सिर्फ एक अफवाह है।          | Hindi    | Against         |
| आज मौसम कैसा रहेगा?                         | Hindi    | None            |
| জলবায়ু পরিবর্তন একটি গুরুতর সমস্যা।        | Bengali  | Favour          |
| জলবায়ু পরিবর্তন নিয়ে এত চিন্তার কিছু নেই। | Bengali  | Against         |
| আজকের আবহাওয়া কেমন?                        | Bengali  | None            |
| Climate change ko seriously lena chahiye.   | Hinglish | Favour          |

## 4. Project Objectives

- Develop a multilingual climate stance detection system.
- Construct and verify a balanced Hindi–Bengali stance dataset.
- Explore multilingual transformer-based language models.
- Fine-tune large language models using parameter-efficient techniques.
- Compare models using standard classification metrics.
- Investigate model performance across languages and stance categories.
- Reduce computational requirements using quantization and LoRA.
- Develop an accessible web-based prediction interface.
- Support single-comment and bulk CSV predictions.
- Maintain reproducible training notebooks, evaluation results and documentation.

## 5. Dataset

The project uses a custom-curated multilingual climate stance dataset containing 3,000 comments organized into 1,500 parallel Hindi–Bengali pairs.

### 5.1 Dataset Statistics

| Attribute               | Value |
| ----------------------- | ----: |
| Total comments          | 3,000 |
| Parallel language pairs | 1,500 |
| Hindi comments          | 1,500 |
| Bengali comments        | 1,500 |
| Human-labelled comments | 1,000 |
| AI-generated comments   | 2,000 |
| Favour samples          | 1,000 |
| Against samples         | 1,000 |
| None samples            | 1,000 |
| Number of classes       |     3 |

### 5.2 Dataset Sources

The dataset consists of two major components.

**Human-labelled data**

- 1,000 comments organized into 500 parallel language pairs.
- Derived from climate stance resources, including GWStance and SemEval-2016.
- Translated into Hindi and Bengali.
- Manually verified and labelled by team members.

**Synthetic data**

- 2,000 AI-generated comments organized into 1,000 parallel language pairs.
- Generated using structured prompts.
- Includes diverse climate-related opinions.
- Contains Romanised Hindi, Banglish and Hinglish examples.
- Designed to improve linguistic and stance diversity.

### 5.3 Dataset Attributes

| Column            | Description                                     |
| ----------------- | ----------------------------------------------- |
| text              | Input climate-related comment                   |
| label             | Stance classification label                     |
| language          | Language of the comment                         |
| original_id       | Identifier connecting parallel language samples |
| source            | Human-labelled or synthetic source              |
| label_id          | Numerical label representation                  |
| script_type       | Script or text representation type              |
| semantic_group_id | Identifier for semantically related samples     |
| review_status     | Annotation verification status                  |

### 5.4 Dataset Splitting

| Split      | Samples | Percentage |
| ---------- | ------: | ---------: |
| Training   |   2,700 |        90% |
| Validation |     150 |         5% |
| Testing    |     150 |         5% |
| Total      |   3,000 |       100% |

The validation and test datasets contain only human-labelled comments.

### 5.5 Data Quality and Leakage Prevention

The dataset preparation process includes:

- Missing-value verification.
- Stance label verification.
- Translation verification.
- Class balancing.
- Duplicate and near-duplicate identification.
- Semantic grouping.
- Unicode normalization.
- Whitespace normalization.
- Group-disjoint dataset splitting.

Hindi and Bengali counterparts of the same comment are maintained within the same dataset split to prevent cross-split information leakage.

The training workflow also checks for overlapping original identifiers, semantic group identifiers and normalized text.

## 6. Models Implemented

The project explores six pretrained language models.

| Model        | Architecture                     | Approach                    |
| ------------ | -------------------------------- | --------------------------- |
| IndicBERT v2 | Multilingual Transformer Encoder | Sequence classification     |
| mBERT        | Multilingual Transformer Encoder | Sequence classification     |
| MuRIL        | Multilingual Transformer Encoder | Sequence classification     |
| XLM-RoBERTa  | Multilingual Transformer Encoder | Sequence classification     |
| Qwen3-8B     | Decoder-only Transformer LLM     | QLoRA fine-tuning           |
| Gemma 3 12B  | Decoder-only Transformer LLM     | Two-stage QLoRA fine-tuning |

### 6.1 IndicBERT v2

IndicBERT v2 is a multilingual pretrained language model developed by AI4Bharat for Indian language NLP tasks.

**Base model:** `ai4bharat/indic-bert-v2`

Key features:

- Indian language contextual understanding.
- Multilingual tokenization.
- Transformer encoder architecture.
- Task-specific sequence classification.
- Fine-tuning for Hindi and Bengali stance detection.

The model generates contextual text representations and uses a classification head to predict the stance category.

### 6.2 Multilingual BERT (mBERT)

Multilingual BERT is a pretrained transformer encoder designed to process multiple languages using shared representations.

Key features:

- Multilingual contextual embeddings.
- Bidirectional self-attention.
- Cross-lingual knowledge transfer.
- Fine-tuning for text classification.
- Shared multilingual vocabulary.

mBERT provides an additional multilingual encoder comparison for the stance detection task.

### 6.3 MuRIL

MuRIL stands for Multilingual Representations for Indian Languages.

It is designed to improve language understanding for Indian languages, including native-script and transliterated text.

Key features:

- Indian language-focused pretraining.
- Multilingual contextual representations.
- Support for transliterated text.
- Transformer-based sequence classification.
- Regional-language NLP capabilities.

MuRIL is particularly relevant to the project because the dataset contains Hindi, Bengali and Romanised language examples.

### 6.4 XLM-RoBERTa

XLM-RoBERTa is a multilingual transformer encoder pretrained across 100 languages.

**Base model:** `FacebookAI/xlm-roberta-base`

Key features:

- Cross-lingual language representations.
- Multilingual contextual embeddings.
- Transformer encoder architecture.
- Sentence-level classification.
- Transfer learning for multilingual NLP.

XLM-RoBERTa serves as the encoder baseline in the final same-split model comparison.

### 6.5 Qwen3-8B

Qwen3-8B is a decoder-only large language model developed by the Qwen team.

**Base model:** `unsloth/Qwen3-8B-unsloth-bnb-4bit`

Key features:

- Approximately 8 billion parameters.
- Decoder-only Transformer architecture.
- Multilingual language understanding.
- Instruction-based classification.
- 4-bit model quantization.
- Parameter-efficient QLoRA fine-tuning.

Qwen3 is used to investigate the effectiveness of large language models for multilingual climate stance classification.

### 6.6 Gemma 3 12B — Final Deployed Model

Gemma 3 is an open-weight large language model family developed by Google DeepMind.

**Base model:** `unsloth/gemma-3-12b-it-unsloth-bnb-4bit`

Key features:

- Approximately 12 billion parameters.
- Instruction-tuned language model.
- Multilingual contextual understanding.
- 4-bit NF4 quantization.
- Low-Rank Adaptation.
- Two-stage QLoRA fine-tuning.
- Answer-token-only training.
- Validation-based adapter selection.
- Controlled three-class stance prediction.

The model uses its existing language modelling head instead of introducing a separate classification head.

Gemma 3 12B QLoRA is selected as the final deployed model based on the observed evaluation results.

## 7. System Architecture

The overall system consists of dataset preparation, model training, evaluation, model selection and deployment.

**System Workflow**

```text
Hindi and Bengali Climate Dataset
                |
                v
Data Cleaning and Label Verification
                |
                v
Unicode and Whitespace Normalization
                |
                v
Group-Disjoint Dataset Splitting
                |
                v
Tokenization and Input Preparation
                |
                v
+-------------------------------------+
|       Model Training Pipeline       |
|                                     |
|  IndicBERT v2    mBERT               |
|  MuRIL           XLM-RoBERTa         |
|  Qwen3-8B        Gemma 3 12B         |
+-------------------------------------+
                |
                v
Model Evaluation and Comparison
                |
                v
Best Adapter Selection
                |
                v
Gemma 3 12B QLoRA
                |
                v
FastAPI Backend
                |
                v
Hugging Face Web Application
                |
                v
Favour / Against / None
```

## 8. Proposed Gemma Model Architecture

The final model uses a structured prompt-based classification approach.

```text
Input Hindi / Bengali Comment
                |
                v
Text Preprocessing
                |
                v
Structured Prompt Template
                |
                v
Tokenization
                |
                v
+--------------------------------------+
|          Gemma 3 12B Model           |
|                                      |
|  Frozen 4-bit Quantized Base Weights |
|                  +                   |
|       Trainable LoRA Adapters        |
|                                      |
|      Transformer Decoder Layers     |
|       Language Modelling Head       |
+--------------------------------------+
                |
                v
Last-Token Logits: A, B, C
                |
                v
Softmax Probability Distribution
                |
                v
+---------+---------+---------+
| Against | Favour  |  None   |
|    A    |    B    |    C    |
+---------+---------+---------+
```

### 8.1 Preprocessing

Input comments undergo Unicode NFC normalization and whitespace normalization.

The preprocessing approach preserves contextual information, negation and linguistic expressions required for stance detection.

### 8.2 Prompt Engineering

The input comment is formatted using a structured prompt containing:

- Target climate change claim.
- Stance classification instructions.
- Class definitions.
- Input language.
- Input comment.
- Rules for handling negation and sarcasm.
- Expected answer format.

The answer-token mapping is:

| Answer Token | Stance  |
| ------------ | ------- |
| A            | Against |
| B            | Favour  |
| C            | None    |

### 8.3 Tokenization

The formatted input is converted into numerical token IDs using the pretrained model tokenizer.

The maximum sequence length used in the Gemma training workflow is 256 tokens.

### 8.4 Prediction Mechanism

The model extracts the logits associated with the three answer tokens at the final input position.

Softmax converts these logits into normalized class probabilities.

The class with the highest score is returned as the predicted stance.

This approach avoids unrestricted text generation and eliminates the need to parse lengthy model-generated responses.

## 9. QLoRA Fine-Tuning

QLoRA stands for Quantized Low-Rank Adaptation.

It combines model quantization with parameter-efficient fine-tuning, allowing large pretrained language models to be adapted using limited GPU resources.

### 9.1 Quantization

The pretrained base model is loaded using 4-bit NF4 quantization.

Quantization reduces the memory required to store model weights while retaining the pretrained model's language understanding capabilities.

### 9.2 Low-Rank Adaptation

Instead of updating all original model parameters, LoRA introduces smaller trainable matrices into selected neural network layers.

The original pretrained weights remain frozen.

The LoRA adapters learn task-specific information related to climate stance classification.

### 9.3 Gemma LoRA Configuration

| Parameter               | Configuration                  |
| ----------------------- | ------------------------------ |
| Base model              | Gemma 3 12B IT                 |
| Quantization            | 4-bit NF4                      |
| LoRA rank               | 16                             |
| LoRA alpha              | 32                             |
| LoRA dropout            | 0                              |
| Attention projections   | q_proj, k_proj, v_proj, o_proj |
| MLP projections         | gate_proj, up_proj, down_proj  |
| Maximum sequence length | 256                            |
| Training framework      | Unsloth                        |
| Optimizer               | AdamW 8-bit                    |
| Hardware                | NVIDIA Tesla T4 GPU            |
| Random seed             | 42                             |

The vision tower of Gemma is not fine-tuned because the project focuses exclusively on text classification.

## 10. Two-Stage Gemma Training Strategy

The final Gemma model is trained using a two-stage fine-tuning approach.

### Stage 1 — Full Dataset Fine-Tuning

The model is trained on all 2,700 training samples, consisting of:

- 700 human-labelled samples.
- 2,000 synthetic samples.

The purpose of this stage is to expose the model to diverse multilingual stance expressions.

### Stage 2 — Human-Only Fine-Tuning

The best adapter from Stage 1 is further trained using the 700 human-labelled training samples.

This stage emphasizes human annotation conventions and reduces dependence on synthetic training patterns.

### Training Configuration

| Hyperparameter        |         Stage 1 |        Stage 2 |
| --------------------- | --------------: | -------------: |
| Training samples      |           2,700 |            700 |
| Epochs                |               2 |              1 |
| Learning rate         |            5e-5 |           2e-5 |
| Batch size            |               1 |              1 |
| Gradient accumulation |              16 |             16 |
| Optimizer steps       |             338 |             44 |
| Warm-up steps         |              10 |             10 |
| Weight decay          |            0.01 |           0.01 |
| Gradient clipping     |             0.3 |            0.3 |
| Scheduler             |          Cosine |         Cosine |
| Training duration     | Approx. 127 min | Approx. 18 min |

### Training Workflow

```text
Pretrained Gemma 3 12B
           |
           v
4-bit Quantization
           |
           v
Initialize LoRA Adapters
           |
           v
Stage 1: Full Dataset Training
2,700 Samples | 2 Epochs
           |
           v
Validation and Adapter Selection
           |
           v
Stage 2: Human-Only Training
700 Samples | 1 Epoch
           |
           v
Select Best Adapter by Macro F1
           |
           v
Final Test Evaluation
           |
           v
Save Adapter and Tokenizer
```

### Answer-Token Loss

The model is trained using cross-entropy loss on the correct answer token.

Prompt tokens are masked during loss calculation so that training focuses on predicting the correct stance rather than reproducing the complete prompt.

## 11. Evaluation Metrics

The models are evaluated using standard classification metrics:

- Accuracy
- Precision
- Recall
- F1-score
- Macro F1-score
- Weighted F1-score, where available
- Matthews Correlation Coefficient, where available
- Classification reports
- Confusion matrices
- Language-wise performance
- Error analysis

Macro F1 is the primary metric for final Gemma adapter selection because it gives equal importance to all stance categories.

## 12. Experimental Results

### 12.1 Gemma Validation Performance

| Training Candidate        |  Accuracy |  Macro F1 |
| ------------------------- | --------: | --------: |
| Baseline — No Fine-Tuning |     66.7% |     63.8% |
| Full Dataset — Epoch 1    |     78.7% |     78.9% |
| Full Dataset — Epoch 2    |     80.7% |     80.9% |
| Human-Only — Epoch 1      | **82.0%** | **82.3%** |

The human-only fine-tuned adapter achieved the highest validation Macro F1 and was selected for final testing.

### 12.2 Final Model Comparison

The following models were evaluated on the same 150-comment human-labelled test dataset.

| Model             | Test Accuracy | Test Macro F1 |
| ----------------- | ------------: | ------------: |
| XLM-RoBERTa-base  |         63.3% |         63.7% |
| Qwen3-8B QLoRA    |         81.3% |         82.0% |
| Gemma 3 12B QLoRA |     **83.3%** |     **83.4%** |

Gemma achieved the highest observed performance in this comparison.

However, the difference between Gemma and Qwen3 is small, and the available evaluation does not establish statistically significant superiority of Gemma over Qwen3.

### 12.3 Earlier Transformer Encoder Experiments

Earlier experiments involving IndicBERT v2, MuRIL and mBERT were evaluated on a different validation split containing 1,209 samples.

| Model        | Validation Macro F1 — Approximate |
| ------------ | --------------------------------: |
| IndicBERT v2 |                               74% |
| MuRIL        |                               72% |
| mBERT        |                               65% |

These results are retained for documentation and historical comparison.

They should not be directly ranked against the final 150-sample test results because the evaluation splits are different.

### 12.4 Final Gemma Evaluation

| Metric                | Score |
| --------------------- | ----: |
| Test Accuracy         | 83.3% |
| Macro Precision       | 83.1% |
| Macro Recall          | 84.6% |
| Macro F1-score        | 83.4% |
| Correct Predictions   |   125 |
| Incorrect Predictions |    25 |
| Total Test Samples    |   150 |

### 12.5 Language-Wise Performance

| Language | Accuracy | Precision | Recall | Macro F1 |
| -------- | -------: | --------: | -----: | -------: |
| Hindi    |    85.3% |     85.4% |  87.1% |    85.5% |
| Bengali  |    81.3% |     81.6% |  82.0% |    81.4% |
| Overall  |    83.3% |     83.1% |  84.6% |    83.4% |

### 12.6 Gemma Confusion Matrix

Rows represent actual classes, and columns represent predicted classes.

| Actual / Predicted | Against | Favour | None |
| ------------------ | ------: | -----: | ---: |
| Against            |      45 |      0 |    1 |
| Favour             |       1 |     35 |    6 |
| None               |       8 |      9 |   45 |

### 12.7 Error Analysis

The final model correctly classified 125 out of 150 test comments.

The Against category achieved the highest recall, while the None category presented the greatest classification difficulty.

Common challenges include:

- Implicit opinions.
- Ambiguous statements.
- Sarcasm and negation.
- Neutral climate-related discussions.
- Policy criticism.
- Romanised and code-mixed expressions.

Detailed evaluation metrics, prediction files, classification reports and performance visualizations are maintained in the `results/` directory.

## 13. Application Features

The deployed application provides an accessible interface for multilingual climate stance prediction.

### Single Text Prediction

Users can enter an individual Hindi or Bengali comment and receive its predicted stance.

### Bulk CSV Prediction

Users can upload a CSV file containing comment identifiers and input text.

Example input:

```csv
id,text
1,Climate change ko seriously lena chahiye
2,ग्लोबल वार्मिंग सिर्फ एक अफवाह है
3,आज मौसम कैसा रहेगा
```

Example output:

```csv
id,stance
1,Favour
2,Against
3,None
```

The application allows users to download the generated prediction results as a CSV file.

### Additional Features

- Multilingual text input.
- Native-script and Romanised text support.
- Three-class stance classification.
- Web-based model inference.
- Batch prediction functionality.
- Downloadable prediction results.
- API-based frontend and backend integration.

## 14. Deployment Architecture

The final Gemma model is integrated into a public web application using Hugging Face, FastAPI, Google Colab and Cloudflare.

```text
                    User
                      |
                      v
         Hugging Face Static Space
             HTML / CSS / JS
                      |
                      v
           Cloudflare Quick Tunnel
                      |
                      v
               FastAPI Backend
                      |
                      v
          Google Colab Tesla T4 GPU
                      |
                      v
       Gemma 3 12B Quantized Base Model
                      +
        Trained QLoRA Adapter from HF
                      |
                      v
              Stance Prediction
                      |
                      v
          Display Result / CSV Export
```

### Deployment Components

| Component                 | Technology              |
| ------------------------- | ----------------------- |
| Frontend                  | HTML, CSS, JavaScript   |
| Frontend hosting          | Hugging Face Spaces     |
| Backend                   | FastAPI                 |
| Model hosting             | Hugging Face Model Hub  |
| Inference environment     | Google Colab            |
| GPU                       | NVIDIA Tesla T4         |
| Public backend connection | Cloudflare Quick Tunnel |
| Data processing           | Pandas and NumPy        |
| API communication         | HTTP and JSON           |

### API Endpoints

| Endpoint         | Purpose                          |
| ---------------- | -------------------------------- |
| `/health`        | Backend and model health check   |
| `/predict`       | Single-comment stance prediction |
| `/predict_batch` | Multiple-comment prediction      |
| `/predict_csv`   | CSV-based prediction             |

### Live Application

**Hugging Face Space:**

[https://rupanshi-dhanger-climate-stance-detection.hf.space](https://rupanshi-dhanger-climate-stance-detection.hf.space)

### Trained Model Repository

**Hugging Face Model Hub:**

[https://huggingface.co/rupanshi-dhanger/climate-stance-detection](https://huggingface.co/rupanshi-dhanger/climate-stance-detection)

### Deployment Availability

The frontend and trained adapter are hosted on Hugging Face.

The backend currently runs on Google Colab and is exposed using a temporary Cloudflare Quick Tunnel.

The prediction service requires an active Colab GPU session and backend tunnel. Consequently, the application is not guaranteed to provide continuous 24/7 inference availability.

A separate Streamlit deployment is considered future work.

## 15. Repository Structure

The repository organizes datasets, model implementations, evaluation results, deployment resources and documentation into dedicated directories.

```text
Climate-Stance-Detection-for-Indic-Languages/
|
|-- dataset/
|   |-- Dataset files
|   |-- Training datasets
|   |-- Validation datasets
|   |-- Test datasets
|   `-- Dataset documentation
|
|-- models/
|   |-- muril/
|   |-- xlmr/
|   |-- qwen3/
|   |-- gemma_qlora/
|   |
|   |-- IndicBERT_Climate_Stance_Detection.ipynb
|   |-- mBERT_Full_Dataset_Training_Evaluation.ipynb
|   |-- MuRIL_Climate_Stance_Detection (1).ipynb
|   |-- XLMR_Climate_Stance_Detection.ipynb
|   |-- Qwen3.ipynb
|   |-- Gemma3_12B_QLoRA.ipynb
|   `-- README.md
|
|-- results/
|   |-- IndicBERT evaluation results
|   |-- mBERT evaluation results
|   |-- MuRIL/
|   |-- XLMR/
|   |-- Qwen3/
|   |-- Gemma_QLoRA/
|   `-- README.md
|
|-- deployment/
|   |-- backend/
|   |   |-- Climate_Stance_Deployment.ipynb
|   |   |-- requirements.txt
|   |   `-- README.md
|   |
|   `-- huggingface/
|       |-- index.html
|       |-- style.css
|       |-- script.js
|       `-- README.md
|
|-- docs/
|-- notebooks/
|-- src/
`-- README.md
```

### Directory Description

| Directory  | Purpose                                                               |
| ---------- | --------------------------------------------------------------------- |
| dataset    | Dataset files, preprocessing resources and dataset documentation      |
| models     | Model training notebooks, configuration files and tokenizer artifacts |
| results    | Evaluation metrics, graphs, predictions and error analysis            |
| deployment | Frontend, backend and deployment resources                            |
| docs       | Technical documentation and deployment guides                         |
| notebooks  | Additional experimental notebooks                                     |
| src        | Supporting source code and utilities                                  |

Large model weights and adapter files that exceed GitHub upload limits are not duplicated unnecessarily in the repository.

The final Gemma adapter and tokenizer are maintained on Hugging Face Model Hub.

## 16. Technology Stack

### Programming and Development

- Python
- HTML
- CSS
- JavaScript

### Machine Learning and NLP

- PyTorch
- Hugging Face Transformers
- Hugging Face Datasets
- Unsloth
- PEFT
- LoRA
- QLoRA
- BitsAndBytes
- Scikit-learn
- SentencePiece

### Data Processing and Visualization

- Pandas
- NumPy
- Matplotlib
- Seaborn

### Deployment and Infrastructure

- FastAPI
- Uvicorn
- Google Colab
- Hugging Face Spaces
- Hugging Face Model Hub
- Cloudflare Tunnel

### Development and Collaboration

- GitHub
- Jupyter Notebook
- Google Colab
- Visual Studio Code

## 17. Installation and Usage

### 17.1 Clone the Repository

```bash
git clone https://github.com/Rupanshi-git/Climate-Stance-Detection-for-Indic-Languages.git

cd Climate-Stance-Detection-for-Indic-Languages
```

### 17.2 Create a Python Virtual Environment

```bash
python -m venv venv
```

Activate the environment on Windows:

```bash
venv\Scripts\activate
```

Activate the environment on Linux or macOS:

```bash
source venv/bin/activate
```

### 17.3 Install Backend Dependencies

```bash
pip install -r deployment/backend/requirements.txt
```

Individual model training notebooks may require additional dependencies. Follow the installation instructions provided inside the corresponding notebook.

### 17.4 Train or Evaluate a Model

1. Open the `models/` directory.
2. Select the notebook corresponding to the required model.
3. Open the notebook in Google Colab.
4. Enable a GPU runtime.
5. Install the required libraries.
6. Provide the appropriate dataset files.
7. Execute the preprocessing and training cells.
8. Evaluate the trained model.
9. Save model artifacts and evaluation results.

### 17.5 Run the Final Deployment

1. Open `deployment/backend/Climate_Stance_Deployment.ipynb` in Google Colab.
2. Enable a compatible GPU runtime.
3. Install the required dependencies.
4. Load the pretrained Gemma base model.
5. Load the trained QLoRA adapter from Hugging Face.
6. Start the FastAPI backend.
7. Establish the Cloudflare Quick Tunnel.
8. Configure the frontend with the active backend URL.
9. Open the Hugging Face Space.
10. Perform individual or bulk CSV predictions.

A GPU-enabled environment is recommended for Gemma and Qwen3 inference and fine-tuning.

## 18. Team Members and Contributions

**Team Name: Code Minions**

| Team Member    | Role                                                  | Responsibilities                                                                                                                                                |
| -------------- | ----------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Rupanshi       | Project Integration, IndicBERT v2 and Deployment Lead | IndicBERT v2 training and evaluation, application integration, FastAPI backend, frontend integration, Hugging Face deployment and CSV prediction functionality. |
| Aditya Utkarsh | Dataset and Data Preprocessing Lead                   | Dataset collection, multilingual dataset preparation, data cleaning, label verification, class balancing and dataset splitting.                                 |
| Shagun         | MuRIL and Qwen3 Model Development Lead                | MuRIL and Qwen3 training, fine-tuning, model configuration, evaluation and performance analysis.                                                                |
| Molly Agarwal  | XLM-RoBERTa Model Development Lead                    | XLM-RoBERTa training, fine-tuning, evaluation, classification reports, result visualization and inference development.                                          |
| Moksh Varshney | Gemma 3 12B QLoRA Model Development Lead              | Gemma quantization, QLoRA fine-tuning, two-stage training, adapter selection, evaluation and error analysis.                                                    |

### Collaborative Contributions

All team members contribute to:

- Dataset annotation and verification.
- Project research and development.
- Model comparison.
- Experimental evaluation.
- GitHub repository maintenance.
- Project documentation.
- Application testing.
- Final project presentation.

## 19. Key Project Contributions

- Custom-curated Hindi–Bengali climate stance dataset.
- Balanced three-class multilingual classification.
- Parallel-language semantic grouping.
- Leakage-aware dataset splitting.
- Exploration of six pretrained language models.
- Parameter-efficient QLoRA fine-tuning.
- Two-stage Gemma training strategy.
- Human-labelled validation and test evaluation.
- Controlled answer-token-based stance prediction.
- Public web-based inference interface.
- Single-comment and bulk CSV prediction functionality.
- Reproducible model notebooks and evaluation resources.

## 20. Limitations

Although the project demonstrates promising results, several limitations remain:

- The validation and test datasets contain only 150 comments each.
- A substantial portion of the training dataset is synthetic.
- Inter-annotator agreement was not formally recorded.
- Final Gemma results are based on a single training run and random seed.
- Sarcastic, ambiguous and neutral comments remain challenging.
- Performance on unseen regional dialects requires further investigation.
- Earlier encoder experiments use a different evaluation split.
- Large language models require significant computational resources.
- The temporary Colab backend does not guarantee continuous availability.
- The observed performance difference between Gemma and Qwen3 is not sufficient to establish statistically significant superiority.

## 21. Future Scope

Potential future improvements include:

- Expanding the human-labelled dataset.
- Supporting additional Indian languages.
- Improving Romanised and code-mixed text recognition.
- Evaluating all six models on an identical test dataset.
- Performing experiments using multiple random seeds.
- Improving annotation agreement and quality assessment.
- Exploring model distillation and additional quantization techniques.
- Improving neutral stance classification.
- Conducting systematic error analysis.
- Adding multilingual explainability features.
- Developing a persistent GPU-backed inference service.
- Completing an alternative Streamlit deployment.
- Supporting real-time analysis of climate-related discussions.

## 22. Ethical Considerations

The system is developed for academic research and multilingual NLP experimentation.

The project acknowledges the importance of:

- Responsible use of AI-generated training data.
- Transparency regarding dataset provenance.
- Respect for linguistic and cultural diversity.
- Fair evaluation across stance categories.
- Protection of personal and sensitive information.
- Avoiding unsupported claims about model performance.
- Responsible interpretation of automated predictions.

Predicted stance labels represent model-generated classifications and should not be interpreted as definitive judgments about an individual's beliefs or intentions.

## 23. References

1. A. T. Wasi et al., “Dhoroni: Exploring Bengali Climate Change and Environmental Views with a Multi-Perspective News Dataset and Natural Language Processing,” 2024.

   [https://arxiv.org/abs/2410.17225](https://arxiv.org/abs/2410.17225)

2. S. K. Morwadkar and H. D. Gadade, “A Survey of NLP Approaches for Climate Change Sentiment Analysis in Global and Indian Contexts.”

3. S. Shiwakoti et al., “Analyzing the Dynamics of Climate Change Discourse on Twitter: A New Annotated Corpus and Multi-Aspect Classification,” 2024.

   [https://aclanthology.org/2024.lrec-main.88/](https://aclanthology.org/2024.lrec-main.88/)

4. A. Upadhyaya et al., “A Multi-Task Model for Sentiment Aided Stance Detection of Climate Change Tweets,” 2023.

   [https://doi.org/10.1609/icwsm.v17i1.22194](https://doi.org/10.1609/icwsm.v17i1.22194)

5. R. Vaid et al., “Towards Fine-Grained Stance Detection of Climate Change Related Social Media Text,” 2022.

   [https://doi.org/10.18653/v1/2022.acl-srw.35](https://doi.org/10.18653/v1/2022.acl-srw.35)

6. Gemma Team, Google DeepMind, “Gemma 3 Technical Report,” 2025.

   [https://arxiv.org/abs/2503.19786](https://arxiv.org/abs/2503.19786)

7. T. Dettmers et al., “QLoRA: Efficient Finetuning of Quantized LLMs,” 2023.

   [https://arxiv.org/abs/2305.14314](https://arxiv.org/abs/2305.14314)

8. E. J. Hu et al., “LoRA: Low-Rank Adaptation of Large Language Models,” 2022.

   [https://arxiv.org/abs/2106.09685](https://arxiv.org/abs/2106.09685)

9. A. Conneau et al., “Unsupervised Cross-Lingual Representation Learning at Scale,” 2020.

   [https://doi.org/10.18653/v1/2020.acl-main.747](https://doi.org/10.18653/v1/2020.acl-main.747)

10. A. Yang et al., “Qwen3 Technical Report,” 2025.

    [https://arxiv.org/abs/2505.09388](https://arxiv.org/abs/2505.09388)

## 24. License and Usage

This repository is developed as an academic project.

The pretrained models, external datasets and third-party libraries remain subject to their respective licenses and usage conditions.

Users should review the applicable model and dataset licenses before redistribution, modification or commercial use.

## 25. Acknowledgements

We express our sincere gratitude to Dr. Supriya Chanda for her guidance, valuable feedback and continuous support throughout the development of this project.

We also acknowledge Bennett University, AI4Bharat, Google DeepMind, the Qwen team, Hugging Face, Unsloth and the open-source machine learning community for providing resources and technologies that supported this work.

## 26. Project Links

| Resource             | Link                                                                                                          |
| -------------------- | ------------------------------------------------------------------------------------------------------------- |
| GitHub Repository    | [Source Code and Documentation](https://github.com/Rupanshi-git/Climate-Stance-Detection-for-Indic-Languages) |
| Hugging Face Model   | [Trained Gemma Adapter](https://huggingface.co/rupanshi-dhanger/climate-stance-detection)                     |
| Live Web Application | [Climate Stance Detection](https://rupanshi-dhanger-climate-stance-detection.hf.space)                        |

---

## Conclusion

Climate Stance Detection for Indic Languages demonstrates the application of multilingual transformers and parameter-efficient large language model fine-tuning to regional-language climate discourse.

The final Gemma 3 12B QLoRA model achieves 83.3% accuracy and 83.4% Macro F1 on a human-labelled test dataset, while Qwen3-8B achieves comparable performance.

By combining multilingual dataset preparation, transformer-based modelling, efficient fine-tuning, systematic evaluation and web-based deployment, the project contributes towards accessible NLP solutions for Indian languages.

---

**Developed by Team Code Minions**

**Natural Language Processing — Academic Project**
