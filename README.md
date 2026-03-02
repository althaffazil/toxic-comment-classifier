# Toxic Comment Classification & Detection System

Production-ready multi-label toxic comment classification and detection system built with Transformer-based NLP models, Flask REST API, and Docker deployment.

## 🚀 Overview

This project implements an end-to-end toxic comment classification pipeline using the Jigsaw Toxic Comment dataset.

The system performs **multi-label classification** to detect different categories of toxic content.

The platform includes:

- Baseline TF-IDF + Logistic Regression model
- Transformer-based model (DistilBERT)
- Multi-label classification (6 toxicity categories)
- Evaluation with per-class and macro ROC-AUC
- Flask web interface
- REST API with latency measurement
- Health monitoring endpoint
- Dockerized production deployment

This repository demonstrates both **ML modeling expertise** and **production system design**.


## 🎯 Problem Statement

Online platforms require automated moderation systems to detect toxic content such as:

- Toxic
- Severe Toxic
- Obscene
- Threat
- Insult
- Identity Hate

This project builds a scalable multi-label classification system capable of serving real-time predictions in a production environment.






## 🧠 Model Architecture

### Baseline Model
- TF-IDF (150k features)
- Logistic Regression (One-vs-Rest)

### Transformer Model
- DistilBERT (pretrained)
- Fine-tuned for multi-label classification
- BCEWithLogitsLoss
- Mixed precision training
- Gradient accumulation


## 📊 Performance (Validation Results)

| Label          | ROC-AUC |
|---------------|---------|
| toxic         | 0.9864  |
| severe_toxic  | 0.9918  |
| obscene       | 0.9926  |
| threat        | 0.9955  |
| insult        | 0.9878  |
| identity_hate | 0.9877  |

**Macro ROC-AUC: 0.9903**

## 🏗️ Project Structure

```

app/                → Flask application (UI + API)
src/
├── data/         → Dataset handling
├── features/     → TF-IDF feature engineering
├── models/       → Model architectures
├── training/     → Training scripts
├── evaluation/   → Metrics (ROC-AUC)
├── inference/    → Inference pipeline
└── utils/        → Configuration & device handling
Dockerfile          → Production container setup
run.py              → Application entrypoint

```

## 📸 Application Preview

![App Screenshot](screenshots/demo.png)


## 🔌 REST API

### Health Check

```

GET /api/health

````

Response:
```json
{
  "status": "healthy",
  "model_loaded": true,
  "device": "cpu",
  "uptime_seconds": 52.31
}
````

---

### Prediction

```
POST /api/predict
```

Request:

```json
{
  "text": "I will kill you"
}
```

Response:

```json
{
  "predicted_labels": ["toxic", "threat"],
  "max_confidence": 0.9848,
  "inference_time_ms": 82.34
}
```


## ⚡ Production Features

* Device-aware inference (CPU/GPU support)
* Deterministic model loading
* Offline model artifacts
* Latency instrumentation
* Gunicorn WSGI server
* Docker containerization
* Modular architecture
* Separation of training & inference code
* POST-Redirect-GET pattern (UI)
* Dark mode UI toggle


## 🐳 Docker Deployment

### Option 1 — Pull Prebuilt Image (Recommended)

If you don’t want to build the image from scratch:

```bash
docker pull cybervamp/toxicity-detection-cpu
docker run -p 5000:5000 cybervamp/toxicity-detection-cpu
```

Access:

* UI → [http://localhost:5000](http://localhost:5000)
* Health → [http://localhost:5000/api/health](http://localhost:5000/api/health)


### Option 2 — Build From Source

```bash
docker build -t toxic-classifier .
docker run -p 5000:5000 toxic-classifier
```


## 🛠️ Tech Stack

* Python
* PyTorch
* HuggingFace Transformers
* Scikit-learn
* Flask
* Gunicorn
* Docker
* Bootstrap


## 🎯 Engineering Highlights

* Multi-label classification using BCEWithLogitsLoss
* Transformer fine-tuning with mixed precision
* Explicit dependency pinning for Docker stability
* Health endpoint for production readiness
* Latency tracking for inference performance
* Clean separation between model architecture and artifacts
