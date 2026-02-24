# DermScan: AI Skin Cancer Detection System

An end-to-end system for classifying dermoscopic skin lesion images into **Benign** or **Malignant** categories using a deep learning model (EfficientNetB0) trained on the ISIC dataset.

## Project Overview
This project provides a complete pipeline from data preprocessing and model training to a real-time prediction API and a modern web interface.

### Features
- **Deep Learning Model**: EfficientNetB0-based binary classifier.
- **REST API**: Flask-based backend for high-performance inference.
- **Modern UI**: Clean, responsive frontend built with Vanilla JS, HTML, and CSS.
- **Performance Metrics**: Automated evaluation script generating ROC curves and confusion matrices.

## Project Structure
```
project/
├── data/               # Dataset (train/test/validation)
├── models/             # Saved models and evaluation plots
├── src/                # ML Pipeline scripts
│   ├── data_loader.py  # Label mapping and data splitting
│   ├── preprocessing.py# Data augmentation and resizing
│   ├── model.py        # Model architecture
│   ├── train.py        # Training logic
│   ├── evaluate.py     # Evaluation metrics
│   └── predict.py      # Inference utility
├── backend/            # Flask API
└── frontend/           # Web UI
```

## Setup Instructions

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Prepare the Dataset
Place the ISIC images in `data/train` and `data/test` folders. The labels should be the sub-folder names (e.g., `melanoma`, `nevus`).

### 3. Train the Model
```bash
python src/train.py
```
This will save the best model to `models/skin_model.h5` and generate a training history plot.

### 4. Evaluate the Model
```bash
python src/evaluate.py
```
This will generate the classification report, confusion matrix, and ROC curve in the `models/` folder.

### 5. Run the Backend API
```bash
python backend/app.py
```
The server will start at `http://127.0.0.1:5001`.

### 6. Access the Frontend
Open `frontend/index.html` in your browser.

## API Documentation
- **POST /predict**: Accepts an image file (multi-part form data) and returns classification and confidence.
- **GET /metrics**: Returns the latest model performance statistics.

## Model Performance
The system uses **Transfer Learning** with EfficientNetB0.
- **Input Size**: 224x224x3
- **Optimizer**: Adam
- **Loss**: Binary Cross-Entropy

---

## Medical Disclaimer
**IMPORTANT**: This system is for **educational and research purposes only**. It is not a medical device and should not be used for self-diagnosis or as a replacement for professional medical consultation. Always consult a dermatologist for any suspicious skin lesions.
