# Plant Disease Detection System
# Model Performance Report

## 1. Project Overview

The Plant Disease Detection System is an AI-based computer vision application designed to classify plant leaf images into healthy or diseased categories.

A Convolutional Neural Network (CNN) was developed using TensorFlow/Keras for image classification.

---

## 2. Dataset

A small subset of the PlantVillage dataset was used for development and testing.

### Dataset Distribution

| Dataset | Number of Images |
|---|---:|
| Training | 84 |
| Validation | 18 |
| Testing | 18 |
| Total | 120 |

### Classes

The model classifies six categories:

1. Potato - Early Blight
2. Potato - Late Blight
3. Potato - Healthy
4. Tomato - Early Blight
5. Tomato - Late Blight
6. Tomato - Healthy

---

## 3. Model

The system uses a Convolutional Neural Network (CNN).

### Model Components

- Image Rescaling
- Convolutional Layer
- Max Pooling
- Convolutional Layer
- Max Pooling
- Convolutional Layer
- Max Pooling
- Flatten
- Dense Layer
- Dropout
- Output Layer

The trained model is stored as:

`model/plant_disease_model.keras`

---

## 4. Training Configuration

| Parameter | Value |
|---|---|
| Framework | TensorFlow / Keras |
| Model | CNN |
| Epochs | 15 |
| Training Images | 84 |
| Validation Images | 18 |
| Number of Classes | 6 |

---

## 5. Training Performance

| Metric | Result |
|---|---:|
| Training Accuracy | 55.95% |
| Validation Accuracy | 50.00% |

The model successfully learned patterns from the training images, although the small dataset limits the overall performance.

---

## 6. Test Performance

The trained model was evaluated using 18 previously unseen test images.

| Metric | Result |
|---|---:|
| Test Accuracy | **55.56%** |
| Test Loss | **1.1371** |

---

## 7. Classification Report

| Class | Precision | Recall | F1-Score |
|---|---:|---:|---:|
| Potato - Early Blight | 1.00 | 1.00 | 1.00 |
| Potato - Late Blight | 0.00 | 0.00 | 0.00 |
| Potato - Healthy | 0.33 | 1.00 | 0.50 |
| Tomato - Early Blight | 0.50 | 0.33 | 0.40 |
| Tomato - Late Blight | 0.67 | 0.67 | 0.67 |
| Tomato - Healthy | 1.00 | 0.33 | 0.50 |

### Overall Performance

- Accuracy: **0.56**
- Macro Average Precision: **0.58**
- Macro Average Recall: **0.56**
- Macro Average F1-score: **0.51**
- Weighted Average F1-score: **0.51**

---

## 8. Confusion Matrix

The confusion matrix was generated using Scikit-learn.

![Confusion Matrix](confusion_matrix.png)

### Confusion Matrix Values

```text
[[3 0 0 0 0 0]
 [0 0 3 0 0 0]
 [0 0 3 0 0 0]
 [0 0 1 1 1 0]
 [0 0 0 1 2 0]
 [0 0 2 0 0 1]]