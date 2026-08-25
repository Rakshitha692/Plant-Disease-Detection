# 🌿 Plant Disease Detection System

An AI-powered computer vision application that detects plant diseases from leaf images using a Convolutional Neural Network (CNN).

The system classifies leaf images into six categories covering Potato and Tomato plants.

---

## 📌 Project Overview

Plant diseases can significantly affect crop production. Early detection helps farmers take appropriate action and reduce crop losses.

This project uses deep learning and computer vision to automatically analyze a leaf image and predict whether the plant is healthy or affected by a specific disease.

The application provides a simple web-based dashboard where users can upload a leaf image and receive the predicted disease and confidence score.

---

## 🎯 Objectives

- Detect plant diseases from leaf images.
- Classify healthy and diseased leaves.
- Build and train a CNN deep learning model.
- Evaluate model performance using test data.
- Provide a web-based prediction interface.
- Display prediction confidence to the user.

---

## ✨ Key Features

- 🌱 Leaf image upload
- 🔍 Image preprocessing
- 🧠 CNN-based image classification
- 🤖 TensorFlow/Keras deep learning model
- 📊 Model performance evaluation
- 📈 Confusion matrix
- 🎯 Prediction confidence score
- 🌐 Flask web dashboard
- 💾 Trained `.keras` model
- 📁 Sample dataset included

---

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming language |
| TensorFlow | Deep learning framework |
| Keras | CNN model development |
| Flask | Web application |
| Pillow | Image processing |
| NumPy | Numerical operations |
| Scikit-learn | Model evaluation |
| Matplotlib | Performance visualization |
| HTML | Web interface |
| CSS | Web styling |
| Git & GitHub | Version control |

---

## 🧠 Machine Learning Model

The project uses a Convolutional Neural Network (CNN).

### CNN Architecture

```text
Input Image
     ↓
Image Rescaling
     ↓
Convolutional Layer
     ↓
Max Pooling
     ↓
Convolutional Layer
     ↓
Max Pooling
     ↓
Convolutional Layer
     ↓
Max Pooling
     ↓
Flatten
     ↓
Dense Layer
     ↓
Dropout
     ↓
Output Layer