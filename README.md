# 🌿 Plant Disease Detection System

An AI-powered computer vision application that detects plant diseases from leaf images using a **Convolutional Neural Network (CNN)** built with **TensorFlow/Keras**.

The application allows users to upload a plant leaf image and receive the predicted plant condition along with the model's confidence score.

## 🌐 Live Demo

**Try the deployed application:**

https://plant-disease-detection-bonp.onrender.com

> The application is deployed using Render and can be accessed through a web browser.

---

## 📌 Project Overview

Plant diseases can significantly affect crop production and agricultural productivity. Early identification of diseases can help farmers take appropriate action and reduce crop losses.

This project uses deep learning and computer vision to classify plant leaf images into healthy or diseased categories.

The current model supports six classes covering **Potato** and **Tomato** plants.

### Supported Classes

1. Potato - Early Blight
2. Potato - Late Blight
3. Potato - Healthy
4. Tomato - Early Blight
5. Tomato - Late Blight
6. Tomato - Healthy

---

## 🎯 Objectives

* Detect plant diseases from leaf images.
* Classify healthy and diseased plant leaves.
* Develop a CNN-based image classification model.
* Preprocess leaf images for prediction.
* Evaluate the trained model using unseen test images.
* Provide a simple web-based prediction interface.
* Display the predicted disease and confidence score.
* Deploy the application online.

---

## ✨ Key Features

* 🌱 Plant leaf image upload
* 🖼️ Image preprocessing
* 🔍 Image classification
* 🧠 CNN deep learning model
* 🤖 TensorFlow/Keras
* 📊 Model performance evaluation
* 📈 Confusion matrix
* 🎯 Prediction confidence score
* 🌐 Flask web application
* ☁️ Render deployment
* 💾 Trained `.keras` model

---

## 🛠️ Technologies Used

| Technology   | Purpose                   |
| ------------ | ------------------------- |
| Python       | Programming language      |
| TensorFlow   | Deep learning framework   |
| Keras        | CNN model development     |
| Flask        | Web application           |
| Pillow       | Image processing          |
| NumPy        | Numerical operations      |
| Scikit-learn | Model evaluation          |
| Matplotlib   | Performance visualization |
| HTML         | Web interface             |
| CSS          | Web styling               |
| Git          | Version control           |
| GitHub       | Source code hosting       |
| Render       | Application deployment    |

---

## 🧠 Machine Learning Model

The project uses a **Convolutional Neural Network (CNN)** for image classification.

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
```

The model accepts images resized to:

```text
128 × 128 pixels
```

The trained model is stored at:

```text
model/plant_disease_model.keras
```

---

## 📊 Dataset

A small subset of the **PlantVillage dataset** was used for development and testing.

### Dataset Distribution

| Dataset    | Number of Images |
| ---------- | ---------------: |
| Training   |               84 |
| Validation |               18 |
| Testing    |               18 |
| **Total**  |          **120** |

### Dataset Split

```text
Total Images: 120

Training   → 84 images
Validation → 18 images
Testing    → 18 images
```

> This project uses a small dataset subset for development and demonstration. The limited dataset size affects the model's generalization and overall accuracy.

---

## ⚙️ Training Configuration

| Parameter         | Value                        |
| ----------------- | ---------------------------- |
| Framework         | TensorFlow / Keras           |
| Model             | Convolutional Neural Network |
| Image Size        | 128 × 128                    |
| Epochs            | 15                           |
| Training Images   | 84                           |
| Validation Images | 18                           |
| Test Images       | 18                           |
| Number of Classes | 6                            |

---

## 📈 Model Performance

### Training Performance

| Metric              | Result |
| ------------------- | -----: |
| Training Accuracy   | 55.95% |
| Validation Accuracy | 50.00% |

### Test Performance

The trained model was evaluated using **18 previously unseen test images**.

| Metric        |     Result |
| ------------- | ---------: |
| Test Accuracy | **55.56%** |
| Test Loss     | **1.1371** |

### Classification Performance

| Class                 | Precision | Recall | F1-Score |
| --------------------- | --------: | -----: | -------: |
| Potato - Early Blight |      1.00 |   1.00 |     1.00 |
| Potato - Late Blight  |      0.00 |   0.00 |     0.00 |
| Potato - Healthy      |      0.33 |   1.00 |     0.50 |
| Tomato - Early Blight |      0.50 |   0.33 |     0.40 |
| Tomato - Late Blight  |      0.67 |   0.67 |     0.67 |
| Tomato - Healthy      |      1.00 |   0.33 |     0.50 |

### Overall Metrics

| Metric                    |   Result |
| ------------------------- | -------: |
| Accuracy                  | **0.56** |
| Macro Average Precision   | **0.58** |
| Macro Average Recall      | **0.56** |
| Macro Average F1-Score    | **0.51** |
| Weighted Average F1-Score | **0.51** |

---

## 📉 Confusion Matrix

The confusion matrix was generated using **Scikit-learn** to evaluate the classification performance across the six classes.

![Confusion Matrix](confusion_matrix.png)

---

## 📁 Project Structure

```text
Plant-Disease-Detection/
│
├── dataset/
│   ├── train/
│   ├── validation/
│   └── test/
│
├── model/
│   └── plant_disease_model.keras
│
├── static/
│   ├── style.css
│   └── uploads/
│
├── templates/
│   └── index.html
│
├── app.py
├── train_model.py
├── evaluate_model.py
├── predict.py
├── download_dataset.py
├── confusion_matrix.png
├── performance_report.md
├── requirements.txt
├── README.md
└── .gitignore
```

---

## 💻 Installation

### 1. Clone the repository

```bash
git clone https://github.com/Rakshitha692/Plant-Disease-Detection.git
```

### 2. Open the project directory

```bash
cd Plant-Disease-Detection
```

### 3. Create a virtual environment

```bash
python -m venv .venv
```

### 4. Activate the virtual environment

### Windows

```bash
.venv\Scripts\activate
```

### Linux / macOS

```bash
source .venv/bin/activate
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

---

## ▶️ Run the Application Locally

Start the Flask application:

```bash
python app.py
```

The application will run locally at:

```text
http://127.0.0.1:5000
```

Open the address in a web browser.

### Prediction Workflow

```text
Upload Leaf Image
       ↓
Image Preprocessing
       ↓
Resize to 128 × 128
       ↓
CNN Model
       ↓
Disease Classification
       ↓
Prediction + Confidence Score
```

---

## 🌐 Deployment

The application is deployed using **Render**.

### Live Application

https://plant-disease-detection-bonp.onrender.com

The deployed application provides an online interface where users can upload a leaf image and receive a prediction.

---

## 🔬 Prediction Process

The application follows these steps:

1. User selects a leaf image.
2. Flask receives the uploaded image.
3. The image is converted to RGB format.
4. The image is resized to 128 × 128 pixels.
5. The image is converted into a NumPy array.
6. The CNN model processes the image.
7. The class with the highest prediction probability is selected.
8. The predicted disease and confidence score are displayed.

---

## ⚠️ Limitations

The current model has a test accuracy of **55.56%**.

The main limitation is the small dataset used for development:

* Only 120 images were used.
* Only six classes are supported.
* The test set contains only 18 images.
* The model may not generalize well to real-world images.
* Different lighting, backgrounds, camera quality, and leaf conditions may affect predictions.

Therefore, this system should be considered a **demonstration/prototype** rather than a production-level agricultural diagnostic system.

---

## 🚀 Future Improvements

The project can be improved by:

* Increasing the size of the training dataset.
* Using the complete PlantVillage dataset.
* Applying data augmentation.
* Using transfer learning models such as MobileNet, EfficientNet, or ResNet.
* Improving model accuracy and generalization.
* Supporting more crops and diseases.
* Adding disease treatment recommendations.
* Adding multilingual support.
* Improving the user interface.
* Adding prediction history.
* Deploying a more scalable production infrastructure.

---

## 👩‍💻 Author

**Rakshitha**

Information Science and Engineering

---

## 📜 License

This project is created for educational and internship purposes.
