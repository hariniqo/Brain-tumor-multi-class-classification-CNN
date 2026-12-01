# 🧠 Brain Tumor Multi-Class Classification Using CNN

\<p align="center">   \<img src="[https://img.shields.io/badge/Python-3.10+-blue?logo=python](https://img.shields.io/badge/Python-3.10+-blue?logo=python)" />   \<img src="[https://img.shields.io/badge/TensorFlow-CNN-orange?logo=tensorflow](https://img.shields.io/badge/TensorFlow-CNN-orange?logo=tensorflow)" />   \<img src="[https://img.shields.io/badge/Deep_Learning-Image_Classification-purple](https://img.shields.io/badge/Deep_Learning-Image_Classification-purple)" />   \<img src="[https://img.shields.io/badge/License-MIT-green](https://img.shields.io/badge/License-MIT-green)" /> \</p>

## 📌 Overview

A deep learning project using **CNN (Convolutional Neural Network)** with TensorFlow and Keras to classify brain MRI images into four categories:

- 🧠 Glioma
- 🧠 Meningioma
- 🟢 No Tumor
- 🧠 Pituitary

## 🎯 Objectives

- Classify brain MRI images into four categories.
- Perform image preprocessing and normalization.
- Train a CNN model using labeled MRI data.
- Evaluate model performance.
- Predict tumor categories from MRI images.

## 🛠️ Tech Stack

| Technology         | Purpose              |
| ------------------ | -------------------- |
| Python             | Programming          |
| TensorFlow & Keras | Deep learning        |
| NumPy              | Numerical operations |
| Matplotlib         | Visualization        |
| Jupyter Notebook   | Development          |

## 🧠 CNN Architecture

```mermaid
flowchart TD
    A["MRI Image<br/>224 × 224 × 3"] --> B["Conv2D · 32"]
    B --> C["MaxPooling"]
    C --> D["Conv2D · 64"]
    D --> E["MaxPooling"]
    E --> F["Conv2D · 128"]
    F --> G["MaxPooling"]
    G --> H["Flatten"]
    H --> I["Dense · 128 · ReLU"]
    I --> J["Softmax · 4 Outputs"]
    J --> K["4-Class Prediction"]
```

| Layer   | Configuration       |
| ------- | ------------------- |
| Input   | 224 × 224 × 3       |
| Conv2D  | 32, 64, 128 filters |
| Kernel  | 3 × 3               |
| Pooling | 2 × 2               |
| Dense   | 128 neurons, ReLU   |
| Output  | 4 neurons, Softmax  |

## 📂 Dataset

| Dataset    |    Images | Percentage |
| ---------- | --------: | ---------: |
| Training   |     2,880 |        80% |
| Validation |       720 |        20% |
| **Total**  | **3,600** |   **100%** |

### Classes

| Class      | Label |
| ---------- | ----: |
| Glioma     |     0 |
| Meningioma |     1 |
| No Tumor   |     2 |
| Pituitary  |     3 |

## ⚙️ Training

| Parameter         | Value                    |
| ----------------- | ------------------------ |
| Image Size        | 224 × 224                |
| Batch Size        | 32                       |
| Epochs            | 5                        |
| Optimizer         | Adam                     |
| Loss              | Categorical Crossentropy |
| Metric            | Accuracy                 |
| Output Activation | Softmax                  |

## 📊 Results

| Metric                    | Result |
| ------------------------- | -----: |
| Training Accuracy         | 96.74% |
| Final Validation Accuracy | 92.22% |
| Best Validation Accuracy  | 93.47% |
| Epochs                    |      5 |

\*Results are based
