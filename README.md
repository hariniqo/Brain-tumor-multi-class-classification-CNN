# 🧠 Brain Tumor Multi-Class Classification Using CNN

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.x-blue?logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/TensorFlow-CNN-orange?logo=tensorflow&logoColor=white" />
  <img src="https://img.shields.io/badge/Keras-Deep_Learning-red?logo=keras&logoColor=white" />
  <img src="https://img.shields.io/badge/Multi--Class-Classification-purple" />
  <img src="https://img.shields.io/badge/License-MIT-green" />
</p>

## 📌 Overview

A deep learning project using a **Convolutional Neural Network (CNN)** with TensorFlow and Keras to classify brain MRI images into four categories:

- 🧠 Glioma
- 🧠 Meningioma
- 🟢 No Tumor
- 🧠 Pituitary

## 🎯 Objectives

- Classify brain MRI images into four categories.
- Perform image preprocessing and normalization.
- Build and train a CNN model.
- Evaluate model performance.
- Predict tumor categories from MRI images.

**Kaggle Dataset:** [Brain Tumor Multi-Class Classification CNN](https://www.kaggle.com/datasets/harini0712/brain-tumor-multi-class-classification-cnn)

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming |
| TensorFlow & Keras | Deep learning |
| NumPy | Numerical operations |
| Matplotlib | Visualization |
| Jupyter Notebook | Development |

## 🧠 CNN Architecture

```mermaid
flowchart TD
    A["MRI Image<br/>224 × 224 × 3"] --> B["Conv2D · 32 Filters"]
    B --> C["MaxPooling · 2 × 2"]
    C --> D["Conv2D · 64 Filters"]
    D --> E["MaxPooling · 2 × 2"]
    E --> F["Conv2D · 128 Filters"]
    F --> G["MaxPooling · 2 × 2"]
    G --> H["Flatten"]
    H --> I["Dense · 128 · ReLU"]
    I --> J["Softmax · 4 Outputs"]
    J --> K["Glioma / Meningioma"]
    J --> L["No Tumor / Pituitary"]
```

## 📂 Dataset

| Dataset | Images | Split |
|---|---:|---:|
| Training | 2,880 | 80% |
| Validation | 720 | 20% |
| **Total** | **3,600** | **100%** |

### Classification Categories

| Class | Label |
|---|---:|
| Glioma | 0 |
| Meningioma | 1 |
| No Tumor | 2 |
| Pituitary | 3 |

## ⚙️ Training Configuration

| Parameter | Value |
|---|---|
| Image Size | 224 × 224 |
| Batch Size | 32 |
| Epochs | 5 |
| Optimizer | Adam |
| Loss Function | Categorical Crossentropy |
| Metric | Accuracy |
| Output Activation | Softmax |
| Number of Classes | 4 |

## 📊 Model Performance

| Metric | Result |
|---|---:|
| Training Accuracy | 96.74% |
| Final Validation Accuracy | 92.22% |
| Best Validation Accuracy | 93.47% |
| Epochs | 5 |

*Results are reported by the notebook. Independent testing is required to assess generalization.*

## 🔍 Prediction

The model processes a new MRI image and predicts one of four categories:

- Glioma
- Meningioma
- No Tumor
- Pituitary

The Softmax output provides a probability distribution across the four classes.

## 💾 Saved Model

**Model filename:** `BrainTumor_Multi.h5`

The trained model can be loaded for future predictions without retraining.

## 📁 Repository Structure

```text
Brain-tumor-multi-class-classification-CNN/
│
├── Brain-tumor-multi-class-classification-CNN.ipynb
└── README.md
```

## 🚀 Installation & Usage

**1. Clone the repository**

```bash
git clone https://github.com/hariniqo/Brain-tumor-multi-class-classification-CNN.git
```

**2. Navigate to the project**

```bash
cd Brain-tumor-multi-class-classification-CNN
```

**3. Install dependencies**

```bash
pip install tensorflow numpy matplotlib jupyter
```

**4. Open the notebook**

```bash
jupyter notebook Brain-tumor-multi-class-classification-CNN.ipynb
```

Run the notebook cells sequentially. Configure the dataset and model paths according to your environment.

## 🔮 Future Improvements

- Add a confusion matrix and classification report.
- Evaluate precision, recall, F1-score and ROC-AUC.
- Test on independent MRI datasets.
- Implement data augmentation.
- Add Grad-CAM visualization.
- Develop a web-based prediction interface.
- Explore transfer learning.

## ⚠️ Disclaimer

This project is developed for educational and research purposes only. It is not a medical diagnostic system and cannot replace professional medical evaluation.

## 📜 License

Licensed under the **MIT License**.

## 👩‍💻 Author

**Harini R**

⭐ If you find this project useful, consider giving it a star!
