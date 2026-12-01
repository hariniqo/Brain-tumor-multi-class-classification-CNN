# 🧠 Brain Tumor Multi-Class Classification Using CNN

<div align="center">

![Python](https://img.shields.io/badge/Python-3.x-blue?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Deep_Learning-orange?logo=tensorflow&logoColor=white)
![Keras](https://img.shields.io/badge/Keras-CNN-red?logo=keras&logoColor=white)
![Classification](https://img.shields.io/badge/Task-Multi--Class-purple)
![License](https://img.shields.io/badge/License-MIT-green)

### 🔬 Deep Learning-Based Brain MRI Image Classification

**A CNN-based deep learning project that classifies brain MRI images into four categories: Glioma, Meningioma, No Tumor, and Pituitary.**

</div>

---

## 📌 Project Overview

This project implements a **Multi-Class Brain Tumor Classification System** using a Convolutional Neural Network (CNN) developed with TensorFlow and Keras.

The model processes brain MRI images, performs image preprocessing, extracts visual features through convolutional layers, and predicts one of four categories.

The project demonstrates a complete deep learning workflow, including dataset loading, preprocessing, training, validation, model saving, model loading, and prediction on a new MRI image.

---

## 🎯 Objective

The main objective is to develop a CNN-based image classification model that identifies four brain MRI image categories:

| Class | Description |
|---|---|
| 🧠 **Glioma** | MRI image belonging to the glioma class |
| 🧠 **Meningioma** | MRI image belonging to the meningioma class |
| 🟢 **No Tumor** | MRI image belonging to the non-tumor class |
| 🧠 **Pituitary** | MRI image belonging to the pituitary class |

---

## ✨ Features

- 🧠 Four-class brain MRI classification
- 🔬 CNN-based image feature extraction
- 🖼️ Image resizing to 224 × 224 pixels
- 📉 Image normalization
- 📂 Dataset loading from directory structure
- 🔀 Training and validation dataset splitting
- ⚙️ TensorFlow/Keras model development
- 📈 Model training for 5 epochs
- 💾 Trained model saving in HDF5 format
- 🔄 Model loading for inference
- 🔍 Prediction on new MRI images
- 📊 Training and validation accuracy monitoring

---

## 🧰 Tech Stack

| Technology | Purpose |
|---|---|
| 🐍 Python | Programming language |
| 🧠 TensorFlow | Deep learning framework |
| 🔧 Keras | CNN model development |
| 🔢 NumPy | Numerical computations |
| 📊 Matplotlib | Image visualization |
| 📓 Jupyter Notebook | Development environment |
| ☁️ Google Colab | Model training environment |
| 💾 Google Drive | Dataset and model storage |

---

## 🗂️ Project Structure

```text
Brain-tumor-multi-class-classification-CNN/
│
├── 📓 Day2.ipynb
│   └── Complete model implementation
│
├── 📄 README.md
│   └── Project documentation
│
├── 📄 requirements.txt
│   └── Python dependencies
│
├── 📄 LICENSE
│
├── 📁 dataset/
│   ├── glioma/
│   ├── meningioma/
│   ├── notumor/
│   └── pituitary/
│
├── 📁 models/
│   └── BrainTumor_Multi.h5
│
└── 📁 results/
    └── Training results and prediction examples
```

> The dataset and trained model may be stored separately and are not necessarily included in this GitHub repository.

---

## 📂 Dataset

The model uses a directory-based image dataset named `Multi`.

### Dataset Configuration

| Parameter | Value |
|---|---|
| Dataset directory | `Multi` |
| Total images | 3,600 |
| Training images | 2,880 |
| Validation images | 720 |
| Training split | 80% |
| Validation split | 20% |
| Number of classes | 4 |
| Classification type | Multi-Class |

### Dataset Distribution

<div align="center">

| 🟦 Training Dataset | 🟨 Validation Dataset |
|:---:|:---:|
| **2,880 Images** | **720 Images** |
| **80%** | **20%** |

</div>

The dataset is divided using the `validation_split=0.2` parameter in `ImageDataGenerator`.

### Dataset Directory Format

```text
Multi/
│
├── glioma/
│   ├── image_001.jpg
│   └── ...
│
├── meningioma/
│   ├── image_001.jpg
│   └── ...
│
├── notumor/
│   ├── image_001.jpg
│   └── ...
│
└── pituitary/
    ├── image_001.jpg
    └── ...
```

### Class Labels

| Class | Label |
|---|---:|
| Glioma | 0 |
| Meningioma | 1 |
| No Tumor | 2 |
| Pituitary | 3 |

---

## 🖼️ Image Preprocessing

Images are preprocessed before being passed into the CNN model.

### Preprocessing Steps

1. 📥 Load MRI images from the dataset directory.
2. 📏 Resize images to `224 × 224` pixels.
3. 🔢 Convert images into numerical arrays.
4. 📉 Normalize pixel values from `0–255` to `0–1`.
5. 🧠 Feed preprocessed images into the CNN model.

### Preprocessing Configuration

```python
IMG_SIZE = 224
BATCH_SIZE = 32
```

Normalization:

```python
rescale = 1./255
```

---

## 🧠 CNN Model Architecture

The project uses a Sequential Convolutional Neural Network architecture.

### Architecture Flow

```mermaid
flowchart TD
    A["🖼️ Input MRI Image<br/>224 × 224 × 3"] --> B["Conv2D<br/>32 Filters · ReLU"]
    B --> C["MaxPooling2D<br/>2 × 2"]
    C --> D["Conv2D<br/>64 Filters · ReLU"]
    D --> E["MaxPooling2D<br/>2 × 2"]
    E --> F["Conv2D<br/>128 Filters · ReLU"]
    F --> G["MaxPooling2D<br/>2 × 2"]
    G --> H["Flatten"]
    H --> I["Dense Layer<br/>128 Neurons · ReLU"]
    I --> J["Output Layer<br/>4 Neurons · Softmax"]
    J --> K{"Prediction"}
    K --> L["Glioma"]
    K --> M["Meningioma"]
    K --> N["No Tumor"]
    K --> O["Pituitary"]
```

### Layer Details

| Layer | Configuration | Function |
|---|---|---|
| Input | `224 × 224 × 3` | Receives MRI image |
| Conv2D | 32 filters, 3 × 3 | Initial feature extraction |
| MaxPooling2D | 2 × 2 | Reduces spatial dimensions |
| Conv2D | 64 filters, 3 × 3 | Deeper feature extraction |
| MaxPooling2D | 2 × 2 | Downsampling |
| Conv2D | 128 filters, 3 × 3 | Advanced feature extraction |
| MaxPooling2D | 2 × 2 | Downsampling |
| Flatten | — | Converts feature maps into a vector |
| Dense | 128 neurons, ReLU | Feature learning |
| Output | 4 neurons, Softmax | Multi-class prediction |

---

## ⚙️ Model Training Configuration

| Parameter | Value |
|---|---|
| Image Size | 224 × 224 |
| Batch Size | 32 |
| Epochs | 5 |
| Optimizer | Adam |
| Loss Function | Categorical Crossentropy |
| Evaluation Metric | Accuracy |
| Hidden Activation | ReLU |
| Output Activation | Softmax |
| Number of Classes | 4 |

### Model Compilation

```python
model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)
```

### Model Training

```python
model.fit(
    train_generator,
    epochs=5,
    validation_data=val_generator,
    batch_size=32
)
```

---

## 📊 Training Results

The following results are taken from the actual training logs in the notebook.

### Accuracy Progress

| Epoch | Training Accuracy | Validation Accuracy |
|:---:|---:|---:|
| 1 | 75.00% | 83.33% |
| 2 | 86.42% | 89.44% |
| 3 | 90.45% | 93.47% |
| 4 | 93.85% | 91.81% |
| 5 | 96.74% | 92.22% |

### Final Training Performance

<div align="center">

| 🟢 Training Accuracy | 🔵 Validation Accuracy |
|:---:|:---:|
| **96.74%** | **92.22%** |

</div>

**Best validation accuracy:** 93.47% (Epoch 3).

> ⚠️ These are notebook validation results. They do not establish clinical accuracy or performance on independent external datasets.

### Loss Results

| Epoch | Training Loss | Validation Loss |
|:---:|---:|---:|
| 1 | 0.7587 | 0.4600 |
| 2 | 0.3827 | 0.2989 |
| 3 | 0.2627 | 0.2218 |
| 4 | 0.1696 | 0.2186 |
| 5 | 0.0953 | 0.2756 |

---

## 💾 Model Saving

The trained model is saved using the HDF5 format.

```python
model.save(
    '/content/drive/MyDrive/BrainTumor_Multi.h5'
)
```

### Saved Model

```text
BrainTumor_Multi.h5
```

The saved model contains the learned CNN weights and architecture and can be loaded for prediction.

---

## 🔄 Loading the Trained Model

```python
from tensorflow.keras.models import load_model

model = load_model(
    '/content/drive/MyDrive/BrainTumor_Multi.h5'
)

print("Model Loaded")
```

---

## 🔍 Image Prediction

A new MRI image is loaded, resized, normalized, and passed to the trained model.

### Prediction Workflow

1. Load the MRI image.
2. Resize it to `224 × 224`.
3. Convert it into a numerical array.
4. Normalize pixel values.
5. Generate model predictions.
6. Select the class with the highest probability.

### Prediction Code

```python
from tensorflow.keras.preprocessing import image
import numpy as np

img = image.load_img(
    test_image_path,
    target_size=(224, 224)
)

img_array = image.img_to_array(img)
img_array = np.expand_dims(img_array, axis=0)
img_array /= 255.

prediction = model.predict(img_array)

ind = np.argmax(prediction[0])
print(class_names[ind])
```

### Sample Prediction

The notebook's sample MRI image prediction returned:

```text
pituitary
```

---

## 🚀 Installation & Usage

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR-USERNAME/Brain-tumor-multi-class-classification-CNN.git
```

### 2. Navigate to the Project

```bash
cd Brain-tumor-multi-class-classification-CNN
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Notebook

```bash
jupyter notebook Day2.ipynb
```

Run the notebook cells sequentially to train, evaluate, save, and test the model.

---

## 📦 Requirements

```text
tensorflow
numpy
matplotlib
jupyter
```

---

## 🔮 Future Improvements

- 📊 Add a confusion matrix.
- 📈 Evaluate precision, recall, F1-score, and ROC-AUC.
- 🧪 Test on independent MRI datasets.
- 🖼️ Implement data augmentation.
- 🔍 Add Grad-CAM visualization for model explainability.
- 🌐 Develop a web interface for MRI image prediction.
- ⚡ Improve model generalization.
- 🧠 Explore transfer learning using pretrained models.

---

## ⚠️ Disclaimer

This project is developed for **educational and research purposes only**.

It is not a medical diagnostic system and must not be used as a substitute for professional medical evaluation, radiological interpretation, or clinical diagnosis.

---

## 📜 License

This project is licensed under the **MIT License**.

You are free to use, modify, distribute, and contribute to this project in accordance with the MIT License.

---

## 👩‍💻 Author

**Harini R**

---

⭐ If you find this project useful, consider giving the repository a star!
