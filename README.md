# Image Classification with Fashion-MNIST  
**Classic Machine Learning, CNN, and PCA-Based Feature Analysis**

This project implements and compares multiple image classification approaches on the **Fashion-MNIST** dataset, including classic machine learning models, convolutional neural networks (CNNs), and dimensionality reduction using PCA. The goal is to evaluate performance, computational trade-offs, and robustness when working with image-based data.

---

## Project Motivation
Image classification is a foundational task in computer vision and automated inspection systems. This project focuses on:
- Building end-to-end image preprocessing and modeling pipelines
- Comparing traditional ML methods with deep learning
- Understanding the impact of feature dimensionality reduction on performance
- Evaluating models using accuracy, F1-score, and confusion matrices

The workflow mirrors real-world vision system development: **data preparation → model training → evaluation → iteration**.

---

## Dataset
**Fashion-MNIST** consists of 70,000 grayscale images (28×28 pixels) across 10 clothing categories.

- Training set: 60,000 images  
- Test set: 10,000 images  

Classes include T-shirt/top, Trouser, Pullover, Dress, Coat, Sandal, Shirt, Sneaker, Bag, and Ankle boot.

Dataset source: `keras.datasets.fashion_mnist`

---

## Methodology

### 1. Data Preprocessing
- Normalized pixel values to the range [0, 1]
- Flattened images (784 features) for classic ML models
- Reshaped images to 4D tensors (28×28×1) for CNNs

### 2. Classic Machine Learning Models (Raw Pixels)
The following models were trained and evaluated using raw pixel features:
- Support Vector Machine (linear kernel)
- K-Nearest Neighbors
- Random Forest
- Decision Tree

Evaluation metrics:
- Accuracy
- Weighted F1-score
- Confusion matrix
- Classification report

### 3. Convolutional Neural Network (CNN)
A deep CNN was implemented using Keras with:
- Multiple convolutional blocks
- Batch normalization
- Max pooling and dropout for regularization
- Early stopping and model checkpointing

The CNN learns spatial features directly from image data and serves as the deep learning benchmark.

### 4. Feature Extraction with PCA
- Principal Component Analysis (PCA) was applied to reduce dimensionality
- 340 principal components retained ~96% of the variance
- Classic ML models were re-trained on PCA-compressed features
- A CNN-style model was also tested on PCA-transformed inputs (experimental)

---

## Results Summary
- CNN achieved the strongest overall performance due to automatic feature learning
- PCA significantly reduced feature dimensionality and training time
- Classic ML models benefited from PCA in some cases, but deep learning remained superior
- Confusion matrices revealed common misclassifications between visually similar classes

---

## Key Takeaways
- Deep learning models outperform traditional ML for image-based tasks
- Feature dimensionality reduction can improve efficiency but may impact accuracy
- Model evaluation using confusion matrices is critical for understanding failure cases
- The pipeline structure reflects real-world image-processing and inspection systems

---

## Technologies Used
- Python
- NumPy, Pandas
- scikit-learn
- TensorFlow / Keras
- Matplotlib

---

## How to Run

1. Clone the repository:
   ```bash
   git clone <your-repo-url>
   cd <repo-folder>
   ```

2. (Optional) Create a virtual environment:
   ```bash
   python -m venv .venv
   source .venv/bin/activate   # macOS/Linux
   .venv\Scripts\activate      # Windows
   ```

3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

4. Run the notebook or script:
   ```bash
   jupyter notebook
   ```
   or
   ```bash
   python main.py
   ```

---

## Future Improvements
- Add data augmentation to simulate lighting and noise variation
- Test robustness under brightness and contrast changes
- Compare additional architectures (e.g., ResNet, MobileNet)
- Build a lightweight inference pipeline for deployment testing

---

## Author
**Avas Bajracharya**  
MS Computer Science (AI & ML)  
East Tennessee State University  
GitHub: https://github.com/Avas77
