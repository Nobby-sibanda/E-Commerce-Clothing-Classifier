# E-Commerce Clothing Classifier

**Author:** Nobukhosi Sibanda  
**Degree:** MSc Data Science (May 2026) | BSc Finance | Quantitative Analyst Student

Classifies e-commerce fashion images into 10 clothing categories using Keras CNNs and Computer Vision. Demonstrates the full ML pipeline from EDA through production-ready model — plus a professional executive presentation.

---

## What This Project Does

1. **EDA** — Explores Fashion MNIST: class distribution, sample grids, mean images, pixel statistics, PCA, and t-SNE visualisation revealing natural category clusters
2. **Baseline ML** — Logistic Regression, Linear SVM, Random Forest, and KNN on PCA-reduced pixel features
3. **Simple CNN** — 2 conv blocks, MaxPooling, Dense head — fast and interpretable
4. **Advanced CNN** — 3 conv blocks + BatchNorm + GlobalAveragePooling + data augmentation — highest accuracy
5. **Analysis** — Confusion matrices, per-class accuracy, error analysis, architecture diagrams
6. **Executive Presentation** — 13-slide interactive slide deck for a business audience

---

## Results

| Model | Test Accuracy |
|-------|--------------|
| Logistic Regression (PCA) | ~84% |
| Linear SVM (PCA) | ~86% |
| Random Forest (PCA) | ~87% |
| K-Nearest Neighbours (PCA) | ~85% |
| **Simple CNN** | **~91%** |
| **Advanced CNN + Augmentation** | **~93%** |

---

## Project Structure

```
├── notebooks/
│   └── E_Commerce_Clothing_Classifier.ipynb   # Teaching notebook
├── report/
│   └── clothing_analysis.html                  # Technical ML report
├── presentation/
│   └── Executive_Presentation.html             # 13-slide executive deck
├── models/
│   └── advanced_cnn.keras                      # Saved best model
├── generate_report.py                          # Standalone pipeline script
├── build_notebook.py                           # Notebook builder
├── requirements.txt
└── README.md
```

---

## Quick Start

```bash
git clone https://github.com/Nobby-sibanda/E-Commerce-Clothing-Classifier.git
cd E-Commerce-Clothing-Classifier

pip install -r requirements.txt

# Generate full report + presentation (downloads Fashion MNIST first run ~30MB)
python3 generate_report.py

# Open technical report
xdg-open report/clothing_analysis.html

# Open executive presentation
xdg-open presentation/Executive_Presentation.html

# Or run the interactive notebook
jupyter notebook notebooks/E_Commerce_Clothing_Classifier.ipynb
```

---

## Key Libraries

| Library | Purpose |
|---------|---------|
| `keras` / `tensorflow` | CNN model building and training |
| `scikit-learn` | Baseline ML models, PCA, t-SNE |
| `matplotlib` / `seaborn` | Static visualisations |
| `numpy` / `pandas` | Numerical processing |

---

## Fashion MNIST Categories

| ID | Category | Typical Accuracy |
|----|----------|-----------------|
| 0 | T-shirt/Top | ~89% |
| 1 | Trouser | ~98% |
| 2 | Pullover | ~89% |
| 3 | Dress | ~93% |
| 4 | Coat | ~89% |
| 5 | Sandal | ~98% |
| 6 | Shirt | ~77% |
| 7 | Sneaker | ~97% |
| 8 | Bag | ~99% |
| 9 | Ankle Boot | ~97% |

Shirt is the hardest category — visually similar to T-shirt/Top and Coat.

---

## Model Architecture

**Advanced CNN (best model)**
```
Input (28×28×1)
→ Conv2D(32) → BN → ReLU → Conv2D(32) → BN → ReLU → MaxPool → Dropout(0.25)
→ Conv2D(64) → BN → ReLU → Conv2D(64) → BN → ReLU → MaxPool → Dropout(0.25)
→ Conv2D(128) → BN → ReLU → GlobalAveragePooling2D
→ Dense(256, ReLU) → Dropout(0.4) → Dense(10, Softmax)
```

Training: Adam optimiser, data augmentation (flip/zoom/translate), EarlyStopping, ReduceLROnPlateau.

---

> **Dataset:** Fashion MNIST — Zalando Research (MIT Licence). 70,000 greyscale 28×28 images.
