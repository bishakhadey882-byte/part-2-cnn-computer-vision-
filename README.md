
# Part 2: Computer Vision Problem Formulation and CNN Prototype

** Module 5 Assignment**

---

## Problem Statement
Build a CNN model to classify manufacturing product surface images into 4 defect categories: `normal`, `scratch`, `dent`, and `stain`.

## Dataset
- **Source:** Synthetic Manufacturing Defect Image Dataset ( https://drive.google.com/drive/folders/1akV6po4Nrgkc3yQrJkzA6cJIV-wBvUYs?usp=sharing )
- **Total Images:** 480 (120 per class — perfectly balanced)
- **Image Size:** 96×96 pixels (resized to 64×64 for training)
- **Classes:** normal | scratch | dent | stain

---

## Task 1 — Problem Identification: Image Classification
This is an **Image Classification** problem because each image is assigned one label from four possible categories. There are no bounding boxes (object detection) or pixel masks (segmentation). A CNN classifier is the ideal choice.

---

## Task 2 — Dataset Exploration
| Class | Images | Proportion |
|-------|--------|------------|
| normal | 120 | 25% |
| scratch | 120 | 25% |
| dent | 120 | 25% |
| stain | 120 | 25% |

**Key finding:** Dataset is perfectly balanced — no oversampling needed.

---

## Task 3 — Image Preprocessing
- Resized all images to **64×64** pixels
- Normalized pixel values from [0–255] to **[0.0–1.0]**
- Split data: **70% train / 15% validation / 15% test** (stratified)
- Augmentation configured: rotation ±15°, width/height shift 10%, horizontal flip

---

## Task 4 — CNN Model Architecture
```
Input (64×64×3)
    ↓ Conv2D(32, 3×3, ReLU)   → Detects edges and gradients
    ↓ MaxPooling2D(2×2)        → 64×64 → 32×32
    ↓ Conv2D(64, 3×3, ReLU)   → Detects textures
    ↓ MaxPooling2D(2×2)        → 32×32 → 16×16
    ↓ Conv2D(64, 3×3, ReLU)   → Detects defect shapes
    ↓ GlobalAveragePooling2D   → Converts to 1D vector
    ↓ Dense(128, ReLU)
    ↓ Dropout(0.4)             → Prevents overfitting
    ↓ Dense(4, Softmax)        → 4-class probability output
```
**Total Parameters:** 152,452  
**Optimizer:** Adam (lr=0.001) | **Loss:** Sparse Categorical Crossentropy

---

## Task 5 — Model Training and Evaluation

| Metric | Value |
|--------|-------|
| Test Accuracy | **93.06%** |
| Test Loss | 0.3541 |
| Epochs Run | 60 |
| Validation Accuracy | 93.06% |

### Per-Class Performance
| Class | Precision | Recall | F1-Score |
|-------|-----------|--------|----------|
| normal | 0.88 | 0.83 | 0.86 |
| scratch | 0.84 | 0.89 | 0.86 |
| dent | 1.00 | 1.00 | 1.00 |
| stain | 1.00 | 1.00 | 1.00 |
| **Overall** | **0.93** | **0.93** | **0.93** |

---

## Task 6 — CNN Concept Explanation

**What is Convolution?**  
A filter (small matrix) slides across the image detecting patterns like edges, textures, and shapes at each position.

**Why is Pooling used?**  
MaxPooling reduces the spatial size of feature maps — this reduces computation, prevents overfitting, and makes the model translation-invariant (detects patterns regardless of position).

**Why is ReLU used?**  
ReLU is fast, prevents the vanishing gradient problem, and works empirically better than sigmoid/tanh in deep networks. Formula: `f(x) = max(0, x)`

**Why CNNs over regular networks for images?**  
CNNs use shared weights (filters), which dramatically reduces parameters. A regular MLP would need millions of parameters for a 64×64 image. CNNs also preserve spatial relationships between pixels, which is critical for pattern recognition.

---

## Task 7 — Business Use Case: Manufacturing Quality Inspection

This CNN solution maps directly to **automated visual inspection** on manufacturing assembly lines:
- A camera captures product images in real-time
- The CNN classifies each image as normal or defective (with defect type)
- Defective products are auto-rejected before shipping
- **Result:** 10,000+ units/hour inspected vs 200/hour manually, at 93%+ accuracy, 24/7

Other applicable domains: healthcare (X-ray analysis), agriculture (crop disease), retail (product categorization), and infrastructure inspection.

---

## Repository Structure
```
part-2-cnn-computer-vision/
├── README.md
├── notebook.ipynb
├── requirements.txt
├── sample_predictions/
│   └── prediction_outputs.png
└── results/
    ├── accuracy_loss_curves.png
    ├── confusion_matrix.png
```

## Requirements
```
tensorflow>=2.21.0
numpy
pandas
matplotlib
seaborn
scikit-learn
Pillow
```

## How to Run
```bash
pip install -r requirements.txt
jupyter notebook notebook.ipynb
```
