# Explainable AI-Based Bone Fracture Detection and Localization

## Project Overview

An Explainable Artificial Intelligence system designed to detect and localize bone fractures from X-ray images using deep learning and computer vision.

The system integrates EfficientNetB0 for fracture classification, YOLO11s for fracture localization, and Grad-CAM for visual explanations. An interactive Gradio web application allows users to upload X-ray images and view predictions, confidence scores, fracture bounding boxes, and heatmaps.

## Problem Statement

Identifying fractures from X-ray images can be challenging, especially when fractures are subtle or difficult to distinguish. Traditional deep learning models also provide limited insight into how their predictions are generated.

This project aims to improve the interpretability of automated fracture detection by combining image classification, object detection, and Explainable AI techniques.

## Key Features

- Automatic fracture classification
- Fractured and non-fractured image prediction
- Fracture localization using YOLO11s
- Explainable predictions using Grad-CAM
- Prediction confidence scores
- Adjustable classification and detection thresholds
- Comparison of classifier and object detector predictions
- Interactive web application
- Single-image and batch prediction support
- Visual model evaluation results

## System Architecture

```mermaid
flowchart TD
    A[X-ray Image] --> B[Image Preprocessing]
    B --> C[EfficientNetB0]
    A --> D[YOLO11s]
    C --> E[Fracture Classification]
    C --> F[Grad-CAM Heatmap]
    D --> G[Bounding Boxes]
    E --> H[Combined Results]
    F --> H
    G --> H
    H --> I[Gradio Web Application]
```

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| TensorFlow and Keras | Deep learning |
| EfficientNetB0 | Fracture classification |
| YOLO11s | Fracture localization |
| Grad-CAM | Explainable AI |
| OpenCV | Image processing |
| NumPy | Numerical operations |
| Scikit-learn | Model evaluation |
| Matplotlib and Seaborn | Data visualization |
| Gradio | Web application |
| Google Colab | Model training |

## Dataset

The project uses the FracAtlas dataset for bone fracture detection and evaluation. The dataset contains musculoskeletal X-ray images with fracture annotations.

## Model Evaluation

The following performance figures are reported in the application's evaluation summary.

| Evaluation Metric | Result |
|---|---:|
| Classification Accuracy | 86.6% |
| Fracture Recall at Threshold 0.5 | 63.9% |
| Fracture Recall at Threshold 0.2 | 78.7% |
| YOLO mAP@50 | 0.454 |

Lowering the classification threshold improves fracture recall while increasing the possibility of false-positive predictions.

## Sample Outputs

### Fracture Detection and Grad-CAM

![Fracture Detection](results/predictions/IMG0000025_full.jpg)

### Grad-CAM Visualization

![Grad-CAM](results/gradcam_sample.png)

### Confusion Matrix

![Confusion Matrix](results/confusion_matrix.png)

### Model Training History

![Training History](results/training_history.png)

## Project Structure

```text
AI-Based_Bone-Fracture-Detection/
├── src/
│   ├── preprocess.py
│   ├── model.py
│   ├── gradcam.py
│   ├── predict.py
│   └── predict_full.py
├── models/
├── demo_images/
├── notebook/
│   └── training.ipynb
├── results/
├── app.py
├── batch_gradcam_test.py
├── test_gradcam.py
├── test_preprocess.py
├── requirements.txt
└── README.md
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/harshavardhan8127-afk/AI-Based_Bone-Fracture-Detection.git
cd AI-Based_Bone-Fracture-Detection
```

### 2. Create a virtual environment

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Add trained model weights

Place the following model files inside the `models` directory.

- `bone_fracture_model.keras`
- `yolo_fracture_best.pt`

The classifier weights are required for inference. YOLO weights are optional. Without YOLO, the application supports classification and Grad-CAM visualization.

Model weights are distributed separately from the source code.

### 5. Launch the web application

```bash
python app.py
```

## Future Enhancements

- Improve fracture detection accuracy and recall
- Support multiple fracture types
- Expand training to diverse medical imaging datasets
- Add automated prediction reports
- Deploy the application on a cloud platform
- Conduct further clinical validation

## Disclaimer

This project is developed for academic, research and educational purposes. It is not a clinically validated diagnostic system or a replacement for professional medical advice.

## Author

**Santho Harsha Vardhan**

Final Year – Computer Science and Engineering

GitHub: https://github.com/harshavardhan8127-afk
