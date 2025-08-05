## Sickle Cell Detection

Sickle cell disease is a genetic blood disorder characterized by abnormally shaped red blood cells, leading to impaired oxygen transport and various health complications. Early and accurate detection of sickle-shaped cells in blood samples is crucial for diagnosis and research.

### Project Overview

This project provides an automated pipeline for detecting and classifying red blood cells in microscopy images:

- **YOLOv11** is used to detect and segment individual red blood cells from images.
- **CNN** is used to classify the segmented cells into morphological categories (e.g., circular, elongated, sickle-shaped).

### File Summaries

- **models/cnn.ipynb**  
  Trains the CNN classifier on cropped cell images to distinguish between different cell shapes. Includes data loading, model architecture, training, and evaluation.

- **models/detection.ipynb**  
  Trains the YOLOv11 model on custom datasets to detect and segment red blood cells. Includes configuration for training parameters and validation.

- **models/infer.ipynb**  
  Runs inference using the trained YOLO model to detect and crop cells from test images. Then, uses a CNN to classify each segmented cell. Visualizes detection results, classification outcomes, and confusion matrix for performance evaluation.

- **models/stream.py**  
  Provides a Streamlit interface for interactive visualization and analysis of detection and classification results.

### Workflow

1. **Train YOLOv11** using `detection.ipynb` on labeled images.
2. **Run inference** with `infer.ipynb` to segment and classify cells in new images.
3. **Train CNN** using `cnn.ipynb` on segmented cell images.
4. **Visualize results** with `stream.py`.

This pipeline enables efficient, reproducible analysis of sickle cell morphology from microscopy images.

<img width="1409" height="640" alt="Capture d’écran 2025-06-22 à 16 48 27" src="https://github.com/user-attachments/assets/eec32eaf-9fc0-425b-8178-2b6d3bffd914" />

<img width="1409" height="668" alt="Capture d’écran 2025-06-22 à 16 48 53" src="https://github.com/user-attachments/assets/db264a1b-80e4-481d-96bf-2cb2ae633a6f" />

