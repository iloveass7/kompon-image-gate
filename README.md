# Kapuni Image Gate (Model 0)

This repository contains the training and inference code for the **Kapuni Image Gate (Model 0)**, a lightweight 3-class image classifier designed to filter user uploads before they are processed by heavier, downstream damage assessment models (Model A).

## Overview

The purpose of this gate is to decide whether an uploaded image is a **building/wall surface** (which should be accepted) or something else (which should be rejected with a helpful message). It acts as a fast, preliminary filter. 

It classifies images into 3 categories:
1. `building_surface`: Accepted and passed to Model A.
2. `road_or_pavement`: Rejected (prompts the user with a specific road damage message).
3. `other`: Rejected (prompts the user with a generic 'not a building' message).

In addition to classification, the inference script includes a fast, heuristic **quality pre-check** to reject blurry, overexposed, or excessively small images before running the neural network. 

## Features
- **Accept-on-Uncertainty:** To avoid filtering out valid damage photos, the model defaults to accepting an image if the prediction confidence is below a certain threshold (`TAU`).
- **Heuristic Quality Pre-check:** Checks image resolution, brightness (luma), and blur (variance of Laplacian) without requiring an ML model.
- **Lightweight Architecture:** Uses MobileNetV3-Small (pretrained on ImageNet), which is extremely fast and can run efficiently on CPUs or mobile devices.

## Repository Structure

```
├── src/
│   ├── build_gate_dataset.py  # Script to assemble the dataset from source folders
│   ├── train_gate.py          # Training script for the MobileNetV3 model
│   └── gate.py                # Inference script (quality check + model prediction)
├── docs/                      # Blueprints and planning documents
├── models/                    # (Not tracked by Git) Model weights and config
└── data/                      # (Not tracked by Git) Training datasets
```

## Getting Started

### 1. Requirements

Install the dependencies:
```bash
pip install torch torchvision pillow numpy scikit-learn
```

### 2. Inference (Using the Gate)

You can run the inference script directly on an image:
```bash
python src/gate.py --image path/to/your/photo.jpg
```

It will return a dictionary indicating whether to `ACCEPT` or `REJECT` the image, along with a reason and message.

> **Note:** You need to download the model weights (`gate_mobilenetv3.pth`) and configuration (`gate_config.json`) from Hugging Face and place them in the `models/` directory for inference to work.

### 3. Training the Model

If you wish to train the model from scratch, you'll need the datasets (HRCDS, RDD2022, and COCO val2017).

Assemble the dataset:
```bash
python src/build_gate_dataset.py \
    --building /path/to/building_images \
    --road /path/to/road_images \
    --other /path/to/other_images \
    --per-class 1800 --output data/gate_dataset
```

Run the training loop:
```bash
python src/train_gate.py --data data/gate_dataset
```
The script will output `gate_mobilenetv3.pth` and `gate_config.json` to the `models/` directory.

## License

This project relies on MobileNetV3 (torchvision), which uses a permissive BSD-style license.
Please respect the licenses of the underlying datasets (e.g., HRCDS, RDD2022, COCO) if you retrain the model.
