# PENGWIN 2026 Task 2 — Interactive Peripelvic Fracture Segmentation

![Python](https://img.shields.io/badge/Python-3.10-blue)

![PyTorch](https://img.shields.io/badge/PyTorch-2.x-red)

![MONAI](https://img.shields.io/badge/MONAI-Latest-green)

![Platform](https://img.shields.io/badge/Platform-Apple%20Silicon-lightgrey)

![License](https://img.shields.io/badge/License-MIT-yellow)

<p align="center">
  <img src="docs/architecture.png" width="850">
</p>

## Overview

This repository contains an implementation of an **interactive deep learning framework** for **Task 2 of the PENGWIN 2026 Challenge** (MICCAI 2026 Satellite Event).

Unlike fully automatic segmentation, Task 2 introduces **interactive user guidance** in the form of manually placed click annotations. These clicks provide approximate fragment locations, enabling the network to resolve fracture ambiguities that are difficult to distinguish using CT appearance alone.

The framework extends a **3D Attention Boundary-Based Binary Classification (ABBC) UNet** by incorporating **click-conditioned Gaussian heatmaps** as additional input channels.

---

## Challenge Task

### Input

- 3D Pelvic CT Scan (`.mha`)
- Click Annotation JSON
  - One click per fracture fragment
  - Coordinates provided in voxel space

### Output

Voxel-wise segmentation mask (`.mha`)

| Label Range | Anatomy |
|-------------|---------|
| 0 | Background |
| 1 – 50 | Sacrum Fragments |
| 51 – 100 | Left Hip Fragments |
| 101 – 150 | Right Hip Fragments |
| 151 – 200 | Femur Fragments |

---

# Pipeline

```
                    CT Volume
                         │
                         ▼
                 Preprocessing
                         │
                         ▼
               Click JSON Parser
                         │
                         ▼
          Coordinate Transformation
                         │
                         ▼
      3D Gaussian Heatmap Generation
                         │
                         ▼
      CT + Heatmap Channel Concatenation
                         │
                         ▼
          Click-Conditioned ABBC UNet
                         │
                         ▼
              Voxel-wise Prediction
                         │
                         ▼
        Post-processing & Evaluation
```

---

# Repository Structure

```
pengwin2026/

├── configs/
├── data/
│   ├── raw/
│   ├── processed/
│   ├── patches/
│   └── clicks/
│
├── datasets/
├── preprocessing/
├── models/
├── training/
├── inference/
├── evaluation/
├── losses/
├── postprocessing/
├── utils/
├── tests/
│
├── outputs/
│   ├── checkpoints/
│   └── predictions/
│
├── demo.py
├── README.md
└── requirements.txt
```

---

# Project Features

- 3D Medical Image Segmentation
- Interactive Click Guidance
- Gaussian Heatmap Encoding
- Click-aware Patch Sampling
- 25-channel Input UNet
- Training & Validation Pipeline
- MPS (Apple Silicon) Support
- Prediction Export (`.mha`)
- Visualization Utilities
- Modular Project Structure

---

# Model Architecture

## Base Network

- MONAI 3D UNet
- Residual Blocks
- Encoder-Decoder Architecture
- Skip Connections

## Input

```
1 CT Channel
+
24 Click Heatmap Channels
-------------------------
25 Total Input Channels
```

## Output

Four-class ABBC segmentation

- Background
- Bone Core
- Boundary
- Border

---

# Click Conditioning

Each click annotation is converted into a volumetric Gaussian heatmap.

```
Click
      ↓
3D Gaussian
      ↓
Heatmap Channel
      ↓
Stacked Heatmaps
      ↓
Network Input
```

Advantages

- Explicit spatial guidance
- Reduced fragment ambiguity
- Improved interactive segmentation
- Minimal computational overhead

---

# Training Strategy

## Patch Size

```
96 × 96 × 96
```

## Patch Sampling

- 60% Click-centered
- 20% Foreground
- 20% Random

## Optimizer

AdamW

Learning Rate

```
1e-4
```

Loss

- Dice Cross Entropy Loss (MONAI)

Validation

- Automatic validation every epoch
- Best model checkpoint
- Latest checkpoint

---

# Hardware

Developed and tested on

**Apple MacBook Air M5**

- Apple Silicon GPU
- PyTorch MPS Backend
- 16 GB Unified Memory

No CUDA required.

---

# Installation

Clone the repository

```bash
git clone https://github.com/<username>/pengwin2026-task2.git

cd pengwin2026-task2
```

Create environment

```bash
python -m venv .venv
```

Activate

macOS

```bash
source .venv/bin/activate
```

Install dependencies

```bash
pip install -r requirements.txt
```

---

# Training

```bash
python -m training.trainer
```

Outputs

```
outputs/checkpoints/

best_model.pth

latest_model.pth
```

---

# Inference

```bash
python -m inference.run_inference
```

Outputs

```
outputs/predictions/

prediction.mha

prediction.png
```

---

# Demo

Run the complete inference pipeline

```bash
python demo.py
```

The demo performs

- CT Loading
- Click Parsing
- Heatmap Generation
- Interactive Segmentation
- Prediction Visualization
- Metric Computation
- Prediction Export

---

# Evaluation

Current metrics include

- Dice Score
- IoU
- Pixel Accuracy

Future versions will include

- IoU-F
- ASSD
- Hausdorff Distance
- Interactive Click Evaluation

---

# Future Work

- Click Consistency Loss
- Transformer-based Click Encoding
- Curriculum Learning
- Docker Submission Pipeline
- Grand Challenge Integration
- Mixed Precision Training
- Multi-click Interaction

---

# Technologies

- Python
- PyTorch
- MONAI
- NumPy
- SimpleITK
- Matplotlib
- tqdm

---

# Acknowledgements

Developed for

**PENGWIN 2026 Challenge**

MICCAI 2026 Satellite Event

using the publicly released training dataset and challenge specifications.

---

# License

This project is released under the MIT License.

---

# Author

**Sagnik Sinha**

Department of Computer Science & Engineering (Artificial Intelligence)

Interactive Medical Image Analysis

2026