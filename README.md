# Retinal Vessel Segmentation

A Python project for retinal blood vessel segmentation using classical image processing techniques and fuzzy logic.

## Overview

Retinal vessel segmentation is an important task in medical image analysis, with applications in the study and diagnosis of various retinal diseases. Accurate extraction of vascular structures from fundus images can support the analysis of retinal morphology and vascular characteristics. This project explores and compares different approaches to retinal vessel segmentation using the **DRIVE (Digital Retinal Images for Vessel Extraction)** dataset.

## Dataset

This project uses the **[DRIVE dataset](https://drive.grand-challenge.org/)**, which contains 40 color fundus images divided into:

- **Training set:** 20 images with manual vessel annotations.
- **Test set:** 20 images reserved for benchmark evaluation.

For each image, field-of-view (FOV) masks and manually annotated vessel segmentations are provided:

<p align="left">   <img src="images/showsample.png" width="700"> </p>

### Implemented methods

**Frangi Filtering**

A multiscale vessel enhancement technique based on the eigenvalue analysis of the Hessian matrix. It enhances tubular structures and is commonly used for vessel detection.

**Gabor Filtering**

A filter-bank approach using multiple orientations and spatial frequencies to identify elongated structures with different orientations.

**Morphological Filtering**

A morphological approach based on black top-hat transformations to enhance dark structures against their surrounding background.

**Fuzzy Logic**

A Mamdani fuzzy inference system based on horizontal and vertical Sobel gradients. It uses fuzzy membership functions and inference rules to identify image edges.

## Installation

### Clone the repository

```bash
git clone https://github.com/ulisespradov/retinal_vessel_segmentation.git

cd retinal_vessel_segmentation
```

### Install the project

```bash
python -m pip install -e .
```

## Usage

### Dataset exploration

The first notebook introduces the DRIVE dataset and demonstrates the image loading, preprocessing, and visualization utilities.

```text
notebooks/01_dataset_exploration.ipynb
```

### Segmentation comparison

The second notebook demonstrates and compares the morphological and fuzzy segmentation approaches on a single retinal image.

```text
notebooks/02_segmentation.ipynb
```

### Classical segmentation methods

The three classical methods (Frangi, Gabor, and morphological filtering) can be explored using:

```text
experiments/classical_segmentation_example.py
```

This script demonstrates their application and comparison on a retinal image.

### Evaluation

Segmentation performance is evaluated against the manual vessel annotations provided by DRIVE.

The implemented evaluation metrics include:

| Metric | Description |
|---|---|
| Accuracy | Overall proportion of correctly classified pixels. |
| Sensitivity | Proportion of vessel pixels correctly detected. |
| Specificity | Proportion of background pixels correctly classified. |
| Precision | Proportion of predicted vessel pixels that are actual vessels. |
| Dice coefficient | Overlap between predicted and reference segmentations. |
| F1-score | Harmonic mean of precision and sensitivity. |
| Intersection over Union (IoU) | Intersection relative to the union of predicted and reference regions. |
| Balanced Accuracy | Average of sensitivity and specificity. |

