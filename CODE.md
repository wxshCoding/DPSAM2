# Detailed Project Code Guide

This document describes the core source files, classes, and functions in the **MMSAM2** project to help developers understand the model architecture, training workflow, and evaluation process.

---

## 1. Core Training and Model Files

### `train.py`
**Purpose**: Main training script that manages the experiment lifecycle.

**Key components**:
- **Argument parsing (`argparse`)**:
    - `--exp_name`: Experiment name used to determine log and model output paths (for example, `Polyp` or `Camouflaged`).
    - `--data_path`: Root directory of the dataset.
    - `--valid_list`: List of validation subsets (for example, `CVC-300` or `CAMO`) used for online validation during training.
    - `--hiera_path`: Path to the SAM2 pretrained weights (default: `sam2.pt`).
    - `--batch_size`, `--lr`, `--weight_decay`: Training hyperparameters.
- **Loss function (`structure_loss`)**:
    - Combines **weighted binary cross-entropy (Weighted BCE Loss)** and **weighted IoU loss (Weighted IoU Loss)**.
    - Preserves structural information, particularly for targets with blurry boundaries.
    - Weights local pixels to focus more on difficult samples.
- **Optimizer and scheduler**:
    - Uses the `AdamW` optimizer. Different parameter groups can use different settings, such as freezing the backbone, using a lower learning rate, or applying different weight decay to selected layers.
    - Uses `CosineAnnealingLR` for cosine learning-rate decay.
- **Training loop**:
    - Loads the `FullDataset_new` dataset.
    - Runs a forward pass each epoch (`pred0, pred1, pred2 = model(x, point)`) and computes the multi-level supervised loss (`loss = loss0 + loss1 + loss2`).
    - Evaluates model performance on the validation set at the configured `valid_interval` (mDice, mIoU).

### `mmsam2.py`
**Purpose**: Defines the MMSAM2 network architecture, a customized version of SAM2.

**Key classes**:
- **`DoubleConv`**:
    - A basic convolution block with two `Conv2d -> BatchNorm2d -> ReLU` operations, used for feature extraction and channel adjustment.
- **`Up`**:
    - An upsampling module. It upsamples with bilinear interpolation, concatenates skip-connection features, then fuses them with `DoubleConv`. Its structure is similar to a U-Net decoder.
- **`Adapter`**:
    - A lightweight adapter with two linear layers and GELU activations for feature-space transformation or fine-tuning.
- **`DynamicMemoryBank`**:
    - **Design**: A memory bank inspired by ideas from the Mamba architecture.
    - **`update` method**:
        - Computes cosine similarity between a new feature and the existing memories.
        - **Dynamic update strategy**: When a new feature is sufficiently similar to an existing memory, it updates that memory using a weighted moving average instead of simply appending it.
        - The fusion weight depends on the IoU score and memory usage frequency to maintain memory quality and diversity.
- **`MMSAM2`**:
    - Integrates the SAM2 Image Encoder, Prompt Encoder, and Mask Decoder.
    - Replaces the original FPN neck with the **MFB (Multi-Field Bottleneck Fusion)** module, defined in `sam2.modeling.backbones.MFB`.
    - Implements a dual-path decoder that fuses semantic priors with high-frequency structural information.

### `dataset.py`
**Purpose**: Loads and augments medical and camouflaged-object datasets.

**Key components**:
- **Augmentation classes**:
    - `Resize`: Resizes images and masks to a common size (for example, 352x352).
    - `RandomHorizontalFlip` / `RandomVerticalFlip`: Randomly flips images horizontally or vertically to increase data diversity.
    - `ToTensor`: Converts PIL images to PyTorch tensors.
    - `Normalize`: Normalizes data using the ImageNet mean and standard deviation.
- **`FullDataset_new`**:
    - Supports `mode='train'` and `mode='valid'`.
    - Expects the dataset to use the standard corresponding `images/` and `masks/` directory structure.
    - Applies the full augmentation pipeline in training mode.

### `_function.py`
**Purpose**: Utility library that wraps evaluation metrics and common helper functions.

**Key functions**:
- **`init_metrics`**:
    - Initializes metric handlers from `py_sod_metrics`, including F-measure (FM), Weighted F-measure (WFM), S-measure (SM), E-measure (EM), and MAE.
    - Configures separate evaluation modes for grayscale images (`sample_gray`) and binary images (`sample_bin`).
- **`evaluate`**:
    - Computes basic TP, FP, TN, and FN values.
    - Computes the Dice coefficient.
    - Provides a fast evaluation path for monitoring during training.

---

## 2. Scripts and Automation Tools (`sh/`)

### Training scripts (`sh/train/*.sh`)
These scripts provide shortcuts for launching `train.py` with hyperparameters tailored to different tasks:
- **`train_camouflaged.sh`**: Camouflaged-object detection (CAMO, COD10K, and others).
- **`train_marine.sh`**: Marine-object segmentation (RMAS, MAS3K).
- **`train_polyp.sh`**: Polyp segmentation with a combined validation list from multiple datasets.
- **`train_salient.sh`**: Salient-object detection.

### Evaluation and testing scripts (`sh/eval/`)
- **`test.py`**:
    - **Purpose**: Runs inference and generates predictions.
    - **Workflow**: Loads `.pth` weights, reads test images, runs model inference, and saves predicted mask images (`.png`) to the specified directory.
- **`eval.py`**:
    - **Purpose**: Computes metrics.
    - **Workflow**: Reads the prediction and ground-truth directories, computes SOD metrics with `py_sod_metrics`, and outputs a final report.
- **Automation scripts (`*_auto.sh`)**:
    - Run `test.py` and `eval.py` in sequence.
    - For example, `polyp_auto.sh` iterates over subsets such as CVC-300 and CVC-ClinicDB, runs prediction and evaluation for each, and simplifies batch testing.

---

## 3. SAM2 Integration

This project is built on Meta's **Segment Anything 2 (SAM2)**.
- **`sam2/build_sam.py`**: Loads model configuration from YAML files using `hydra` and `omegaconf`; this is the model initialization entry point.
- **`sam2/sam2_image_predictor.py`**: Wraps image-level inference, handles image-embedding caches, and supports interactive segmentation with point or box prompts.
- **`sam2/sam2_video_predictor.py`**: Although this project focuses mainly on single-frame image segmentation, this module retains support for temporal information and memory propagation between frames, providing a basis for future video-segmentation extensions.
- **`sam2/automatic_mask_generator.py`**: Provides automatic whole-image segmentation by generating candidate masks from grid prompts and filtering them in post-processing.
