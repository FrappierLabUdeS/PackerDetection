# Recursive Neural Network Packer Detection

A machine learning training and evaluation pipeline for detecting software packers using sequence-based classification (RNN/LSTM-style model over variable-length input sequences). The result of the code are reviewed and compared to binary tree classification in the article.

## Overview

The project consists of three main entry points:

- **Shuffling datasets** — shuffles the separation between the test set and the training/validating sets.
- **Training script** — parses configuration, builds train/validation splits, trains a model with early stopping and learning-rate scheduling, evaluates it, and optionally saves the trained model with its configuration for later use.
- **Evaluation script** — loads a previously saved model and reports test-set performance metrics.

## Features

- Configurable training via command-line arguments (`python train.py --help` for full list)
- Random train/validation split from a data pool, with a fixed, predefined test set
- Possibility to shuffle a new fixed test set from the whole dataset
- Class-weighted loss to handle class imbalance
- Learning rate scheduling based on validation performance
- Early stopping to prevent overfitting and save compute
- Per-epoch validation metrics: loss, accuracy, precision, recall, F1-score
- Model checkpointing (best validation performance is retained, not just the final epoch)
- Saved models include configuration parameters for easy reloading and testing
- Standalone evaluation script for testing saved models against the test set

## Requirements

```
colorama
numpy
scikit_learn
torch
```

> **Note:** The exact versions of software that were used for development are: python==3.10.14, colorama==0.4.6, numpy==1.24.2, scikit_learn==1.7.2, torch==2.9.1+cu128

Install dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Project Structure

```
.
├── dataset_artifacts_FUN/  # Dataset tokenizer and metadata for the FUN dataset
├── dataset_artifacts_INS/  # Dataset tokenizer and metadata for the INS dataset
├── traces_FUN/             # FUN dataset
├── traces_INS/             # INS dataset
├── collate.py              # Dataset padding function
├── make_test_set.py        # Reshuffles the test dataset (main)
├── model_handler.py        # Handles the model serialization
├── model.py                # Model architecture definition
├── packer_dataset.py       # Parses raw files and adapt them to python code
├── requirements.txt        # List of required python modules
├── sequence_dataset.py     # PyTorch dataset definition
├── test.py                 # Evaluation entry point (main)
├── train.py                # Training entry point (main)
└── README.md               # Trained model checkpoints (created via --name)
```

## Usage

### Reshuffling the test set (optional)
> **Note:** Please set the desired values for the variables `target_folder` and `frac` at the beginning of the file.
```bash
python make_test_set.py
```

### Training a model

```bash
python train.py [options]
```

Run with `--help` to see the full list of available options, including things like:

- Batch size
- Learning rate
- Number of epochs
- Early stopping patience
- Learning rate scheduler patience
- `--name` — if provided, saves the trained model (weights + configuration) to disk under this name for later evaluation

**Example:**
```bash
python train.py --cell-type LSTM --dataset-config FUN --name packer_lstm_FUN_v1 --max-seq-len 1000
python train.py --cell-type GRU --dataset-config INS --name packer_gru_INS_v1
```

> **Note:** The --dataset-config argument refers to the datasets used in the article. More configurations can be added in the `packer_dataset.py` file in the `DATASET_CONFIGURATIONS` dict.

During training, the script will:

1. Parse arguments and load the data pool
2. Randomly split the pool into training and validation sets (the test set is predefined and held out separately)
3. Compute class weights from the training data
4. Train the model with early stopping and LR scheduling, validating after every epoch
5. Report training time and final validation metrics (loss, accuracy, precision, recall, F1)
6. If `--name` is given, save the model and its configuration to disk

### Evaluating a saved model

```bash
python test.py <model_path>
```

Loads the saved model and configuration, runs inference on the test set, and prints:

- Test accuracy
- Weighted precision, recall, and F1-score
- Full per-class classification report

**Example:**

```bash
python evaluate.py saved_models/packer_lstm_FUN_v1.pth
```

## Metrics

Validation and test performance are reported using:

- **Accuracy**
- **Precision** (weighted average across classes)
- **Recall** (weighted average across classes)
- **F1-score** (weighted average across classes)
- **Per-class classification report** (evaluation script only)

Weighted averaging is used to account for class imbalance in the dataset.

## Model Checkpointing & Early Stopping

- The model with the **lowest validation loss** is retained, not necessarily the one from the final epoch.
- Training halts early if validation loss fails to improve for a configurable number of epochs (`patience`).
- A separate, smaller patience value (`lr_patience`) can be used to reduce the learning rate before early stopping kicks in.

## Notes

- The test set is fixed and never included in the random train/validation split, ensuring evaluation results are not biased by data leakage.
- Saved model files include configuration parameters so that a model can be reloaded and evaluated later without needing to know the exact training setup used to produce it.

## License
Copyright (c) 2026 Université de Sherbrooke. All rights reserved.