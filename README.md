# ML Decoder v5

A PyTorch-based deep learning pipeline for decoding and classifying biosignal data (EEG/physiological waveforms) from multi-file HDF5 datasets.

---

## Overview

ML Decoder v5 implements an end-to-end pipeline that handles data loading, preprocessing, model training, and inference on windowed biosignal recordings. It uses a 1D convolutional U-Net style architecture with a custom Dice + Centre-of-Mass loss function, and is designed to scale from quick local tests up to full dataset training runs on GPU.

---

## Features

- **Flexible data loading** — supports both lazy-loading and fully pre-loaded datasets from HDF5 files
- **Configurable dataset sizes** — run on 10%, 50%, or 100% of available files via built-in presets
- **Custom loss function** — `CombinedDiceCenterOfMassLoss` combining Dice loss with a centre-of-mass distance penalty
- **GPU-ready** — automatically detects and uses CUDA; includes GPU memory and utilisation monitoring
- **Early stopping** — configurable patience to prevent overfitting
- **L1/L2 regularisation** — selectable via config
- **Windowed inference** — runs predictions over a full HDF5 test file in sliding windows and exports results
- **Reproducible** — fixed seeds for NumPy, PyTorch, and file selection

---

## Model Architecture

The decoder is built from `conbr_block` units, each consisting of:

- `Conv1d` with configurable kernel size, stride, and dilation
- `BatchNorm1d`
- `ReLU` activation
- `Dropout1d`

These blocks are composed into a U-Net style encoder-decoder with skip connections for 1D sequence segmentation.

---

## Requirements

```
torch
numpy
scipy
scikit-learn
h5py
matplotlib
tqdm
psutil
gputil
```

Install dependencies:

```bash
uv pip install torch numpy scipy scikit-learn h5py matplotlib tqdm psutil gputil
```

---

## Configuration

Several predefined configs are available:

| Config | File % | Use Case |
|---|---|---|
| `quick_test` | 10% | Rapid iteration and debugging |
| `medium_test` | 50% | Mid-scale validation |
| *(default)* | 100% | Full training run |

**Default hyperparameters:**

| Parameter | Value |
|---|---|
| Epochs | 150 |
| Learning rate | 0.001 |
| Batch size | 32 |
| Window size | 512 |
| Sampling frequency | 400 Hz |
| Train / Val / Test split | 70 / 15 / 15 % |
| Regularisation | L2 (λ = 0.01) |
| Early stopping patience | 35 epochs |

---

## Usage

### 1. Set your data directory

In the notebook, update the data path:

```python
data_directory = '/path/to/your/hdf5/files/'
```

### 2. Select a configuration

```python
# Options: "quick_test", "medium_test", or use DEFAULT_CONFIG for full run
config = CONFIGS["quick_test"]
```

### 3. Run the notebook cells in order

- **Cells 0–1**: Imports, seeds, device setup
- **Cells 2–5**: Data loader and dataset class definitions
- **Cells 6–7**: Configuration and loader creation
- **Cells 8–9**: Model and loss function definitions
- **Cells 10–12**: Training loop
- **Cells 14–15**: Inference and export

---

## Inference & Export

After training, the notebook runs windowed inference on a single HDF5 test file and exports:

- Predicted probability waveform
- Binary prediction mask
- Filtered input waveform
- Results saved to `inference_exports/`

Checkpoints are saved as `.pt` files (e.g. `quarterDataRun00.pt`) and automatically loaded if present.

---

## File Structure

```
mldecoderv5.ipynb       # Main notebook
quarterDataRun00.pt     # Saved model checkpoint (generated after training)
inference_exports/      # Inference output files (generated after inference)
```

---

## Notes

- Ensure HDF5 files are stored in a flat directory structure under `data_directory`
- GPU training is strongly recommended for the full dataset configuration
- The pipeline monitors GPU memory and utilisation throughout training via `get_gpu_metrics()`
