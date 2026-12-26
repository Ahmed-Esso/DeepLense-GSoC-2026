# DeepLense GSoC 2026: Gravitational Lensing Classification & Lens Finding

PyTorch deep learning pipelines, trained ResNet-18 checkpoints, and evaluation artifacts for the **ML4Sci DeepLense (GSoC 2026)** benchmark suite, covering **Common Test I** (3-class dark-matter substructure classification) and **Specific Test V** (imbalanced binary strong gravitational lens finding).

## Benchmark Summary

| Metric / Specification | Common Test 1: Substructure Classification | Specific Test 5: Binary Lens Finding |
| :--- | :--- | :--- |
| Pipeline Directory | [`Common_Test_1/`](Common_Test_1/) | [`Specific_Test_5/`](Specific_Test_5/) |
| Task | 3-class classification (`no`, `sphere`, `vort`) | Binary detection (`Non-Lens` vs. `Lens`) |
| Raw Dataset | `37,500` `.npy` arrays (`12,500` per class), `(1, 150, 150)` | `50,055` `.npy` arrays (`48,130` Non-Lens, `1,925` Lens; `25:1` ratio), `(3, 64, 64)` |
| Data Split (`SEED = 42`) | `90 / 10` (`33,750` train / `3,750` test) | Minority oversampling to `96,260`, then `70 / 15 / 15` (`67,382` / `14,439` / `14,439`) |
| Model Backbone | Pretrained ResNet-18 (`7x7` stride-2 stem + MaxPool, `224x224` input) | Modified ResNet-18 (`3x3` stride-1 stem, `maxpool = Identity`, native `64x64` input) |
| Classification Head | `Dropout(0.3) -> Linear(512, 3)` | `Dropout(0.4) -> Linear(512, 2)` |
| Trainable Parameters | `11,178,051` (+ `9,620` BN buffers) | `11,169,858` (+ `9,620` BN buffers) |
| Training Schedule | `25` epochs, Adam (`lr = 1e-3`, `wd = 1e-4`), `ReduceLROnPlateau(factor = 0.1, patience = 5)` | Early stop at epoch `19` (best epoch `14`), weighted CE `[0.5200, 13.0013]`, `ReduceLROnPlateau(factor = 0.5, patience = 3)` |
| Best Validation Checkpoint | Epoch `25`: `val_loss = 0.1180`, `val_acc = 95.81%` | Epoch `14`: `val_loss = 0.0281`, `val_acc = 93.31%` |
| **Test Accuracy** | **`95.81%`** (`3,593 / 3,750`) | **`96.11%`** (`13,877 / 14,439` at `t = 0.9538`) |
| **ROC-AUC** | **`0.9951`** (Macro One-vs-Rest) | **`0.9921`** (Binary ROC-AUC) |
| Saved Checkpoint | [`model_weights_test_1.pth`](Common_Test_1/model_weights_test_1.pth) | [`model_weights_test_5.pth`](Specific_Test_5/model_weights_test_5.pth) |

## Evaluation Results & Diagnostic Figures

### 1. ROC Curves (Discrimination Performance)

<table>
  <tr>
    <th width="50%">Common Test 1: Multi-Class OvR ROC (Macro AUC = 0.9951)</th>
    <th width="50%">Specific Test 5: Binary Lens ROC (AUC = 0.9921)</th>
  </tr>
  <tr>
    <td><img src="Common_Test_1/roc_curves.png" alt="Common Test 1 One-vs-Rest ROC Curves" width="100%"></td>
    <td><img src="Specific_Test_5/roc_curve.png" alt="Specific Test 5 Binary ROC Curve" width="100%"></td>
  </tr>
  <tr>
    <td>Per-class AUC: <code>No Substructure = 0.9960</code>, <code>Subhalo (Sphere) = 0.9918</code>, <code>Vortex = 0.9975</code> across <code>3,750</code> test images.</td>
    <td>Youden's J optimal operating point at threshold <code>0.9538</code> achieves <code>TPR = 0.9652</code> and <code>FPR = 0.0431</code> across <code>14,439</code> test images.</td>
  </tr>
</table>

### 2. Confusion Matrices (Error Analysis)

<table>
  <tr>
    <th width="50%">Common Test 1: 3-Class Confusion Matrix (N = 3,750)</th>
    <th width="50%">Specific Test 5: Binary Confusion Matrix (N = 14,439)</th>
  </tr>
  <tr>
    <td><img src="Common_Test_1/confusion_matrix.png" alt="Common Test 1 Confusion Matrix" width="100%"></td>
    <td><img src="Specific_Test_5/confusion_matrix.png" alt="Specific Test 5 Confusion Matrix" width="100%"></td>
  </tr>
  <tr>
    <td><code>No Substructure</code> reaches <code>99.50%</code> recall (<code>1,201/1,207</code>). Primary error mode is <code>Subhalo (Sphere)</code> predicted as <code>No Substructure</code> (<code>74</code> cases), reflecting faint subhalo perturbations.</td>
    <td>Balanced operating trade-off at <code>t = 0.9538</code>: <code>TN = 6,909</code>, <code>FP = 311</code>, <code>FN = 251</code>, <code>TP = 6,968</code> (<code>96.52%</code> lens recall at <code>4.31%</code> false-positive rate).</td>
  </tr>
</table>

### 3. Training & Validation Dynamics

<table>
  <tr>
    <th width="50%">Common Test 1: 25-Epoch Training History</th>
    <th width="50%">Specific Test 5: Early-Stopped Training History</th>
  </tr>
  <tr>
    <td><img src="Common_Test_1/training_curves.png" alt="Common Test 1 Training Curves" width="100%"></td>
    <td><img src="Specific_Test_5/training_curves.png" alt="Specific Test 5 Training Curves" width="100%"></td>
  </tr>
  <tr>
    <td>Learning-rate decay from <code>1e-3</code> to <code>1e-4</code> after epoch 11 triggers a sharp drop in validation loss (<code>0.2945 -> 0.1523</code> at epoch 12), reaching <code>0.1180</code> at epoch 25.</td>
    <td>Early stopping (<code>patience = 5</code>) halts training at epoch 19 and restores epoch 14 weights (<code>val_loss = 0.0281</code>), avoiding overfitting after the transient epoch 12 validation spike.</td>
  </tr>
</table>

## Per-Class Evaluation Breakdown

### Common Test 1 (`N = 3,750`)

| Class | Precision | Recall | F1-Score | OvR ROC-AUC | Support | Correct |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `No Substructure` (`no`) | `0.93` (`0.9281`) | `1.00` (`0.9950`) | `0.96` (`0.9604`) | `0.9960` | 1,207 | 1,201 |
| `Subhalo (Sphere)` (`sphere`) | `0.97` (`0.9727`) | `0.92` (`0.9165`) | `0.94` (`0.9438`) | `0.9918` | 1,245 | 1,141 |
| `Vortex` (`vort`) | `0.98` (`0.9751`) | `0.96` (`0.9638`) | `0.97` (`0.9694`) | `0.9975` | 1,298 | 1,251 |
| **Overall / Macro Avg** | **`0.96`** | **`0.96`** | **`0.96`** | **`0.9951`** | **3,750** | **3,593 (`95.81%`)** |

### Specific Test 5 (`N = 14,439`, Threshold `t = 0.9538`)

| Class | Precision | Recall | F1-Score | Binary ROC-AUC | Support | Correct |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `Non-Lens` (`0`) | `0.96` (`0.9649`) | `0.96` (`0.9569`) | `0.96` (`0.9609`) | `0.9921` | 7,220 | 6,909 |
| `Lens` (`1`) | `0.96` (`0.9573`) | `0.97` (`0.9652`) | `0.96` (`0.9612`) | `0.9921` | 7,219 | 6,968 |
| **Overall / Macro Avg** | **`0.96`** | **`0.96`** | **`0.96`** | **`0.9921`** | **14,439** | **13,877 (`96.11%`)** |

## Architecture & Engineering Design

### Resolution-Matched ResNet-18 Variants

Both tasks build on ImageNet-pretrained `torchvision.models.resnet18`, adapted specifically to each dataset's spatial resolution and channel layout:

- **Common Test 1 (`11,178,051` trainable parameters)**: Single-channel `(1, 150, 150)` lensing maps are channel-replicated to 3 channels and resized to `224x224` so the pretrained `7x7` stride-2 stem and `MaxPool` operate at their native receptive field. Training applies rotational/flip invariance (`RandomRotation(30)`, horizontal/vertical flips, `RandomResizedCrop(scale=(0.8, 1.0))`) and `Dropout(0.3)` before the 3-class linear head.
- **Specific Test 5 (`11,169,858` trainable parameters)**: Multi-band `(3, 64, 64)` stamps lose fine Einstein-ring arcs under ImageNet's aggressive `4x` early downsampling. Replacing `conv1` with `Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)` and setting `maxpool = nn.Identity()` preserves full `64x64` feature maps into residual stage 1 while retaining pretrained deeper residual blocks. Training uses `RandomRotation(45)`, horizontal/vertical flips, reflected `RandomCrop(64, padding=4)`, and `Dropout(0.4)`.

### Throughput, Imbalance Handling & Methodological Notes

- **In-Memory Preloading**: Both notebooks preload all `.npy` arrays into contiguous `float32` RAM tensors (`3.38 GB` for Common Test 1; `2.46 GB` for Specific Test 5) on an NVIDIA Tesla T4 (`15.6 GB`), removing per-file disk I/O bottlenecks across `batch_size = 128`.
- **Imbalance Calibration (Specific Test 5)**: Combines inverse-frequency class weights (`[0.5200, 13.0013]`, derived from the raw `48,130 : 1,925` ratio), minority oversampling, and post-hoc threshold calibration via Youden's J (`argmax(TPR - FPR) -> t = 0.9538`) to offset the upward shift in lens probabilities induced by the `25x` class weight.
- **Data-Split Transparency**: In [`Common_Test_1/DeepLense_Classification.ipynb`](Common_Test_1/DeepLense_Classification.ipynb), the held-out 10% split is monitored during training for `ReduceLROnPlateau` and best-epoch checkpointing. In [`Specific_Test_5/lens_finding_pipeline.ipynb`](Specific_Test_5/lens_finding_pipeline.ipynb), minority oversampling is performed before the stratified 70/15/15 split; for strictly leak-free survey deployment, oversampling should be restricted solely to the training partition after splitting.

## Repository Structure

```text
DeepLense-GSoC-2026/
├── README.md                                  # Root benchmark paper & evaluation summary
├── .gitignore                                 # Excludes caches while tracking .pth checkpoints
├── Common_Test_1/
│   ├── README.md                              # Common Test 1 technical card & weight-loading guide
│   ├── DeepLense_Classification.ipynb         # End-to-end training & evaluation notebook
│   ├── model_weights_test_1.pth               # Saved ResNet-18 state_dict (11,178,051 params)
│   ├── roc_curves.png                         # One-vs-Rest multi-class ROC curves
│   ├── confusion_matrix.png                   # 3x3 test confusion matrix
│   └── training_curves.png                    # 25-epoch train/val loss & accuracy curves
└── Specific_Test_5/
    ├── README.md                              # Specific Test 5 technical card & weight-loading guide
    ├── lens_finding_pipeline.ipynb            # End-to-end training & evaluation notebook
    ├── model_weights_test_5.pth               # Saved Modified ResNet-18 state_dict (11,169,858 params)
    ├── roc_curve.png                          # Binary ROC curve with Youden's J point
    ├── confusion_matrix.png                   # 2x2 test confusion matrix at t = 0.9538
    └── training_curves.png                    # Early-stopped train/val loss & accuracy curves
```

## Reproduction & Inference

### Environment Setup

```bash
git clone https://github.com/Ahmed-Esso/DeepLense-GSoC-2026.git
cd DeepLense-GSoC-2026
pip install torch torchvision numpy matplotlib seaborn scikit-learn tqdm gdown jupyter
```

### Running the Notebooks

Both notebooks automatically download and extract their respective `.npy` datasets from Google Drive via `gdown` when run in Google Colab (T4 GPU recommended) or locally:

- **Common Test 1**: Open [`Common_Test_1/DeepLense_Classification.ipynb`](Common_Test_1/DeepLense_Classification.ipynb) (Google Drive dataset ID: `1ZEyNMEO43u3qhJAwJeBZxFBEYc_pVYZQ`, `1.13 GB` archive).
- **Specific Test 5**: Open [`Specific_Test_5/lens_finding_pipeline.ipynb`](Specific_Test_5/lens_finding_pipeline.ipynb) (Google Drive dataset ID: `1doUhVoq1-c9pamZVLpvjW1YRDMkKO1Q5`, `2.11 GB` archive).

### Loading Trained Weights Directly

```python
import torch
import torch.nn as nn
from torchvision.models import resnet18

# Common Test 1: 3-class substructure classifier (224x224, 3-channel repeated grayscale)
model_ct1 = resnet18(weights=None)
model_ct1.fc = nn.Sequential(nn.Dropout(p=0.3), nn.Linear(model_ct1.fc.in_features, 3))
model_ct1.load_state_dict(torch.load("Common_Test_1/model_weights_test_1.pth", map_location="cpu", weights_only=True))
model_ct1.eval()

# Specific Test 5: Binary lens finder (native 64x64, 3-band multi-filter input)
model_st5 = resnet18(weights=None)
model_st5.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
model_st5.maxpool = nn.Identity()
model_st5.fc = nn.Sequential(nn.Dropout(p=0.4), nn.Linear(model_st5.fc.in_features, 2))
model_st5.load_state_dict(torch.load("Specific_Test_5/model_weights_test_5.pth", map_location="cpu", weights_only=True))
model_st5.eval()
```

## Author

**Ahmed Essam**
- GitHub: [github.com/Ahmed-Esso](https://github.com/Ahmed-Esso)
- LinkedIn: [linkedin.com/in/-ahmed-essam-](https://www.linkedin.com/in/-ahmed-essam-/)
