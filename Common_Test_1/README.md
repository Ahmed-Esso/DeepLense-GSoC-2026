# Common Test 1: Multi-Class Substructure Classification

Three-class gravitational lensing dark-matter substructure classifier distinguishing `No Substructure` (`no`), `Subhalo (Sphere)` (`sphere`), and `Vortex` (`vort`) lensing maps.

## Verified Results (`N = 3,750` Test Split)

| Metric | Value |
| :--- | :--- |
| Overall Test Accuracy | `95.81%` (`3,593 / 3,750`) |
| Macro-Average ROC-AUC (OvR) | `0.9951` |
| `No Substructure` (support `1,207`) | Precision `0.93`, Recall `1.00` (`1,201/1,207`), F1 `0.96`, AUC `0.9960` |
| `Subhalo (Sphere)` (support `1,245`) | Precision `0.97`, Recall `0.92` (`1,141/1,245`), F1 `0.94`, AUC `0.9918` |
| `Vortex` (support `1,298`) | Precision `0.98`, Recall `0.96` (`1,251/1,298`), F1 `0.97`, AUC `0.9975` |

## Model & Training Configuration

- **Dataset**: `37,500` `.npy` arrays of shape `(1, 150, 150)` (`12,500` per class), preloaded into RAM (`3.38 GB`), split `90 / 10` (`33,750` train / `3,750` test, `SEED = 42`), repeated to 3 channels and resized to `224x224`.
- **Architecture**: ImageNet-pretrained `ResNet-18` (`ResNet18_Weights.IMAGENET1K_V1`) with `Dropout(0.3) -> Linear(512, 3)` (`11,178,051` trainable parameters).
- **Training**: `25` epochs on NVIDIA Tesla T4 (`batch_size = 128`), `CrossEntropyLoss`, `Adam(lr = 1e-3, weight_decay = 1e-4)`, `ReduceLROnPlateau(factor = 0.1, patience = 5)`. Best checkpoint saved at epoch `25` (`val_loss = 0.1180`, `val_acc = 0.9581`).

## Artifacts

<table>
  <tr>
    <th width="50%">One-vs-Rest ROC Curves</th>
    <th width="50%">Confusion Matrix</th>
  </tr>
  <tr>
    <td><img src="roc_curves.png" alt="Common Test 1 ROC Curves" width="100%"></td>
    <td><img src="confusion_matrix.png" alt="Common Test 1 Confusion Matrix" width="100%"></td>
  </tr>
</table>

![Common Test 1 Training History](training_curves.png)

## Files

| File | Description |
| :--- | :--- |
| [`DeepLense_Classification.ipynb`](DeepLense_Classification.ipynb) | End-to-end download (`gdown` ID `1ZEyNMEO43u3qhJAwJeBZxFBEYc_pVYZQ`), training, and evaluation notebook |
| [`model_weights_test_1.pth`](model_weights_test_1.pth) | Trained PyTorch `state_dict` (`11,178,051` parameters, epoch `25`) |
| [`roc_curves.png`](roc_curves.png) | Per-class One-vs-Rest ROC curves (`Macro AUC = 0.9951`) |
| [`confusion_matrix.png`](confusion_matrix.png) | 3-class confusion matrix on `3,750` test samples |
| [`training_curves.png`](training_curves.png) | 25-epoch training and validation loss/accuracy curves |

## Loading Weights

```python
import torch
import torch.nn as nn
from torchvision.models import resnet18

model = resnet18(weights=None)
model.fc = nn.Sequential(nn.Dropout(p=0.3), nn.Linear(model.fc.in_features, 3))
model.load_state_dict(torch.load("model_weights_test_1.pth", map_location="cpu", weights_only=True))
model.eval()
```
