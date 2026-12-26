# Specific Test 5: Binary Strong Gravitational Lens Finding

Binary detector separating strong gravitational lenses (`Lens`, label `1`) from non-lensed galaxies (`Non-Lens`, label `0`) using 3-band `(3, 64, 64)` multi-filter observations under severe (`25:1`) raw class imbalance.

## Verified Results (`N = 14,439` Test Split)

| Metric | Value |
| :--- | :--- |
| Binary ROC-AUC | `0.9921` |
| Overall Test Accuracy (`t = 0.9538`) | `96.11%` (`13,877 / 14,439`) |
| Optimal Operating Point (Youden's J) | Threshold `0.9538` (`TPR = 0.9652`, `FPR = 0.0431`) |
| `Non-Lens` (support `7,220`) | Precision `0.96`, Recall `0.96` (`TN = 6,909`, `FP = 311`), F1 `0.96` |
| `Lens` (support `7,219`) | Precision `0.96`, Recall `0.97` (`TP = 6,968`, `FN = 251`), F1 `0.96` |

## Model & Training Configuration

- **Dataset**: `50,055` raw `.npy` arrays of shape `(3, 64, 64)` (`48,130` Non-Lens vs. `1,925` Lens), preloaded into RAM (`2.46 GB`). Minority oversampling balances the pool to `96,260` samples before a stratified `70 / 15 / 15` split (`67,382` train / `14,439` val / `14,439` test, `SEED = 42`).
- **Architecture**: Modified pretrained `ResNet-18` (`ResNet18_Weights.DEFAULT`) adapted for `64x64` inputs by replacing `conv1` with `Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)`, removing early pooling (`maxpool = nn.Identity()`), and attaching `Dropout(0.4) -> Linear(512, 2)` (`11,169,858` trainable parameters).
- **Training**: Max `25` epochs on NVIDIA Tesla T4 (`batch_size = 128`), inverse-frequency weighted `CrossEntropyLoss(weight=[0.5200, 13.0013])`, `Adam(lr = 1e-3, weight_decay = 1e-4)`, `ReduceLROnPlateau(factor = 0.5, patience = 3)`, and `EarlyStopping(patience = 5)`. Early stopping triggered at epoch `19`, restoring epoch `14` weights (`val_loss = 0.0281`, `val_acc = 0.9331`).

## Artifacts

<table>
  <tr>
    <th width="50%">Binary ROC Curve</th>
    <th width="50%">Confusion Matrix (t = 0.9538)</th>
  </tr>
  <tr>
    <td><img src="roc_curve.png" alt="Specific Test 5 ROC Curve" width="100%"></td>
    <td><img src="confusion_matrix.png" alt="Specific Test 5 Confusion Matrix" width="100%"></td>
  </tr>
</table>

![Specific Test 5 Training History](training_curves.png)

## Files

| File | Description |
| :--- | :--- |
| [`lens_finding_pipeline.ipynb`](lens_finding_pipeline.ipynb) | End-to-end download (`gdown` ID `1doUhVoq1-c9pamZVLpvjW1YRDMkKO1Q5`), training, and evaluation notebook |
| [`model_weights_test_5.pth`](model_weights_test_5.pth) | Trained Modified ResNet-18 `state_dict` (`11,169,858` parameters, epoch `14`) |
| [`roc_curve.png`](roc_curve.png) | Binary ROC curve (`AUC = 0.9921`) with Youden's J threshold marker |
| [`confusion_matrix.png`](confusion_matrix.png) | 2-class confusion matrix on `14,439` test samples at `t = 0.9538` |
| [`training_curves.png`](training_curves.png) | Training and validation loss/accuracy curves through early stopping (epoch `19`) |

## Loading Weights

```python
import torch
import torch.nn as nn
from torchvision.models import resnet18

model = resnet18(weights=None)
model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
model.maxpool = nn.Identity()
model.fc = nn.Sequential(nn.Dropout(p=0.4), nn.Linear(model.fc.in_features, 2))
model.load_state_dict(torch.load("model_weights_test_5.pth", map_location="cpu", weights_only=True))
model.eval()
```
