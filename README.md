# Wafer Defect Inspection with Embeddings (WM-811K)

Classification, anomaly detection and similarity retrieval of semiconductor wafer maps, built step by step on the WM-811K dataset. The project compares a supervised CNN, several class-imbalance fixes, an autoencoder anomaly detector, and triplet-loss embeddings with FAISS retrieval.

**Status:** work in progress. All numbers below are on the **validation** set unless stated otherwise. The test set has been used only once so far (autoencoder AUROC) and is otherwise held back for the final chosen model. Ablations, a verification test and a demo are still to come (see the end).

## Problem

After manufacturing, every die on a silicon wafer is tested pass or fail. The pass/fail grid (the *wafer map*) shows spatial patterns (rings, scratches, clusters) that point to which process step went wrong. This project asks three questions:

1. Can a model classify the defect pattern of a wafer map?
2. Can an unsupervised model flag defective wafers after seeing only normal ones?
3. Can we embed wafer maps so that similar defects can be found by nearest-neighbor search?

## Data

- **WM-811K** (Kaggle: `qingyi/wm811k-wafer-map`, licence CC0-1.0): 811,457 wafer maps, of which **172,950 are labeled**.
- **9 classes:** Center, Donut, Edge-Loc, Edge-Ring, Loc, Near-full, Random, Scratch, and `none` (normal).
- **Heavy imbalance:** `none` is 147,431 wafers (85.2%); `Near-full` has only 149.
- Map values: 0 = outside the wafer, 1 = working die, 2 = failed die. The maps come in **346 different grid sizes**, so all were resized to **64x64 with nearest-neighbor interpolation**, which keeps the values exactly 0, 1 and 2.
- **Splits:** stratified 70/15/15 (seed 42): train 121,065, validation 25,942, test 25,943. The dataset's own train/test column is ignored.

| Class | Train wafers |
|---|---|
| none | 103,202 |
| Edge-Ring | 6,776 |
| Edge-Loc | 3,632 |
| Center | 3,006 |
| Loc | 2,515 |
| Scratch | 835 |
| Random | 606 |
| Donut | 389 |
| Near-full | 104 |

## 1. Supervised CNN baseline and imbalance methods

**Model:** a small CNN (three 3x3 conv layers with 16, 32 and 64 channels, each followed by ReLU and max-pooling, then a 128-unit layer; 548,873 parameters). Adam, learning rate 1e-3, batch 128, 10 epochs. The best epoch is chosen by validation macro-F1.

Accuracy is misleading here (a model that always predicts `none` scores about 85%), so everything is reported as per-class precision, recall, F1, macro-F1 and PR-AUC.

| Method | Macro-F1 | Macro PR-AUC | Accuracy |
|---|---|---|---|
| **Baseline (cross-entropy)** | **0.819** | **0.873** | 0.968 |
| Weighted loss, full inverse frequency | 0.750 | 0.825 | 0.922 |
| Weighted loss, square-root weights | 0.814 | 0.872 | 0.965 |
| Undersampling (cap 5,000 per class) | 0.769 | 0.833 | 0.938 |
| Focal loss (gamma = 2) | 0.814 | 0.870 | 0.963 |

Baseline per class:

| Class | F1 | Recall | PR-AUC |
|---|---|---|---|
| Center | 0.911 | 0.871 | 0.971 |
| Donut | 0.851 | 0.759 | 0.926 |
| Edge-Loc | 0.781 | 0.825 | 0.874 |
| Edge-Ring | 0.972 | 0.955 | 0.997 |
| Loc | 0.714 | 0.781 | 0.784 |
| Near-full | 0.884 | 0.826 | 0.975 |
| Random | 0.897 | 0.908 | 0.961 |
| Scratch | 0.375 | 0.251 | 0.367 |
| none | 0.987 | 0.988 | 0.999 |

**Findings**

- No rebalancing method clearly beat the plain baseline. With one run per method, differences below about 0.02 are within noise.
- Full inverse-frequency weights (a 1,000x spread between classes) made the model over-predict rare classes: recall rose but precision collapsed. Undersampling threw away most normal wafers and overfit the small remaining set. Square-root weights and focal loss roughly tied the baseline.
- `Scratch` is the weak class under every method. In the baseline confusion matrix, 51% of scratches are predicted as `none` and 21% as `Loc`. Other subtle local defects (`Loc`, `Edge-Loc`, `Center`) also leak 9 to 12% to `none`. The limit looks like the input and model, not the class counts.

## 2. Autoencoder anomaly detection

**Model:** a convolutional autoencoder with a 64-number bottleneck (574,977 parameters), trained with MSE on the 103,202 **normal** training wafers only. The anomaly score is the per-wafer reconstruction error. The training epoch was chosen by validation AUROC.

**Result: test AUROC 0.794** (normal vs any defect; validation was 0.7915).

| Defect class vs normal | Test AUROC |
|---|---|
| Near-full | 1.000 |
| Random | 0.999 |
| Donut | 0.950 |
| Center | 0.876 |
| Edge-Ring | 0.843 |
| Edge-Loc | 0.739 |
| Loc | 0.654 |
| Scratch | 0.508 |

**Findings**

- The more dies a defect affects, the better it is detected. Thin scratches are at chance.
- Lower training error did not improve detection: the best validation AUROC was at epoch 1. The model reconstructs a generic healthy wafer, so the score is mostly a count of failed dies.
- Some normal wafers with unusual die layouts get high error and become false alarms.

## 3. Triplet-loss embeddings

**Model:** ResNet18 trained from scratch, adapted for one input channel (3x3 stride-1 first convolution, max-pool kept), with a 128-number L2-normalized output (11,233,344 parameters). Each batch holds 9 classes x 12 wafers, with batch-hard mining of the hardest positive and hardest negative per anchor.

**A failure worth recording:** with a fixed margin of 0.2, training collapsed. The loss stuck near 0.18, and the average distance between classes was only 0.08, smaller than the margin itself. Switching to a soft-margin loss (`softplus` of the positive-minus-negative distance) and lowering the learning rate to 1e-4 fixed it: the average between-class distance rose to 0.70 against 0.023 within a class (15 epochs of 200 steps).

**t-SNE of validation embeddings:** Edge-Ring, Random, Near-full and Donut form clear clusters, and Center is mostly separate. Loc, Edge-Loc, Scratch and none overlap in one large group.

## 4. Retrieval with FAISS

Gallery = training wafers, queries = validation wafers. Recall@K counts a query as a hit if any of its top-K neighbors has the same class. Macro = mean over the 9 classes.

| Embedding | Macro R@1 | Macro R@5 | Macro R@10 |
|---|---|---|---|
| Triplet-trained ResNet18 (128-d) | 0.544 | 0.636 | 0.675 |
| Raw ImageNet ResNet18 (512-d) | 0.540 | 0.668 | 0.717 |

Triplet-trained, per class, Recall@1 / Recall@10:

| Class | R@1 | R@10 |
|---|---|---|
| Edge-Ring | 0.933 | 0.974 |
| Random | 0.762 | 0.869 |
| Near-full | 0.696 | 0.870 |
| Center | 0.570 | 0.707 |
| Donut | 0.542 | 0.711 |
| Edge-Loc | 0.162 | 0.391 |
| Loc | 0.165 | 0.334 |
| Scratch | 0.101 | 0.218 |
| none | 0.962 | 1.000 |

Overall Recall@1 is 0.902 but it is dominated by `none` (85% of queries), so macro and per-class numbers are the ones to read.

**Findings**

- The triplet training did not clearly beat off-the-shelf pretrained features. Likely reasons: short training from random weights, a noisy batch-hard loss, noisy labels for subtle classes, and a gallery that is 85% `none`.
- **Approximate search:** an IVF index with 256 cells took 0.77 s at `nprobe=1` against 32 s for exact search on the same CPU (about 40x faster), with unchanged class-level macro recall (R@1 0.548 vs 0.544, R@10 0.678 vs 0.675). The overlap with the exact top-10 is low (0.19 at `nprobe=1`) because thousands of `none` embeddings are near-ties, so class recall is the more meaningful measure.

## Key takeaways

- Large, distinctive defects (Edge-Ring, Random, Near-full, Donut) are easy for every method.
- Subtle, local defects (Scratch, Loc, Edge-Loc) are hard for every method: rebalancing, anomaly scoring and metric learning all struggled.
- Accuracy and overall Recall@1 hide this because of the 85% normal class; macro-F1, PR-AUC and per-class recall do not.
- Several results are honest negatives (aggressive class weights hurt; triplet embeddings only matched pretrained features).

## Repository layout

```
notebooks/
  01_data_prep.ipynb        load pickle, labels, class counts, samples, splits, resize
  02_cnn_baseline.ipynb     CNN baseline, weighted loss, undersampling, focal loss
  03_autoencoder.ipynb      conv autoencoder, AUROC, reconstructions
  04_embeddings.ipynb       triplet ResNet18, t-SNE, FAISS retrieval, IVF
results/                    result tables and figures
notes.md                    what broke and why, per day
```

## How to reproduce

Run in Google Colab with a T4 GPU, in notebook order.

1. Notebook 01 downloads the dataset with the Kaggle API (`kaggle datasets download -d qingyi/wm811k-wafer-map`), builds the labeled set, resizes to 64x64 and saves `wafers_64.npz` and `splits.npz` to Google Drive (`wafer_project/`).
2. Notebooks 02 to 04 load those two files. No notebook needs the 2 GB original file again.
3. Libraries: PyTorch, torchvision, scikit-learn, pandas, matplotlib, OpenCV, `faiss-cpu`.

Data and model weights are not stored in this repository.

## Limitations

- One training run per method, so small differences are not statistically reliable. Repeating with several seeds is planned.
- Labels are noisy: some `Edge-Loc` samples look like `none`.
- The 64x64 nearest-neighbor resize distorts wafers with rectangular dies and may lose very thin defects (the effect on scratches has not been checked).
- `Near-full` has only 23 validation and 22 test wafers, so its scores are noisy.
- Model selection (epoch and method) used the validation set. The final chosen model will be evaluated once on the test set.

## Still to do

- Ablations: embedding size (128, 256, 512), margin, triplet loss vs weighted cross-entropy, initialising from pretrained weights.
- Verification test: given 5 reference wafers per class, decide whether a query belongs to the same class.
- Gradio demo: upload a wafer map, get the top-5 similar wafers, an anomaly score and a predicted class.
- Augmentation (flips and 90 degree rotations) and a look at how the resize treats scratches.
- Final evaluation of the chosen model on the test set.
