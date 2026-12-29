# Wafer Defect Inspection with Embeddings (WM-811K)

Classification, anomaly detection and similarity retrieval of semiconductor wafer maps, built step by step on the WM-811K dataset. The project compares a supervised CNN, several class-imbalance fixes, an autoencoder anomaly detector, and two ways of learning embeddings (triplet loss and a weighted-cross-entropy classifier), evaluated with FAISS-style retrieval and a same-or-different verification test, and a small Gradio demo that puts the three models together.

**Status:** first version complete. Numbers in sections 1 to 5 are on the **validation** set unless stated otherwise. Section 6 is the final evaluation on the **test** set, run once per model after all choices were made, with nothing changed afterwards (the autoencoder's test AUROC is in section 2). Section 7 is the demo.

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

## 5. Ablations and verification test

**Setup:** validation set, gallery = training wafers, one seed per run, the same 3,000 training steps (15 epochs of 200 steps for the triplet runs) and the same retrieval scoring. Repeating the reference configuration gave macro Recall@1 of 0.544 and then 0.559, so **differences below about 0.02 are not meaningful**.

| Experiment | Macro R@1 | Macro R@5 | Macro R@10 |
|---|---|---|---|
| Triplet, soft margin, 128-d | 0.559 | 0.632 | 0.672 |
| Triplet, soft margin, 256-d | 0.539 | 0.611 | 0.646 |
| Triplet, soft margin, 512-d | 0.561 | 0.637 | 0.675 |
| Triplet, margin 0.1 | 0.536 | 0.591 | 0.618 |
| Triplet, margin 0.2 | 0.547 | 0.603 | 0.632 |
| Triplet, margin 0.5 | 0.537 | 0.592 | 0.620 |
| **Weighted cross-entropy classifier, 128-d** | **0.810** | **0.907** | **0.937** |

**Findings**

- **Embedding size** (128, 256, 512) made no difference beyond noise, so 128 is the choice: its index is four times smaller than the 512-d one.
- **Margin** values 0.1, 0.2 and 0.5 are within about 0.01 of each other at Recall@1. For most anchors the batch-hard triplet is violated by a wide gap, so the margin only changes the few almost-satisfied ones. The soft margin was about 0.04 to 0.05 better at Recall@5 and @10.
- **The earlier collapse was caused by the learning rate.** Margin 0.2 trains normally at learning rate 1e-4, while the collapsed run used the same margin at 1e-3 (single seed).
- **A plain weighted-cross-entropy classifier beat every triplet variant.** Using the 128-number layer of a ResNet18 trained with square-root class weights as the embedding gave macro Recall@1 0.810 against 0.559. Recall@1 for the hard classes: Edge-Loc 0.751 vs 0.162, Loc 0.664 vs 0.152, Scratch 0.525 vs 0.084. This comparison is not perfectly controlled (the classifier used learning rate 1e-3 and natural batches, the triplet runs used 1e-4 and class-balanced batches), but the gap is far larger than the run-to-run noise. The ResNet18's nearest-neighbor lookup also finds more scratches than the small CNN of section 1 (Scratch recall 0.25), but recall alone ignores false alarms, and the classification results in section 6 show that this model over-calls rare classes.

**Verification test.** Given a wafer and a claimed class, 5 random reference wafers of that class are chosen from the training set. The wafer's score is its mean cosine similarity to those references, and it is accepted as "same class" above a threshold. Each of up to 500 validation queries per class gets one "same" trial (its true class) and one "different" trial (a random wrong class). The threshold is chosen on one half of the queries and accuracy is measured on the other half.

| Embedding | AUROC | Accuracy |
|---|---|---|
| Triplet ResNet18 (128-d) | 0.820 | 0.748 |
| Weighted-CE ResNet18 (128-d) | **0.976** | **0.920** |

AUROC by true class:

| Class | Triplet | Weighted CE |
|---|---|---|
| Center | 0.898 | 0.997 |
| Donut | 0.947 | 0.997 |
| Edge-Loc | 0.733 | 0.981 |
| Edge-Ring | 0.988 | 0.997 |
| Loc | 0.760 | 0.872 |
| Near-full | 0.887 | 1.000 |
| Random | 0.676 | 0.870 |
| Scratch | 0.738 | 0.959 |
| none | 0.714 | 0.990 |

Caveats: a single random set of 5 references per class and a single seed; the "different" trials use a random wrong class, which is often an easy negative (a harder test would use the most confusable class); `Near-full` has only 23 validation queries.

## 6. Final test-set evaluation

The models were chosen on validation first, then each was run once on the test split (25,943 wafers; `Near-full` has only 22). Nothing was changed after seeing these numbers (`07_test_evaluation.ipynb`). The triplet model lost on validation and was not run on test.

**Classification (test)**

| Model | Macro-F1 | Macro PR-AUC | Accuracy | Normal wafers called defects |
|---|---|---|---|---|
| Small CNN (section 1) | **0.812** | **0.869** | **0.967** | about 310 of 22,115 |
| Weighted-CE ResNet18, class head (section 5) | 0.646 | 0.811 | 0.891 | 2,360 of 22,115 (10.7%) |

Validation macro-F1 was 0.819 for the CNN and 0.636 for the ResNet18, so test and validation agree.

| Class | Test wafers | CNN precision / recall / F1 | ResNet18 precision / recall / F1 |
|---|---|---|---|
| Center | 644 | 0.948 / 0.905 / 0.926 | 0.598 / 0.947 / 0.733 |
| Donut | 83 | 0.980 / 0.602 / 0.746 | 0.401 / 0.952 / 0.564 |
| Edge-Loc | 779 | 0.739 / 0.843 / 0.788 | 0.463 / 0.881 / 0.607 |
| Edge-Ring | 1,452 | 0.989 / 0.956 / 0.972 | 0.984 / 0.951 / 0.967 |
| Loc | 539 | 0.629 / 0.772 / 0.693 | 0.297 / 0.733 / 0.422 |
| Near-full | 22 | 0.952 / 0.909 / 0.930 | 0.468 / 1.000 / 0.638 |
| Random | 130 | 0.879 / 0.892 / 0.885 | 0.823 / 0.500 / 0.622 |
| Scratch | 179 | 0.605 / 0.274 / 0.377 | 0.210 / 0.676 / 0.321 |
| none | 22,115 | 0.988 / 0.986 / 0.987 | 0.997 / 0.893 / 0.942 |

- **The small CNN is the better classifier**, with a higher F1 in all nine classes. The ResNet18's square-root class weights make it over-call rare classes: its recall is high (0.95 for Center and Donut, 1.00 for Near-full) but its precision is low, and about one normal wafer in nine is flagged as a defect.
- **Scratch is still unsolved.** The CNN finds 27% of scratches with 61% precision, the ResNet18 finds 68% with 21% precision, and both end at an F1 near 0.35.
- This model was chosen for retrieval and verification, not classification. Its class head was not measured until this evaluation.

**Retrieval (test), weighted-CE ResNet18 embedding.** Gallery = training wafers, queries = test wafers.

| | R@1 | R@5 | R@10 |
|---|---|---|---|
| Macro | 0.811 | 0.904 | 0.924 |
| Overall | 0.964 | 0.987 | 0.991 |

Validation macro was 0.810 / 0.907 / 0.937. Per class, Recall@1 / Recall@10: Center 0.915 / 0.980, Donut 0.711 / 0.892, Edge-Loc 0.760 / 0.920, Edge-Ring 0.965 / 0.989, Loc 0.696 / 0.905, Near-full 1.000 / 1.000, Random 0.792 / 0.923, Scratch 0.475 / 0.709, none 0.985 / 0.999. Recall@1 is the recall of a 1-nearest-neighbor classifier, so it does not show false alarms.

**Verification (test), same protocol as section 5:** AUROC **0.975**, accuracy **0.917** (validation 0.976 and 0.920). AUROC by true class: Center 0.998, Donut 0.988, Edge-Loc 0.965, Edge-Ring 0.997, Loc 0.906, Near-full 1.000, Random 0.843, Scratch 0.958, none 0.993.

Caveats: one seed per model; the test split is random by wafer like validation, so the lot caveat in the limitations applies to it too; the verification test uses one random reference set and easy random negatives; `Near-full` has 22 test wafers.

## 7. Demo

A Gradio app (`06_demo.ipynb`) combines the models. Upload a wafer map image (dark = outside the wafer, gray = working die, white = failed die) or click an example, and it shows:

- **Predicted class:** the top 3 classes with probabilities, from the small CNN (section 1), which is the better classifier on test (section 6).
- **Top-5 similar wafers:** the 5 nearest labeled training wafers by cosine similarity in the 128-number embedding of the weighted-cross-entropy ResNet18 (section 5), with their class and similarity. The gallery holds 23,863 wafers: every defective training wafer plus 6,000 random normal ones, so that normal wafers (85% of the data) do not crowd out the rare classes.
- **Anomaly score:** the autoencoder's reconstruction error (section 2), shown as the share of 3,000 normal validation wafers that have a lower error (for reference, median error 0.0167 and 99th percentile 0.0343).

An uploaded image is converted back into a 0/1/2 wafer map (resized to 64x64 with nearest-neighbor, then thresholded). Converting a wafer map to an image and back returns the identical map. The built-in examples are validation wafers, one per class.

![Demo, Scratch example](results/demo_scratch.png)

![Demo, Edge-Ring example](results/demo_edge_ring.png)

The two examples show that the anomaly score and the classifier can disagree. The Edge-Ring wafer is predicted with 100% probability, all five neighbors are Edge-Ring, and its anomaly score is higher than that of 98% of normal wafers. The Scratch wafer is classified as Scratch with less confidence (63%, with 37% for Loc) and all five neighbors are scratches, but its anomaly score is higher than only 33% of normal wafers: the autoencoder alone would not flag it, in line with its Scratch AUROC of 0.508 (section 2). These are two examples, not a measured result.

Demo limits: the class label comes from the small CNN, which misses many scratches (test recall 0.27, section 6), and its probabilities are not calibrated. In a sanity check on other validation wafers, one Scratch wafer was labeled Loc (0.84) although four of its five neighbors were scratches, and one Edge-Ring wafer was labeled Edge-Loc (0.93) with mixed neighbors, so the neighbor panel is worth reading next to the label. The app runs in a notebook with a temporary public link; a CPU is enough, because only the one-time embedding of the gallery (about 14 minutes on a CPU) is slow, and it is saved to a file.

## Key takeaways

- Large, distinctive defects (Edge-Ring, Random, Near-full, Donut) are easy for every method.
- Subtle, local defects (Scratch, Loc, Edge-Loc) are hard for the small CNN, the autoencoder and the triplet embeddings. A ResNet18 trained as a weighted classifier finds more of them (Scratch recall 0.68 against 0.27 for the CNN on test) but with many false alarms (precision 0.21 against 0.61), so the F1 of Scratch stays low for both (0.32 and 0.38). The class weights trade precision for recall, and Scratch is unsolved.
- Accuracy and overall Recall@1 hide this because of the 85% normal class; macro-F1, PR-AUC and per-class recall do not.
- A plain weighted-cross-entropy ResNet18 gave much better embeddings than every triplet-loss variant (macro Recall@1 0.810 vs 0.559) and verifies same-or-different with 5 references at AUROC 0.976 (test: macro Recall@1 0.811, AUROC 0.975).
- The best embedding is not the best classifier. On test the small CNN has macro-F1 0.812, while the ResNet18's class head has 0.646 because its class weights make it flag 10.7% of normal wafers as defects. The ResNet18 was chosen for retrieval and verification, and its class head was only measured at the final evaluation.
- Several results are honest negatives: aggressive class weights hurt, and triplet embeddings only matched pretrained ImageNet features and lost to the classifier. The triplet failure and its learning-rate cause are kept in the notebooks.

## Repository layout

```
01_data_prep_ipynb.ipynb    load pickle, labels, class counts, samples, splits, resize
02_cnn_baseline.ipynb       CNN baseline, weighted loss, undersampling, focal loss
03_autoencoder.ipynb        conv autoencoder, AUROC, reconstructions
04_embeddings.ipynb         triplet ResNet18, t-SNE, FAISS retrieval, IVF
05-ablations.ipynb          embedding size, margin, triplet vs weighted CE, verification test
06_demo.ipynb               Gradio demo: predicted class, similar wafers, anomaly score
07_test_evaluation.ipynb    final test-set evaluation: classification, retrieval, verification
results/                    result tables, figures and demo screenshots
notes.md                    what broke and why, per day
README.md                   this file
```

## How to reproduce

Run in Google Colab with a T4 GPU, in notebook order.

1. Notebook 01 downloads the dataset with the Kaggle API (`kaggle datasets download -d qingyi/wm811k-wafer-map`), builds the labeled set, resizes to 64x64 and saves `wafers_64.npz` and `splits.npz` to Google Drive (`wafer_project/`).
2. Notebooks 02 to 07 load those two files. No notebook needs the 2 GB original file again. Notebook 05 was run on a Kaggle GPU, with the two files uploaded as a private Kaggle dataset.
3. Notebook 06 also needs three saved model files: `ae.pt` (notebook 03), `cnn_baseline.pt` (notebook 02) and `abl_weighted_ce.pt` (notebook 05, copied from Kaggle to Drive). It runs on a CPU, or on a GPU for a faster gallery embedding. Notebook 07 needs `cnn_baseline.pt` (notebook 02) and `abl_weighted_ce.pt`, and a GPU, because it embeds all 121,065 training wafers.
4. Libraries: PyTorch, torchvision, scikit-learn, pandas, matplotlib, OpenCV, `faiss-cpu`, `gradio`.

Data and model weights are not stored in this repository.

## Limitations

- One training run per method, so small differences are not statistically reliable. Repeating with several seeds is planned.
- Labels are noisy: some `Edge-Loc` samples look like `none`.
- The 64x64 nearest-neighbor resize distorts wafers with rectangular dies and may lose very thin defects (the effect on scratches has not been checked).
- `Near-full` has only 23 validation and 22 test wafers, so its scores are noisy.
- The triplet-vs-classifier comparison changes several things at once (loss, learning rate, batch composition), so it shows that the classifier is better in practice here, not why.
- The verification test uses one random reference set per class and easy random negatives, so its accuracy is likely optimistic.
- **The split is random by wafer, not grouped by lot.** Wafers from the same lot often look alike, so near-duplicates can sit in both train and validation or test (in the demo, one validation wafer had a training neighbor with similarity 1.0). This could make the validation and test numbers optimistic, retrieval and verification most of all. The size of the effect has not been measured. The dataset has a `lotName` column, so a lot-grouped split is possible.
- Model selection (epoch and method) used the validation set. The test set was used once per model, after the choices were made (sections 2 and 6).
- The triplet model and the imbalance variants were not run on the test set; they are reported on validation only.

## Still to do

- Fix the false alarms of the ResNet18's class head: a k-nearest-neighbor vote on the embeddings, or a bias correction of the class scores, chosen on validation and then evaluated once on test as a second version.
- Optional: repeat the evaluation with a lot-grouped split to measure the leakage effect, repeat key runs with several seeds, a harder verification test with confusable negatives, initialising the embedding network from pretrained weights, flip and 90 degree rotation augmentation, and a look at how the resize treats scratches.
