# Defense sheet 2: Wafer defect inspection with embeddings (WM-811K)

How to use: say the 30-second version out loud, know the numbers in section 7, then practise the questions in section 6 without looking. All numbers are validation numbers unless marked test.

## 0. The 30-second version

I worked on WM-811K, a dataset of semiconductor wafer maps (a pass/fail grid for every die on a wafer). I built three things: a classifier for the defect pattern, an autoencoder that flags unusual wafers after seeing only normal ones, and a similarity search that finds past wafers that look alike. 85% of the wafers are normal, so I judged everything by macro-F1, PR-AUC and per-class recall, never accuracy. Large defects are easy for every method. Thin or local ones (Scratch, Loc, Edge-Loc) are hard, and a ResNet18 trained as a weighted classifier gave far better embeddings than triplet loss (macro Recall@1 0.81 against 0.56). On the held-out test set the best embedding and the best classifier turned out to be different models: the ResNet18 for retrieval (test macro Recall@1 0.811), the small CNN for classification (test macro-F1 0.812 against 0.646). I also built a small Gradio demo that shows the predicted class, the five most similar wafers and an anomaly score.

## 1. Problem

- Every die on a wafer is tested pass or fail. The spatial pattern of failures (ring, scratch, cluster) points to the process step that went wrong.
- Three questions: (1) classify the pattern, (2) flag defective wafers without defect labels, (3) retrieve similar wafers by nearest-neighbor search.
- Why it matters: engineers can look up "which past wafers looked like this, and what was the cause".

## 2. Data and setup

- 172,950 labeled wafers, 9 classes. `none` is 147,431 (85.2%); `Near-full` has only 149.
- 346 different grid sizes, so everything is resized to 64x64 with nearest-neighbor interpolation. Reason: the values are categories (0 outside, 1 working, 2 failed), and averaging would create meaningless in-between values.
- Stratified 70/15/15 split (seed 42), so each split keeps the class proportions. Train 121,065, validation 25,942, test 25,943.
- Validation is for choices (epoch, method). The test set was touched once per model at the end, after the choices were made (autoencoder, small CNN, weighted-CE ResNet18), and nothing was changed after seeing the numbers. Test and validation agreed (CNN macro-F1 0.812 vs 0.819, ResNet18 retrieval 0.811 vs 0.810).

## 3. Why each model

| Step | Model | Why I chose it | Result |
|---|---|---|---|
| Baseline | Small CNN (548,873 parameters) | Simple reference that everything else is compared to | Macro-F1 0.819, accuracy 0.968, Scratch recall 0.251 |
| Imbalance | Weighted loss, undersampling, focal loss | `none` is 85%, so test the standard fixes | None clearly beat the baseline (macro-F1 0.750 to 0.814) |
| Anomaly | Conv autoencoder (64-d bottleneck), trained on normal wafers only | Defects are rare and varied, so learn "normal" and score the reconstruction error | Test AUROC 0.794 |
| Embeddings | ResNet18 with triplet loss, batch-hard mining | Retrieval needs a space where similar wafers are close, not a fixed class list | Macro R@1 0.544, same as raw ImageNet features (0.540) |
| Embeddings, second try | ResNet18 trained as a weighted classifier (square-root weights), 128-d layer as the embedding | Triplet loss lost to the baseline, so test the simplest alternative | Macro R@1 0.810 (test 0.811); as a classifier only macro-F1 0.646 on test |
| Search | FAISS exact and IVF | Nearest-neighbor search must be fast over 120k vectors | IVF 0.77 s against 32 s exact, with the same class recall |

## 4. Why these metrics

- **Macro-F1 and per-class recall:** accuracy is misleading because always predicting `none` scores about 85%. Macro averages over classes, so rare classes count equally.
- **PR-AUC:** a threshold-free measure that does not reward the huge number of easy negatives.
- **AUROC (autoencoder, verification):** how well a score separates two groups. Per-class AUROC uses only that class plus normal wafers.
- **Recall@K, macro:** a query is a hit if any of its top-K neighbors has the same class. The overall R@1 of 0.902 is mostly `none`, so I report the macro mean.
- **Verification test:** given a wafer and a claimed class, compare it with 5 reference wafers of that class by cosine similarity. This tests the embedding without a classifier head.

## 5. What failed, and what I learned

1. **Full inverse-frequency class weights hurt** (macro-F1 0.750). The weights spread about 1,000x, so the model over-predicted rare classes and precision collapsed. Square-root weights fixed it.
2. **Undersampling hurt** (0.769). It threw away most normal wafers and overfit the small remaining set.
3. **The autoencoder is blind to thin defects.** Scratch AUROC is 0.508 (chance). The score is mostly a count of failed dies. Best validation AUROC was at epoch 1: lower training error did not mean better detection.
4. **Triplet training collapsed** (margin 0.2, learning rate 1e-3). The loss stuck near 0.18 and the average between-class distance (0.08) was below the margin. I found it by printing within-class and between-class distances. I changed to a soft margin and learning rate 1e-4 at the same time. The later ablation showed the learning rate was the main cause (margin 0.2 trains fine at 1e-4, single seed).
5. **Triplet embeddings only matched raw ImageNet features** and lost to a plain weighted classifier. Embedding size (128, 256, 512) and margin (0.1, 0.2, 0.5) made no difference beyond noise (about 0.02 at R@1).
6. **The best embedding was a poor classifier.** The weighted-CE ResNet18 won on retrieval and verification, but on test its class head has macro-F1 0.646 against 0.812 for the small CNN. The square-root weights make it over-call rare classes: recall is high (Scratch 0.68) but precision is low (0.21), and 2,360 of 22,115 normal wafers (10.7%) are flagged as defects. I chose it on retrieval and never measured its class head until the final run. I should have checked it on validation first.
7. **Late catch: my split is random by wafer, not by lot.** Wafers from one lot look alike, so near-duplicates can be in both train and validation (one validation wafer had a training neighbor with similarity 1.0). My validation numbers, retrieval most of all, may be optimistic. I have not measured how much.

## 6. Questions I should expect

**Why not just report accuracy?**
Because 85% of the wafers are normal. A model that always predicts `none` gets about 85%. Macro-F1, PR-AUC and per-class recall show what happens to the rare classes.

**Why does square-root weighting work better than full weights?**
Full inverse-frequency weights make a Near-full error about 1,000 times more costly than a `none` error. The model then predicts rare classes too often and precision falls. Square-root weights keep the rare classes in play without that extreme.

**Why train the autoencoder only on normal wafers, and what does its score mean?**
Defects are rare and come in many forms, so I model normal and treat what it cannot reconstruct as unusual. The score is the per-wafer reconstruction error. It works for big defects (Near-full 1.000, Random 0.999) and fails for thin ones (Scratch 0.508) because a scratch changes very few dies.

**Explain triplet loss and batch-hard mining.**
Take an anchor, a positive (same class) and a negative (different class). The loss pushes the anchor closer to the positive than to the negative by a margin. Batch-hard mining picks, for each anchor in the batch, the farthest positive and the closest negative, which gives the strongest learning signal but is sensitive to noisy labels. My batches had 9 classes x 12 wafers so every anchor has positives and negatives.

**Why did triplet training collapse, and how did you find it?**
The loss stayed near 0.18 and all embeddings ended up close together. I printed the mean same-class and different-class distances (0.0045 and 0.0835) and saw that the between-class distance was below the margin. The cause, shown by the ablation, was the learning rate 1e-3: margin 0.2 trains normally at 1e-4. It is a single seed.

**Why did a plain classifier give better embeddings than triplet loss?**
I do not know for certain. The comparison is not controlled: the loss, learning rate and batch composition all differ. It shows that the classifier is better in practice here, not why. My guesses: cross-entropy uses every example in every step, triplet batch-hard uses one pair per anchor, and the labels for subtle classes are noisy.

**Why does the margin barely matter?**
For most anchors the batch-hard triplet is violated by a wide gap, and the gradient does not depend on the margin there. The margin only changes the few almost-satisfied triplets.

**What is Recall@K and why macro?**
A hit means at least one of the top K neighbors has the true class. Macro is the mean over classes. Overall R@1 is 0.902, but 85% of queries are `none`, so the number hides that Scratch is at 0.10 for the triplet model.

**Why validation and test?**
I chose epochs and methods using validation, so validation is slightly optimistic. The test set is used once per model at the end for an honest estimate. Here the two agreed closely, for example CNN macro-F1 0.819 on validation and 0.812 on test.

**Which of your models is the best?**
It depends on the job. For classification the small CNN (test macro-F1 0.812, accuracy 0.967). For retrieval and same-or-different verification the weighted-CE ResNet18 (test macro Recall@1 0.811, verification AUROC 0.975). I did not expect the split, and I report it as a finding: the model that makes the best embedding makes a worse classifier because of its class weights.

**Is the ResNet18 better at scratches?**
It finds more of them (recall 0.68 against 0.27 on test) but with many false alarms (precision 0.21 against 0.61), so the F1 is no better (0.32 against 0.38). Scratch is unsolved with both.

**How could your results be optimistic?**
Lot leakage in the split, model selection on the validation set, a single seed per run, and a verification test with one random reference set and easy random negatives.

**What is IVF and what is the trade-off?**
IVF clusters the vectors into cells (256 here) and searches only the `nprobe` nearest cells. At `nprobe=1` it took 0.77 s against 32 s for exact search, with unchanged class recall. The overlap with the exact top-10 was only 0.19 because thousands of `none` embeddings are near-ties, so class recall is the better measure.

**Why nearest-neighbor resize?**
The maps hold categories, and nearest-neighbor keeps the values exactly 0, 1 and 2. A drawback: it can lose very thin defects, and I have not checked the effect on scratches.

**Is the demo deployed?**
It runs in a notebook with a temporary public link. It uses the small CNN for the class (the better classifier on test), the weighted-classifier ResNet18 embedding for the similar wafers, and the autoencoder for the anomaly score. I put the CNN in after the test run showed that the ResNet18's class head over-calls rare classes. The side effect is that it misses more scratches, so the neighbor panel is worth reading next to the label.

## 7. Numbers to remember

| Item | Value |
|---|---|
| Labeled wafers / classes / `none` share | 172,950 / 9 / 85.2% |
| CNN baseline macro-F1 / accuracy / Scratch recall | 0.819 / 0.968 / 0.251 |
| Weighted full / sqrt / undersample / focal macro-F1 | 0.750 / 0.814 / 0.769 / 0.814 |
| Autoencoder test AUROC (Scratch, Near-full) | 0.794 (0.508, 1.000) |
| Macro R@1: triplet / raw ImageNet / weighted CE | 0.544 / 0.540 / 0.810 |
| Weighted CE R@1 on Edge-Loc, Loc, Scratch | 0.751, 0.664, 0.525 |
| Verification AUROC: triplet / weighted CE | 0.820 / 0.976 |
| IVF against exact search | 0.77 s against 32 s |
| Test macro-F1: small CNN / ResNet18 class head | 0.812 / 0.646 |
| Test macro PR-AUC: small CNN / ResNet18 class head | 0.869 / 0.811 |
| Normal wafers flagged as defects (test): CNN / ResNet18 | about 310 / 2,360 of 22,115 |
| Test retrieval, weighted CE: macro R@1 / R@5 / R@10 | 0.811 / 0.904 / 0.924 |
| Test verification, weighted CE: AUROC / accuracy | 0.975 / 0.917 |
| Noise level for single runs | about 0.02 |

## 8. What I would change

1. **Lot-grouped split** (the dataset has a `lotName` column), and re-run the key comparisons to measure the leakage.
2. **Several seeds** for the key runs, so that differences can be called real.
3. **A controlled triplet-versus-classifier comparison** with the same learning rate and batches, so I can say why.
4. **A harder verification test** with confusable negatives (for example Edge-Loc against Edge-Ring) and several reference sets.
5. **Pretrained initialisation and augmentation** (flips, 90 degree rotations) for the embedding network.
6. **Check the resize on scratches**, and try a higher resolution, since thin defects are the weak spot.
7. **Fix the false alarms of the ResNet18's class head** with a k-nearest-neighbor vote on its embeddings or a bias correction of its class scores, chosen on validation and then evaluated once on test as version 2. Then calibrated probabilities and a threshold for flagging a wafer.
8. **Measure the class head on validation before choosing a model for a role**, not only the metric I optimised for.
