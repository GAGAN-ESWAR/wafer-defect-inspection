Class imbalance
The numbers: 172,950 labeled wafers. none has 147,431 (85.2%). The 8 defect classes together have 25,519. Near-full has 149, about 1,000 times fewer than none.
Why accuracy misleads: a model that always predicts none scores about 85% accuracy and catches zero defects. In inspection, a missed defect costs far more than a false alarm.
What to report instead:
Per-class precision, recall and F1.
Macro-F1, the average of the per-class F1 scores, so rare classes count as much as none.
PR-AUC, which is more informative than ROC-AUC when positives are rare.
What we do about it: class-weighted loss, undersampling none, and focal loss. We compare all three in one table.
Rule for fixing it: apply these only to the training set. The validation and test sets must keep the real class proportions, otherwise the scores don't reflect real use.
Why stratified splits: they keep each class at about 70/15/15, so every class appears in all three splits.
Caveat: the test set has only 22 Near-full wafers. A score for that class is noisy, so don't over-trust a single number.
Resizing to 64×64
The problem: the wafer maps come in 346 different grid sizes, mostly 25 to 44 cells per side. A CNN needs one fixed input size.
The choice: I resized every map to 64×64 with nearest-neighbor interpolation (cv2.INTER_NEAREST).
Why nearest-neighbor: the values are categories (0 is outside the wafer, 1 is a working die, 2 is a failed die). Bilinear would average a 1 and a 2 into 1.5, which means nothing and blurs sharp defect patterns. Nearest-neighbor only copies existing values, so the output stays exactly 0, 1, 2.
Trade-offs:
Some wafers have rectangular dies, so resizing slightly distorts their shape.
Upscaling makes cells blocky, with some copied into 2×2 blocks and some into 3×3.
Any map larger than 64 cells loses some cells. Thin defects like scratches are most at risk, so I'll check this in the failure cases.
Result: X has shape (172950, 64, 64) as uint8, with labels as IDs 0 to 8, saved to Drive.


Baseline CNN (3 conv layers, about 549k parameters) reached val macro-F1 0.819 with 96.8% accuracy, so accuracy hides the weak rare classes.
Full inverse-frequency weights over-predicted rare classes (macro-F1 0.750). Sqrt weights and focal loss matched the baseline (0.814), and undersampling overfit (0.769).
Scratch is the weak class (recall 0.25, with 51% predicted as none), so rebalancing isn't enough. Next I'll try flip and rotation augmentation and look at the resized scratches.


The autoencoder trained on normal wafers only reached test AUROC 0.794. Near-full and Random are near 1.0, and Scratch is at chance (0.51).
Lower training MSE didn't improve AUROC (the best was epoch 1), because the model gets better at reconstructing defects too. Its output is basically a generic healthy wafer, so the score mostly counts failed dies.
Some normal wafers with unusual die layouts get very high error, which causes false alarms. Ideas to try: a different latent size, masking the empty corners, scoring connected clusters of failed dies instead of the average error.


Batch-hard triplet loss with margin 0.2 collapsed: the loss stuck near 0.18 and the average distance between classes was only 0.08, so the margin was larger than the whole embedding spread.
Fixed it with a soft-margin loss (softplus) and a lower learning rate (1e-4). Between-class distance rose to 0.70.
The t-SNE on validation wafers shows Edge-Ring, Random, Near-full and Donut clustering, while Loc, Edge-Loc, Scratch and none overlap.

Triplet-trained embeddings (macro R@1 0.544) did not clearly beat raw ImageNet ResNet18 features (0.540), so the training added little. Local defects (Loc, Edge-Loc, Scratch) retrieve worst.
Overall Recall@1 (0.902) is dominated by none (85% of queries), so I report macro and per-class numbers.
IVF search was about 40 times faster than exact (0.77 s vs 32 s) with unchanged class recall. Its overlap with the exact top-10 is low because many neighbors are near-ties.


Embedding size (128, 256, 512) and margin (0.1, 0.2, 0.5) made no difference beyond run-to-run noise. The soft margin was slightly better at larger K.
Margin 0.2 trains fine at learning rate 1e-4, so the earlier collapse was caused by the high learning rate (1e-3).
A weighted cross-entropy classifier's 128-d embeddings beat every triplet variant by about 0.25 macro Recall@1 (0.810 vs 0.559) and verify better (AUROC 0.976 vs 0.820). I'll use the classifier as the embedding model.


The demo needs only inference, so it runs on a CPU. Embedding the 24k-wafer gallery took about 14 minutes on the CPU, so I saved it to Drive.
An Edge-Ring example was classified as Edge-Loc (0.94) and its neighbors were a mix of both classes, so these two classes overlap.
Top neighbor similarity of 1.0 suggests near-duplicate wafers. My split is random by wafer, not by lot, so sibling wafers may sit in both train and validation, and my validation numbers may be optimistic.
