Gallery = training wafers, queries = validation wafers. Recall@K = a query counts as a hit
if any of its top-K neighbors has the same class. Macro = mean over the 9 classes.

| Embedding | Macro R@1 | Macro R@5 | Macro R@10 |
|---|---|---|---|
| Triplet-trained ResNet18 (128-d) | 0.544 | 0.636 | 0.675 |
| Raw ImageNet ResNet18 (512-d) | 0.540 | 0.668 | 0.717 |

Weakest classes (triplet, R@1): Scratch 0.10, Edge-Loc 0.16, Loc 0.17.
IVF (256 cells) vs exact search: 0.77 s vs 32 s at nprobe=1, macro recall unchanged.
