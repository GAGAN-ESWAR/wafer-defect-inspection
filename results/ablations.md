Validation set, gallery = training wafers, one seed per run, same 3,000 training steps.
Noise between runs is about 0.02 at Recall@1, so smaller gaps are not meaningful.

| Experiment | Macro R@1 | Macro R@5 | Macro R@10 |
|---|---|---|---|
| Triplet, soft margin, 128-d | 0.559 | 0.632 | 0.672 |
| Triplet, soft margin, 256-d | 0.539 | 0.611 | 0.646 |
| Triplet, soft margin, 512-d | 0.561 | 0.637 | 0.675 |
| Triplet, margin 0.1 | 0.536 | 0.591 | 0.618 |
| Triplet, margin 0.2 | 0.547 | 0.603 | 0.632 |
| Triplet, margin 0.5 | 0.537 | 0.592 | 0.620 |
| Weighted cross-entropy, 128-d | 0.810 | 0.907 | 0.937 |

Verification (5 reference wafers per class, 500 val queries per class, random wrong class
as negative): triplet AUROC 0.820 / accuracy 0.748; weighted CE AUROC 0.976 / accuracy 0.920.
