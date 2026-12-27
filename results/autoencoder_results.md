Conv autoencoder trained on normal (`none`) wafers only, 64-number bottleneck.
Epoch chosen by validation AUROC (epoch 1, val 0.7915). Test AUROC: 0.794.

| Class | AUROC vs normal (test) |
|---|---|
| Near-full | 1.000 |
| Random | 0.999 |
| Donut | 0.950 |
| Center | 0.876 |
| Edge-Ring | 0.843 |
| Edge-Loc | 0.739 |
| Loc | 0.654 |
| Scratch | 0.508 |
