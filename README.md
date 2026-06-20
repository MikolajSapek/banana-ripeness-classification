# Banana Ripeness Classification — Custom CNN vs MobileNetV2

![M2 Residual + SE CNN architecture](figures/arch-m2.png)

Four-class image classification (`unripe` / `ripe` / `overripe` / `rotten`) on the Roboflow Banana Ripeness v6 dataset of 13,478 photos. The project tests how far a frozen, ImageNet-pretrained CNN gets on the task and whether a custom network trained from scratch can close — or beat — that gap, with and without residual connections and squeeze-and-excitation (SE) attention.

**Headline result:** a tiny custom 3-block CNN (M1, ~0.11M parameters) marginally **outperforms** a frozen MobileNetV2 benchmark (2.26M parameters) at **98.0% test accuracy**, while a deeper residual + SE network (M2) underperforms — a clean lesson in capacity, regularisation, and when extra depth stops helping.

> CBS Machine Learning & Deep Learning final project (KAN-CDSCO2004U), 2026.
> Authors: Mikołaj Sapek, Julia Nowak, Yasemin Pagano, Teodor Nedevski. Supervisor: Somnath Mazumdar.

📄 Portfolio write-up: [mikolajpawelsapek.eu](https://mikolajpawelsapek.eu/Projects/ml-banana-ripeness.html)

---

## Research question

> How accurately can a frozen ImageNet-pretrained CNN (MobileNetV2) classify banana ripeness, and can a custom-built CNN close the performance gap with or without residual connections and SE attention?

## The three models

| ID | Model | Description | Role |
|---|---|---|---|
| Benchmark | Frozen MobileNetV2 + trained softmax head | ImageNet weights frozen; only the dense classification head is trained | Transfer-learning reference |
| **M1** | Custom 3-block CNN from scratch | Three Conv→BN→ReLU→MaxPool blocks + GAP + dense head | Main own model; **best final result** |
| M2 | Custom Residual + SE CNN from scratch | Residual blocks with squeeze-and-excitation channel attention | Improved architecture motivated by M1's error analysis |

## Dataset

| Property | Value |
|---|---|
| Source | Roboflow Universe Banana Ripeness v6 (CC BY 4.0) |
| Raw size | 13,478 RGB images, 416×416 px, EXIF stripped |
| Split method | pHash-aware group-stratified 70/15/15 |
| Split sizes | 9,186 train / 1,970 validation / 1,962 test |
| Leak audit | **0 / 1,962** cross-split near-duplicates |

**Class counts (original):** unripe 3,033 (green skin), ripe 5,460 (yellow, little spotting), overripe 3,672 (yellow with brown spots), rotten 1,313 (black/collapsed skin). The class imbalance (rotten is rarest) is handled with weighted loss.

## Results

| Model | Accuracy | Macro-F1 | Weighted-F1 | Macro ROC-AUC | Inference ms/img |
|---|---:|---:|---:|---:|---:|
| Benchmark MobileNetV2 | 0.9771 | 0.9781 | 0.9771 | 0.9986 | 89.7 |
| **M1 Custom CNN** | **0.9801** | **0.9807** | **0.9801** | **0.9988** | **84.4** |
| M2 Residual + SE CNN | 0.9297 | 0.9304 | 0.9292 | 0.9913 | 85.1 |

### Per-class recall

| Class | Benchmark | M1 | M2 |
|---|---:|---:|---:|
| Unripe | 0.980 | 0.997 | 0.993 |
| Ripe | 0.968 | 0.986 | 0.957 |
| Overripe | 0.995 | 0.987 | **0.846** |
| Rotten | 0.974 | 0.963 | 0.925 |

M2's collapse is concentrated in **overripe recall (0.846)** — the overripe↔rotten boundary is the hardest part of the task.

### Complexity

| Model | Params (M) | Train time (min) | Inference ms/img |
|---|---:|---:|---:|
| Benchmark MobileNetV2 | 2.263 | 6.2 | 89.7 |
| M1 Custom CNN | 0.111 | 13.7 | 84.4 |
| M2 Residual + SE CNN | 1.319 | 16.3 | 85.1 |

### Bootstrap 95% confidence intervals

| Model | Test accuracy | 95% CI |
|---|---:|---:|
| Benchmark MobileNetV2 | 0.9771 | [0.9699, 0.9832] |
| M1 Custom CNN | 0.9801 | [0.9740, 0.9862] |
| M2 Residual + SE CNN | 0.9297 | [0.9185, 0.9409] |

Benchmark and M1 CIs overlap → the 0.3 pp gap is **within sampling noise**: M1 *matches* a much larger pretrained model with ~20× fewer parameters. M2 is clearly and significantly worse.

## Figures

### Model comparison
![Model comparison](figures/fig-003.png)

### Per-class recall
![Per-class recall](figures/fig-004.png)

### Confusion matrices
![Confusion matrices](figures/fig-006.png)

### Grad-CAM interpretability
![Grad-CAM heatmaps](figures/fig-007.png)

### Architectures
| Benchmark (MobileNetV2) | M1 (custom CNN) | M2 (Residual + SE) |
|---|---|---|
| ![Benchmark](figures/arch-benchmark.png) | ![M1](figures/arch-m1.png) | ![M2](figures/arch-m2.png) |

## Design decisions

- **pHash-aware split.** Roboflow's offline augmentation creates near-duplicate copies of source images. A naïve random split leaks augmented twins across train/test and inflates accuracy. Grouping images by perceptual-hash connected components and splitting on *groups* gives a verified 0 cross-split near-duplicates.
- **Mild train-only online augmentation.** Because Roboflow already augments offline, the online augmentation is intentionally light (small flips/rotations) and applied to the training set only — it is defensible precisely because it is not stacked aggressively on top of the offline pipeline.
- **Weighted sparse categorical cross-entropy.** Class weights counter the rotten-class scarcity so the rare-but-important "rotten" decisions aren't sacrificed.
- **Cosine LR decay + early stopping.** Stable convergence; M2's early stopping likely fired *before* cosine decay could regularise the larger network, contributing to its underperformance.

## Oral defence — core answers

- **Own model:** M1, a custom 3-block CNN trained from scratch.
- **Benchmark:** frozen MobileNetV2, only the softmax head trained.
- **Improved own model:** M2, custom residual blocks plus SE attention.
- **Best final model:** M1 — accuracy 0.9801, macro-F1 0.9807.
- **Why M2 failed:** deeper architecture, capacity oversizing, early stopping before cosine decay could regularise, and weak overripe recall (0.846).
- **Why pHash split:** offline augmentation creates near-duplicates; grouping pHash-connected components prevents train–test leakage.
- **Main failure boundary:** overripe vs rotten.

## Limitations

1. Single-source Roboflow dataset with mostly controlled studio backgrounds.
2. Online augmentation was not ablated separately from Roboflow's offline augmentation.
3. Ripeness is ordinal, but the models treat it as nominal classification.
4. M2's added capacity did not pay off and may have overcomplicated the task.
5. No external in-the-wild (supermarket/warehouse) evaluation images were available.

## Future work

1. External shelf/warehouse evaluation in real conditions.
2. Ablation with no online augmentation.
3. Lighter M2 variants (fewer residual stages, lighter SE blocks).
4. Ordinal or cost-sensitive loss to penalise overripe↔rotten confusions.

## Repository contents

- `banana_ripeness_classification.ipynb` — full executable notebook (preprocessing, leak audit, three models, evaluation, Grad-CAM)
- `paper.pdf` — final report
- `figures/` — all figures used in the report and README

## License

Code released under the MIT License. The underlying dataset is © its authors under CC BY 4.0 (Roboflow Universe).
