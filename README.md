# Banana Ripeness Classification — Custom CNN vs MobileNetV2

Four-class image classification (`unripe` / `ripe` / `overripe` / `rotten`) on the Roboflow Banana Ripeness v6 dataset of 13,478 photos. The project tests how far a frozen, ImageNet-pretrained CNN gets on the task and whether a custom network trained from scratch can close — or beat — that gap, with and without residual connections and squeeze-and-excitation attention.

**Headline result:** a tiny custom 3-block CNN (M1, ~0.11M parameters) marginally **outperforms** a frozen MobileNetV2 benchmark (2.26M parameters) at **98.0% test accuracy**, while a deeper residual + SE network (M2) underperforms — a clean lesson in capacity, regularisation, and when extra depth stops helping.

> CBS Machine Learning & Deep Learning final project (KAN-CDSCO2004U), 2026.
> Authors: Mikołaj Sapek, Julia Nowak, Yasemin Pagano, Teodor Nedevski. Supervisor: Somnath Mazumdar.

📄 Part of my portfolio: [mikolajpawelsapek.eu](https://mikolajpawelsapek.eu/Projects/ml-banana-ripeness.html)

---

## Research question

> How accurately can a frozen ImageNet-pretrained CNN (MobileNetV2) classify banana ripeness, and can a custom-built CNN close the performance gap with or without residual connections and SE attention?

## The three models

| ID | Model | Role |
|---|---|---|
| Benchmark | Frozen MobileNetV2 + trained softmax head | Pretrained ImageNet reference |
| **M1** | Custom 3-block CNN from scratch | Main own model; best final result |
| M2 | Custom Residual + SE CNN from scratch | Improved architecture from M1 error analysis |

## Results

| Model | Accuracy | Macro-F1 | Macro ROC-AUC | Params (M) | Inference ms/img |
|---|---:|---:|---:|---:|---:|
| Benchmark MobileNetV2 | 0.9771 | 0.9781 | 0.9986 | 2.263 | 89.7 |
| **M1 Custom CNN** | **0.9801** | **0.9807** | **0.9988** | **0.111** | **84.4** |
| M2 Residual + SE CNN | 0.9297 | 0.9304 | 0.9913 | 1.319 | 85.1 |

Bootstrap 95% CIs for the benchmark ([0.9699, 0.9832]) and M1 ([0.9740, 0.9862]) overlap, so the 0.3 pp gap is within sampling noise — M1 matches a much larger pretrained model with ~20× fewer parameters. M2 is clearly worse, mainly because its overripe recall collapses to 0.846.

### Model comparison
![Model comparison](figures/fig-003.png)

### Grad-CAM interpretability
![Grad-CAM heatmaps](figures/fig-007.png)

### Confusion matrices
![Confusion matrices](figures/fig-006.png)

### Architectures
| Benchmark (MobileNetV2) | M1 (custom CNN) | M2 (Residual + SE) |
|---|---|---|
| ![Benchmark](figures/arch-benchmark.png) | ![M1](figures/arch-m1.png) | ![M2](figures/arch-m2.png) |

## Dataset & method

- **Source:** Roboflow Universe Banana Ripeness v6 (CC BY 4.0), 13,478 RGB images at 416×416 px, EXIF stripped.
- **Leak-aware split:** perceptual-hash (pHash) group-stratified 70/15/15 — 9,186 train / 1,970 val / 1,962 test, with **0 cross-split near-duplicates**. Roboflow's offline augmentation creates near-duplicates; pHash grouping prevents train-test leakage.
- **Training:** weighted sparse categorical cross-entropy for class imbalance, mild train-only online augmentation, cosine LR decay with early stopping.
- **Evaluation:** accuracy, macro-/weighted-F1, macro ROC-AUC, per-class recall, bootstrap 95% CIs, Grad-CAM.
- **Stack:** Python, TensorFlow/Keras, NumPy, scikit-learn, Matplotlib; Google Colab GPU.

## Key takeaways

1. A small, well-regularised custom CNN can match a frozen pretrained model at a fraction of the size — capacity is not the bottleneck here.
2. M2 failed despite being deeper: capacity oversizing plus early stopping before cosine decay could regularise, with the main error boundary at overripe vs rotten.
3. Leak prevention matters: pHash-aware splitting was essential because Roboflow's offline augmentation produces near-duplicate images.

## Repository contents

- `banana_ripeness_classification.ipynb` — full executable notebook (preprocessing, training, evaluation, Grad-CAM)
- `paper.pdf` — final report
- `figures/` — all figures used in the report and README

## License

Code released under the MIT License. The underlying dataset is © its authors under CC BY 4.0 (Roboflow Universe).
