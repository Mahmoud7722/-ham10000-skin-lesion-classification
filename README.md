# HAM10000 Skin Lesion Classification: Comparative Deep Learning Study

A comparative computer vision study evaluating four pretrained convolutional backbones—**ResNet50**, **ConvNeXtTiny**, **EfficientNetB0**, and **EfficientNetV2S**—on the 7-class **HAM10000** dermoscopic skin lesion dataset (`10,015` images).

Rather than optimizing solely for headline accuracy on an imbalanced medical dataset, this project enforces **lesion-level split integrity**, evaluates **minority-class and melanoma sensitivity**, and includes a **statistical significance audit** via paired bootstrap resampling.

---

## Why This Project Stands Out

* **Strict Zero-Leakage Protocol:** HAM10000 contains multiple dermoscopic views of the same lesion (`7,470` unique `lesion_id`s across `10,015` images). All models share an identical two-stage `StratifiedGroupKFold` split (`6,409` train / `1,592` validation / `2,014` test) grouped by `lesion_id`, with programmatic disjointness assertions preventing patient/lesion leakage.
* **Clinically Grounded Evaluation Metrics:** Because benign melanocytic nevi (`nv`) account for `66.9%` of the dataset (a naive majority classifier reaches `67.68%` accuracy), models are selected and compared using **Balanced Accuracy**, **Macro F1**, **Melanoma (`mel`) Recall**, and **One-vs-Rest Macro AUC**.
* **4-Flip Test-Time Augmentation (TTA) & Statistical Rigor:** All models are evaluated both in single-pass mode and with 4-flip TTA (identity, horizontal flip, vertical flip, and combined flip). A **2,000-resample paired bootstrap test** quantifies whether observed performance gaps exceed test-set sampling noise.
* **Transparent Engineering & Fairness Audit:** Full documentation of recipe differences across iterations, per-class confusion patterns, model footprint trade-offs (`40.93 MB` to `310.63 MB`), and methodological limitations is provided in [`reports/model_comparison_report.md`](reports/model_comparison_report.md).

---

## Key Results Summary (2,014-Image Test Set, Seed 42)

### 4-Flip Test-Time Augmentation (TTA)

| Model | Accuracy | Balanced Acc | Macro F1 | Macro AUC | Melanoma Recall | Params (M) | Weights Size (MB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **EfficientNetB0** | 0.7706 | 0.5564 | 0.5546 | 0.9353 | 0.3874 | **4.06** | **40.93** |
| **EfficientNetV2S** | 0.7646 | 0.5574 | 0.5414 | 0.9404 | 0.5315 | 20.34 | 169.89 |
| **ResNet50** | 0.7721 | **0.6089** | **0.6116** | **0.9542** | **0.6441** | 23.60 | 245.62 |
| **ConvNeXtTiny** | **0.7800** | 0.5874 | 0.6013 | 0.9106 | 0.5405 | 27.83 | 310.63 |

### Single Forward Pass (No TTA)

| Model | Accuracy | Balanced Acc | Macro F1 | Melanoma Recall | Training Time (s) | Inference (ms/img) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **EfficientNetB0** | 0.7666 | 0.5432 | 0.5435 | 0.3829 | **822** | **8.46** |
| **EfficientNetV2S** | 0.7587 | 0.5569 | 0.5421 | 0.5270 | 2,220 | 17.93 |
| **ResNet50** | 0.7617 | **0.6213** | **0.6067** | **0.6351** | 2,891 | — |
| **ConvNeXtTiny** | **0.7741** | 0.5788 | 0.5910 | 0.5360 | 10,852 | — |

### Main Takeaways

* **Best Overall & Clinical Sensitivity (`ResNet50`):** Leads in Macro F1 (`0.6116` TTA), Balanced Accuracy (`0.6213` single-pass / `0.6089` TTA), Macro AUC (`0.9542`), and Melanoma Recall (`0.6441` TTA—catching 143 of 222 melanomas vs. 86 for EfficientNetB0).
* **Best Lightweight / Edge Deployment Pick (`EfficientNetB0`):** At `4.06M` parameters (`40.93 MB` weights file) and `8.46 ms/img` on a Tesla T4, it trains `3.5x` faster than ResNet50 and `13.2x` faster than ConvNeXtTiny, making it ideal when memory or latency is constrained.
* **Statistical Significance (`ResNet50` vs. `ConvNeXtTiny`):** A paired bootstrap (`2,000` resamples) on TTA predictions yields `+0.0104` Macro F1 (`95% CI: [-0.0343, +0.0533]`) and `+0.0215` Balanced Accuracy (`95% CI: [-0.0236, +0.0673]`). Because both intervals span zero, ConvNeXtTiny's raw accuracy edge (`0.7800` vs. `0.7721`) and ResNet50's macro lead remain within test-set sampling noise.

---

## Error Analysis & Confusion Matrices

![Normalized Confusion Matrices (4-Flip TTA)](reports/assets/all_confusion_matrices.png)

* **Melanoma (`mel`) Confusion:** Across all four backbones, missed melanomas are predominantly misclassified as benign nevi (`nv`, `21%–36%`) or benign keratosis-like lesions (`bkl`, `13%–20%`).
* **Minority Class Instability:** Dermatofibroma (`df`, `22` test images) and actinic keratoses (`akiec`, `68` test images) exhibit high variance across pipelines, with `bkl` acting as the most frequent false-positive sink for minority classes.

For the full per-class breakdown, fairness audit, and methodological limitations, read [`reports/model_comparison_report.md`](reports/model_comparison_report.md).

---

## Repository Structure

```text
ham10000-skin-lesion-classification/
├── README.md                                  # Project overview, methodology, results summary, and quick start
├── requirements.txt                           # Python dependencies
├── .gitignore                                 # Excludes raw data, .h5 weights, .npy arrays, and cache files
├── src/                                       # Clean, modular Python codebase
│   ├── __init__.py
│   ├── config.py                              # Global constants, class labels, and per-model training recipes
│   ├── data.py                                # Metadata loading, StratifiedGroupKFold split, leakage checks, tf.data pipelines
│   ├── models.py                              # Backbone builders (EfficientNetB0/V2S, ResNet50, ConvNeXtTiny) & augmentations
│   ├── train.py                               # Two-phase training CLI (head warm-up + backbone fine-tuning)
│   └── evaluate.py                            # Single-pass & 4-flip TTA evaluation, confusion matrices, and paired bootstrap
├── notebooks/                                 # Interactive evaluation & original Kaggle training logs
│   ├── full-comparison.ipynb                  # Confusion matrix generation, weight size audit, and paired bootstrap
│   └── kaggle_experiments/                    # Original Kaggle training notebooks with preserved training logs & curves
│       ├── resnet50.ipynb
│       ├── convnexttiny.ipynb
│       └── skin-disease-classification.ipynb
└── reports/                                   # Technical analysis & visual assets
    ├── model_comparison_report.md             # Complete comparative report, fairness audit, and limitations
    └── assets/
        └── all_confusion_matrices.png         # 4-flip TTA normalized confusion matrices across all four models
```

---

## Quick Start

### 1. Installation

```bash
git clone https://github.com/mahmoudelkholy72/ham10000-skin-lesion-classification.git
cd ham10000-skin-lesion-classification
pip install -r requirements.txt
```

### 2. Dataset Setup

Download the **HAM10000** dataset (`HAM10000_metadata.csv`, `HAM10000_images_part_1/`, and `HAM10000_images_part_2/`) from [Kaggle](https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000) and place it inside a `data/` directory:

```text
data/
├── HAM10000_metadata.csv
├── HAM10000_images_part_1/
└── HAM10000_images_part_2/
```

### 3. Train a Model

Run two-phase training (frozen head warm-up followed by partial backbone fine-tuning) for any supported architecture:

```bash
python -m src.train --model resnet50 --data_dir data --output_dir outputs
```

Supported `--model` options: `efficientnetb0`, `efficientnetv2s`, `resnet50`, `convnexttiny`.

### 4. Evaluate & Run Paired Bootstrap

Evaluate a trained model with 4-flip TTA:

```bash
python -m src.evaluate --model resnet50 --data_dir data --output_dir outputs --tta
```

Generate the combined confusion matrix figure and run the paired bootstrap comparison across saved TTA predictions:

```bash
python -m src.evaluate --output_dir outputs --bootstrap
```

---

## Pretrained Weights & Artifacts

Large binary files (`.weights.h5` ranging from `40.93 MB` to `310.63 MB` and `.npy` probability arrays) are excluded from Git tracking via `.gitignore`. You can host or download trained checkpoints via **GitHub Releases** or the original **Kaggle Notebooks** and place them in `outputs/weights/` and `outputs/probs/` to reproduce [`notebooks/full-comparison.ipynb`](notebooks/full-comparison.ipynb) directly.
