# HAM10000 skin lesion classification: EfficientNetB0, EfficientNetV2S, ResNet50, ConvNeXtTiny

## 1. Executive summary

- Recommendation: ResNet50. It has the highest macro F1 (0.6067), balanced accuracy (0.6213) and melanoma recall (0.6351) on the 2,014-image test set.
- EfficientNetB0 is the pick when size or speed rules (4.06 M parameters, 8.46 ms/img), at a cost of 0.063 macro F1 and 0.252 melanoma recall against ResNet50.
- The ranking is provisional: each model used its own training recipe, there is one seed, the test set was reused across iterations, and the accuracy spread (0.0154) is within noise.
- Scope: this is an iterative model exploration that compares the best-performing training pipelines found for each backbone on HAM10000. It does not show that one architecture is inherently better than another.
- New in this update (evaluation notebook, 4-flip TTA probabilities): weights files range from 40.93 MB (EfficientNetB0) to 310.63 MB (ConvNeXtTiny). A paired bootstrap of ResNet50 minus ConvNeXtTiny gives macro F1 +0.0104 (95% CI -0.0343 to +0.0533) and balanced accuracy +0.0215 (95% CI -0.0236 to +0.0673). Both intervals include 0, so ResNet50's lead over ConvNeXtTiny is not statistically significant on this test set.

## 2. Goal and context

The task and report-language fields in the brief were blank. The task below is read from the notebooks, and the report is in English.

- Task: 7-class dermoscopic lesion classification on HAM10000 (Kaggle, kmader). 10,015 images, 600x450 px, resized to 240x320. Classes: akiec, bcc, bkl, df, mel, nv, vasc. nv is 66.9% of the data.
- Inputs: 3 training notebooks, 4 models. EfficientNetB0 and EfficientNetV2S are trained in one notebook (`skin-disease-classification.ipynb`), ResNet50 and ConvNeXtTiny each have their own. A fourth, evaluation-only notebook (`full-comparison.ipynb`) reloads the saved weights files and the saved 4-flip TTA test probabilities of all four models. It reports weights file sizes, normalized confusion matrices and a ResNet50 vs ConvNeXtTiny paired bootstrap.
- What is compared: each model is the best pipeline reached for its backbone (backbone plus loss, augmentation, learning rates, schedule, regularization and precision), reached through iterative exploration with unequal tuning effort. The comparison is between four pipelines on one dataset. It is not a controlled test of the four architectures.
- Method in all four: ImageNet-pretrained backbone, global average pooling, dropout 0.5, dense softmax with 7 outputs, two phases (head only, then partial fine-tuning), AdamW, TensorFlow/Keras.
- Metrics the notebooks optimize for: macro F1, balanced accuracy (equal to macro recall), melanoma recall.
- Reference point: always predicting nv gives accuracy 0.6768 on the test set (1363/2014).

## 3. Methodology and fairness audit

### 3.1 What is identical

| Item | Evidence |
|---|---|
| Dataset | Same Kaggle path, 10,015 images, 0 missing paths in all three notebooks |
| Split | `StratifiedGroupKFold(5, shuffle, random_state=42)` on `lesion_id`, applied twice (test, then val) |
| Split sizes | train 6409, val 1592, test 2014, with identical per-class counts in all three notebooks |
| Leakage check | `lesion_id` sets of train, val and test asserted disjoint in all three notebooks |
| Seed, input size, batch | seed 42, 240x320, batch 32 |
| Early-stopping monitor | `val_bal_acc` (max) with `restore_best_weights=True` |
| Head, optimizer, dropout | 10 head epochs, AdamW, dropout 0.5 |
| Test-time augmentation | Same four flips (none, horizontal, vertical, both), probabilities averaged |

### 3.2 Inconsistencies

| Item | EfficientNetB0 / V2S | ResNet50 | ConvNeXtTiny |
|---|---|---|---|
| Loss | Cross-entropy, sqrt-balanced sample weights | Same | Categorical focal (gamma 2, alpha = normalized sqrt weights), label smoothing 0.05, no sample weights |
| Augmentation | flip, rotation 0.25, zoom 0.15, translation 0.10, contrast 0.10 | Same, no contrast | flip, rotation 0.25, zoom 0.15, translation 0.05, brightness 0.15, contrast 0.15 |
| Preprocessing | Built-in, expects 0-255 | `resnet50.preprocess_input` | Built-in, expects 0-255 |
| LR head / fine-tune | 5e-4 / 2e-5 | 1e-4 / 5e-6 | 1e-3 / 1e-5 peak |
| Fine-tune LR schedule | ReduceLROnPlateau (x0.3, patience 2) | Same | 3-epoch warmup, cosine decay, no plateau rule |
| Weight decay | 1e-4 | 1e-4 | 5e-2 |
| Layers fine-tuned | Last 35% (84 of 238 / 180 of 513, derived from the code) | Last 80 of 175 | Last 90 of 133 |
| BatchNorm | Frozen | Trainable flag on, but base called with `training=False` | None (LayerNorm) |
| Max fine-tune epochs | 40 | 40 | 35 |
| Early-stopping patience | 6 | 5 | 4 (head), 8 (fine-tune) |
| Numeric precision | float32 | float32 | mixed_float16 |
| Tuning history in code | One configuration | Tag `bnunfreeze80` | Tag `v2`, comment "identical to previous runs" |
| Hardware printed | Tesla T4 | not printed | not printed |
| Per-class report basis | Single pass | With TTA | With TTA |
| Inference time | Measured | not reported | not reported |
| Confusion matrix (training notebooks) | Plotted (single pass) | not reported | not reported |

Verdict. Data, split and evaluation protocol are shared. The training recipes differ on more than ten settings, so this compares four complete recipes. A gap between two models cannot be assigned to architecture alone. The loss difference also makes `val_loss` incomparable: ConvNeXtTiny ends near 0.31 under focal loss, ResNet50 near 0.65 under cross-entropy.

Unequal tuning effort favors ResNet50 and ConvNeXtTiny, which show iteration history. The EfficientNet pair shows one configuration.

The evaluation notebook closes two of the gaps in the table: it computes TTA confusion matrices and weights file sizes for all four models on one common basis. Inference time, hardware and the recipe differences remain as listed.

### 3.3 Suspicious results and flags

- Test set used for selection. Cell 57 of the EfficientNet notebook picks the "best model" by ranking test-set macro F1, balanced accuracy and melanoma recall. The per-model weights are still chosen on validation, so the per-model numbers are unaffected.
- Test set reused across iterations. The tags `v2` and `bnunfreeze80` and the comment that the test set "stays identical to previous runs" indicate earlier runs scored on the same 2,014 images. Any setting chosen from those scores makes ResNet50 and ConvNeXtTiny optimistic. The size of the bias is not measurable from the notebooks.
- The evaluation notebook reuses the same 2,014-image test set. Its confusion matrices and bootstrap inherit the test-set reuse described above.
- ConvNeXtTiny validation-to-test drop. Best validation balanced accuracy is 0.6356 (fine-tune epoch 29), the last epoch is 0.6255, and test is 0.5788 (drop of 0.0568 or 0.0467). ResNet50 moves +0.0028, EfficientNetB0 -0.0221, EfficientNetV2S -0.0173.
- ConvNeXtTiny weights evaluated. Fine-tuning ran all 35 epochs without early stopping. Whether epoch 29 or epoch 35 weights were tested depends on Keras behavior the notebook does not print. Not verified.
- No data leakage and no implausible scores. The highest accuracy is 0.7800, and the lesion-level disjointness assertions pass.
- ConvNeXtTiny macro AUC (0.9106, TTA) is the lowest of the four while its accuracy is the highest. The cause is not tested.

## 4. Main comparison

All values are on the 2,014-image test set from a single forward pass (no TTA), seed 42. Bold is the best reported value in the column (lower is better for time, inference and parameters). Macro recall equals balanced accuracy, and the classification-report macro recall matches it in every notebook.

| Model | Accuracy | Macro F1 | Macro precision | Macro recall | Training time (s) | Inference time (ms/img) | Parameters (M) | Weights file (MB) |
|---|---|---|---|---|---|---|---|---|
| EfficientNetB0 | 0.7666 | 0.5435 | **0.562** | 0.5432 | **822** | **8.46** | **4.06** | **40.93** |
| EfficientNetV2S | 0.7587 | 0.5421 | 0.557 | 0.5569 | 2,220 | 17.93 | 20.34 | 169.89 |
| ResNet50 | 0.7617 | **0.6067** | not reported | **0.6213** | 2,891 | not reported | 23.60 | 245.62 |
| ConvNeXtTiny | **0.7741** | 0.5910 | not reported | 0.5788 | 10,852 | not reported | 27.83 | 310.63 |

Notes on the table:
- Macro precision is reported for the EfficientNet pair only in the single-pass setting. Bold there compares two values.
- Training time is the sum of Keras per-epoch times over head and fine-tuning (B0 20 epochs, V2S 27, ResNet50 30, ConvNeXtTiny 45). It excludes the per-epoch validation callback. Hardware is printed only for the EfficientNet runs, and ConvNeXtTiny used mixed precision.
- Inference time was measured once, on one test batch of 32 (warm-up plus 5 repeats, Tesla T4), for the EfficientNet pair only.
- Parameters are `model.count_params()` of the full model, frozen layers included. Weights file size is `os.path.getsize` of the saved `.weights.h5` file divided by 1024 x 1024, measured in the evaluation notebook.

Weights file size, from the evaluation notebook:

| Model | Weights file (MB) | Parameters (M) | File size relative to EfficientNetB0 |
|---|---|---|---|
| EfficientNetB0 | 40.93 | 4.06 | 1.00x |
| EfficientNetV2S | 169.89 | 20.34 | 4.15x |
| ResNet50 | 245.62 | 23.60 | 6.00x |
| ConvNeXtTiny | 310.63 | 27.83 | 7.59x |

The size ranking matches the parameter ranking. EfficientNetB0 is the lightest to store and ship, and ConvNeXtTiny is the heaviest (1.26x ResNet50). The ratios are computed from the reported values. File size does not scale exactly with parameter count (about 10 MB per million parameters for B0, 8.4 for V2S, 10.4 for ResNet50, 11.2 for ConvNeXtTiny), and the notebook does not say why, so treat the file size as the size of these saved files, not as a deployment footprint. It says nothing about speed, because inference time was measured only for the EfficientNet pair.

With 4-flip test-time augmentation (the only basis on which every model has AUC and melanoma numbers):

| Model | Accuracy | Macro F1 | Macro precision | Macro recall | Macro AUC | Melanoma recall |
|---|---|---|---|---|---|---|
| EfficientNetB0 | 0.7706 | 0.5546 | not reported | 0.5564 | 0.9353 | 0.3874 |
| EfficientNetV2S | 0.7646 | 0.5414 | not reported | 0.5574 | 0.9404 | 0.5315 |
| ResNet50 | 0.7721 | **0.6116** | **0.652** | **0.6089** | **0.9542** | **0.6441** |
| ConvNeXtTiny | **0.7800** | 0.6013 | 0.649 | 0.5874 | 0.9106 | 0.5405 |

The EfficientNetB0 + EfficientNetV2S probability-average ensemble with TTA scores accuracy 0.7830, balanced accuracy 0.5711, macro F1 0.5642, melanoma recall 0.4730, AUC 0.9450. It beats each member and stays below ResNet50 alone on macro F1 and balanced accuracy.

## 5. Per-model notes

### EfficientNetB0

4,058,538 parameters, 238 base layers, last 84 fine-tuned with BatchNorm frozen. It is the smallest, fastest and cheapest to train (822 s). It has the best nv F1 (0.900) and vasc F1 (0.781), and the best bcc recall (0.700). It has the weakest melanoma recall (0.3829, about 137 of 222 melanomas missed, derived from recall x support), and df F1 is 0.238.

Training: validation balanced accuracy peaked at fine-tune epoch 4 (0.5653), dipped to 0.5259 at epoch 5, and early stopping ended at epoch 10. Train and validation loss ended equal (0.5606 and 0.5584), so it shows no overfitting and may be under-trained.

### EfficientNetV2S

20,340,327 parameters, 513 base layers, last 180 fine-tuned with BatchNorm frozen. Melanoma recall is 0.5270 (105 of 222 missed, as printed in the notebook) against 0.3829 for B0. It costs 2.12x the inference time of B0 (17.93 vs 8.46 ms/img) and 5.0x the parameters. It has the lowest macro F1 (0.5421) and the worst df result of the four (F1 0.160, precision 0.113).

Training: it overfits. Validation loss rose from 0.6548 (fine-tune epoch 3) to 0.7239 (epoch 10) while train loss fell from 0.7133 to 0.3665 by epoch 17. Validation balanced accuracy oscillated between 0.5168 and 0.5742, with the best at epoch 11 and early stopping at epoch 17.

### ResNet50

23,602,055 parameters, 175 base layers, last 80 fine-tuned, BatchNorm flags trainable but run in inference mode. It has the best macro F1, balanced accuracy, melanoma recall and AUC (0.9542 with TTA). Validation and test agree (0.6185 vs 0.6213). Weak spots: akiec recall 0.338 (TTA), nv recall 0.842 (lowest of the four, TTA), bkl precision 0.463. Inference time is not reported.

Training: the head phase ended at validation balanced accuracy 0.365, and fine-tuning lifted it to 0.5877 by epoch 5 and 0.6185 at epoch 15. Early stopping hit at epoch 20. Validation loss sat between 0.63 and 0.66 from epoch 7 while train loss fell from 0.6471 to 0.4021, a moderate train/validation gap.

### ConvNeXtTiny

27,825,511 parameters, 133 base layers, last 90 fine-tuned, focal loss, mixed precision. It has the best accuracy (0.7741; 0.7800 with TTA), the best akiec F1 (0.514) and bcc F1 (0.685) in the per-class reports. It is the heaviest (27.83 M) and the slowest to train: 10,852 s, which is 13.2x B0 and 3.75x ResNet50. Fine-tune epochs took 272 s against 103 s for ResNet50 on the same 201 steps per epoch. df recall is 0.227 (5 of 22 images).

Training: smooth under the cosine schedule, never early-stopped. Validation balanced accuracy plateaued at 0.62 to 0.636 from epoch 23, and train accuracy (0.8689) exceeded validation (0.7852) at the end. The focal loss values are not comparable with the other models.

## 6. Error analysis

Per-class recall / F1 on the test set. EfficientNet columns are single-pass. ResNet50 and ConvNeXtTiny columns are with TTA, the only per-class output their notebooks print. TTA moves macro F1 by up to 0.011, so differences smaller than that between the first two and last two columns should not be read.

| Class (test images) | EfficientNetB0 | EfficientNetV2S | ResNet50 (TTA) | ConvNeXtTiny (TTA) |
|---|---|---|---|---|
| akiec (68) | 0.294 / 0.370 | 0.324 / 0.427 | 0.338 / 0.451 | 0.397 / 0.514 |
| bcc (100) | 0.700 / 0.579 | 0.620 / 0.564 | 0.610 / 0.656 | 0.630 / 0.685 |
| bkl (205) | 0.566 / 0.502 | 0.620 / 0.529 | 0.727 / 0.565 | 0.746 / 0.570 |
| df (22) | 0.227 / 0.238 | 0.273 / 0.160 | 0.455 / 0.417 | 0.227 / 0.294 |
| mel (222) | 0.383 / 0.435 | 0.527 / 0.502 | 0.644 / 0.545 | 0.541 / 0.513 |
| nv (1363) | 0.897 / 0.900 | 0.859 / 0.894 | 0.842 / 0.888 | 0.865 / 0.895 |
| vasc (34) | 0.735 / 0.781 | 0.676 / 0.719 | 0.647 / 0.759 | 0.706 / 0.738 |

Two sets of confusion matrices now exist. The training notebook plotted row-normalized single-pass matrices for the EfficientNet pair. The evaluation notebook plots row-normalized matrices for all four models from the 4-flip TTA probabilities (section 6.1). The first group of observations below comes from the single-pass EfficientNet matrices and is kept unchanged. Section 6.1 adds the TTA view.

- akiec is mostly confused with bcc and bkl. B0 sends 0.26 to bcc and 0.34 to bkl, V2S sends 0.22 and 0.25. akiec recall stays at 0.29 to 0.40 for all four models.
- Melanoma is lost to nv and bkl. B0 sends 0.37 of mel to nv and 0.18 to bkl. V2S sends 0.23 and 0.18. The V2S gain over B0 comes from the nv column.
- bkl has precision of 0.451 to 0.463 in all four models, so about half of the images predicted bkl are something else. V2S sends 0.16 of bkl to mel and 0.10 to nv.
- df is the hardest class (22 test images). B0 and V2S spread it over bcc, bkl and nv (0.23 to 0.32 each). One image changes df recall by 0.045.
- nv and vasc are easy: nv F1 is 0.888 to 0.900 and vasc F1 0.719 to 0.781. The models with higher minority-class recall give up some nv recall (ResNet50 0.842 vs B0 0.897).
- Melanoma precision stays between 0.472 and 0.503 while recall ranges from 0.383 to 0.644 (ResNet50 and ConvNeXtTiny precision with TTA). ResNet50 finds more melanomas at similar precision.

Missed melanomas out of 222 (single pass, derived as 222 minus recall x 222; V2S is printed in the notebook): B0 137, V2S 105, ResNet50 81, ConvNeXtTiny 103.

### 6.1 Normalized confusion matrices, all four models (4-flip TTA)

Each row is a true class and sums to about 1 (rounded to two decimals). Each cell is the share of that class predicted as the column class. The diagonal is per-class recall. Values are transcribed from the figure saved by the evaluation notebook (`assets/all_confusion_matrices.png`) and match the TTA recall values in section 6 within rounding. Prediction is the argmax of the TTA-averaged probabilities.

EfficientNetB0 (TTA)

| True \ Pred | akiec | bcc | bkl | df | mel | nv | vasc |
|---|---|---|---|---|---|---|---|
| akiec | 0.35 | 0.24 | 0.31 | 0.07 | 0.01 | 0.01 | 0.00 |
| bcc | 0.01 | 0.72 | 0.11 | 0.04 | 0.04 | 0.07 | 0.01 |
| bkl | 0.05 | 0.11 | 0.58 | 0.00 | 0.11 | 0.15 | 0.00 |
| df | 0.00 | 0.27 | 0.27 | 0.23 | 0.00 | 0.23 | 0.00 |
| mel | 0.02 | 0.03 | 0.20 | 0.01 | 0.39 | 0.36 | 0.00 |
| nv | 0.00 | 0.01 | 0.04 | 0.00 | 0.04 | 0.90 | 0.00 |
| vasc | 0.00 | 0.09 | 0.00 | 0.00 | 0.12 | 0.06 | 0.74 |

EfficientNetV2S (TTA)

| True \ Pred | akiec | bcc | bkl | df | mel | nv | vasc |
|---|---|---|---|---|---|---|---|
| akiec | 0.26 | 0.24 | 0.22 | 0.13 | 0.10 | 0.04 | 0.00 |
| bcc | 0.02 | 0.60 | 0.11 | 0.15 | 0.06 | 0.05 | 0.01 |
| bkl | 0.01 | 0.08 | 0.62 | 0.01 | 0.18 | 0.09 | 0.00 |
| df | 0.00 | 0.18 | 0.18 | 0.36 | 0.05 | 0.23 | 0.00 |
| mel | 0.02 | 0.01 | 0.19 | 0.03 | 0.53 | 0.21 | 0.00 |
| nv | 0.00 | 0.01 | 0.05 | 0.01 | 0.06 | 0.87 | 0.00 |
| vasc | 0.00 | 0.12 | 0.00 | 0.00 | 0.12 | 0.12 | 0.65 |

ResNet50 (TTA)

| True \ Pred | akiec | bcc | bkl | df | mel | nv | vasc |
|---|---|---|---|---|---|---|---|
| akiec | 0.34 | 0.10 | 0.43 | 0.06 | 0.07 | 0.00 | 0.00 |
| bcc | 0.03 | 0.61 | 0.20 | 0.04 | 0.08 | 0.04 | 0.00 |
| bkl | 0.03 | 0.03 | 0.73 | 0.02 | 0.12 | 0.07 | 0.00 |
| df | 0.00 | 0.05 | 0.27 | 0.45 | 0.23 | 0.00 | 0.00 |
| mel | 0.00 | 0.00 | 0.13 | 0.01 | 0.64 | 0.22 | 0.00 |
| nv | 0.00 | 0.01 | 0.06 | 0.00 | 0.08 | 0.84 | 0.00 |
| vasc | 0.00 | 0.03 | 0.03 | 0.00 | 0.12 | 0.18 | 0.65 |

ConvNeXtTiny (TTA)

| True \ Pred | akiec | bcc | bkl | df | mel | nv | vasc |
|---|---|---|---|---|---|---|---|
| akiec | 0.40 | 0.07 | 0.43 | 0.06 | 0.04 | 0.00 | 0.00 |
| bcc | 0.02 | 0.63 | 0.16 | 0.02 | 0.09 | 0.08 | 0.00 |
| bkl | 0.02 | 0.03 | 0.75 | 0.00 | 0.08 | 0.11 | 0.00 |
| df | 0.05 | 0.05 | 0.50 | 0.23 | 0.00 | 0.18 | 0.00 |
| mel | 0.01 | 0.01 | 0.19 | 0.00 | 0.54 | 0.25 | 0.00 |
| nv | 0.00 | 0.00 | 0.06 | 0.00 | 0.07 | 0.87 | 0.01 |
| vasc | 0.00 | 0.03 | 0.03 | 0.00 | 0.15 | 0.09 | 0.71 |

What the matrices show:

- Melanoma is mostly lost to nv and bkl in every model. mel to nv is 0.36 (B0), 0.21 (V2S), 0.22 (ResNet50) and 0.25 (ConvNeXtTiny). mel to bkl is 0.20, 0.19, 0.13 and 0.19. ResNet50's higher melanoma recall (0.64) comes mainly from fewer melanomas sent to bkl, and from fewer sent to nv than B0 and ConvNeXtTiny.
- akiec goes to different places depending on the model. ResNet50 and ConvNeXtTiny send 0.43 of akiec to bkl and only 0.10 and 0.07 to bcc. The EfficientNet pair spreads it across bcc (0.24 for both) and bkl (0.31 and 0.22). No model gets akiec recall above 0.40.
- df is the least stable class (22 test images, so one image is 0.045). ConvNeXtTiny sends half of df to bkl (0.50) and keeps 0.23. ResNet50 keeps 0.45 and sends 0.27 to bkl and 0.23 to mel. Differences between models in this row are a few images.
- The nv row is the mirror of the minority-class gains. nv recall is 0.90 (B0), 0.87 (V2S), 0.84 (ResNet50) and 0.87 (ConvNeXtTiny). The models that recover more minority-class cases give up some nv recall. nv misclassified as mel stays between 0.04 and 0.08 in all four models.
- bkl is the most common false-positive destination for minority classes (akiec, bcc, df, mel), which matches its low precision in section 5.
- vasc (34 test images) is stable across models (0.65 to 0.74 recall), with errors going mostly to mel and nv.
- These matrices describe where each pipeline's errors fall. They do not show that one architecture is inherently better at a class, because the recipes differ (section 3.2).

## 7. Which differences matter

Normal-approximation checks use test size 2,014 and the reported values. They treat models as independent samples, which is conservative because the same images are scored. Section 7.1 adds a paired bootstrap, which uses the saved TTA predictions, for ResNet50 vs ConvNeXtTiny only. No other pair was bootstrapped.

- Accuracy is within noise. The four single-pass values span 0.7587 to 0.7741, which is 31 images. The 95% half-width is about 0.018 at 0.77. Accuracy is also driven by nv, which is 67.7% of the test set, with F1 between 0.888 and 0.900.
- ResNet50 over both EfficientNets on macro metrics looks real but is unquantified. The lead is 0.063 to 0.065 in macro F1 and 0.064 to 0.078 in balanced accuracy. One df image moves macro recall by only 0.0065. No confidence interval exists.
- ResNet50 versus ConvNeXtTiny is not resolved. The single-pass gaps are 0.0157 in macro F1 and 0.0425 in balanced accuracy, and ConvNeXtTiny's own validation-to-test drop is 0.047 to 0.057. The paired bootstrap (section 7.1) confirms this: both 95% intervals on the TTA gaps include 0.
- EfficientNetB0 versus V2S on macro F1 is a tie (0.5435 vs 0.5421). V2S melanoma recall is higher by 0.144 (z about 3.1), at 2.12x the inference time.
- Melanoma recall, ResNet50 versus others: B0 gap 0.252 (z about 5.5), V2S gap 0.108 (z about 2.3), ConvNeXtTiny gap 0.099 (z about 2.1). The last two are borderline.
- TTA shifts accuracy by +0.004 to +0.010, balanced accuracy by -0.012 to +0.013 and macro F1 by -0.001 to +0.011. The macro F1 order (ResNet50, ConvNeXtTiny, B0, V2S) is the same with and without TTA.
- Melanoma recall at the default argmax mixes ranking quality with probability calibration. The EfficientNet ensemble reaches melanoma recall 0.928 at precision 0.23 with a validation-tuned threshold of 0.078, and its melanoma AUC is 0.887. Melanoma AUC is not reported for the individual models.

### 7.1 Paired bootstrap: ResNet50 minus ConvNeXtTiny

Method (evaluation notebook): 2,000 bootstrap resamples of the 2,014 test images with replacement, seed 42. In each resample both models are scored on the same images using the argmax of their TTA probabilities, and the metric difference (ResNet50 minus ConvNeXtTiny) is stored. The 95% CI is the 2.5th to 97.5th percentile of those differences. A difference is called significant only if the CI excludes 0.

| Metric (TTA) | Point values (ResNet50 / ConvNeXtTiny) | Mean difference | 95% CI | Significant? |
|---|---|---|---|---|
| Macro F1 | 0.6116 / 0.6013 | +0.0104 | [-0.0343, +0.0533] | No |
| Balanced accuracy | 0.6089 / 0.5874 | +0.0215 | [-0.0236, +0.0673] | No |

What this means:

- ResNet50 is ahead on both metrics as a point estimate, but the test set cannot separate the two pipelines. Each interval is about 0.09 wide and spans 0, so a true gap of zero, or a small gap in ConvNeXtTiny's favor, is consistent with the data.
- "Not significant" is not evidence that the two are equal. It means this single test set is too small, especially for df (22), vasc (34) and akiec (68), to resolve gaps under roughly 0.05 on these macro metrics.
- The interval reflects only resampling of the test images. It does not include seed variance, the effect of the unequal tuning, or the test-set reuse, all of which would widen real uncertainty.
- The notebook computes a bootstrap p-value in code but does not print it, so none is reported here. Two metrics were tested with no multiple-comparison correction.
- The earlier recommendation of ResNet50 rests on its higher melanoma recall and its consistent point-estimate lead, not on a significant macro F1 or balanced accuracy gap over ConvNeXtTiny. Melanoma recall was not bootstrapped.

## 8. Scenario-based recommendation

| Priority | Pick | Evidence |
|---|---|---|
| Raw accuracy | ConvNeXtTiny | 0.7741 (0.7800 TTA), but the lead over the others is at most 0.0154 and within noise |
| Class-balanced performance, melanoma sensitivity | ResNet50 | Macro F1 0.6067, balanced accuracy 0.6213, melanoma recall 0.6351, AUC 0.9542 (TTA) |
| Speed or size | EfficientNetB0 | 4.06 M parameters, 40.93 MB weights file, 8.46 ms/img, 822 s training. Costs 0.063 macro F1 and 0.252 melanoma recall against ResNet50 |
| Balanced between quality and cost | ResNet50 | 23.60 M parameters, 245.62 MB weights file and 2,891 s training. ConvNeXtTiny needs 3.75x the training time and a 310.63 MB file, and the paired bootstrap shows no significant gain |

These picks describe the best pipelines found for each backbone, not a ranking of the architectures themselves. A different recipe for any backbone could change them.

EfficientNetV2S is not the best choice under any priority here. B0 matches its macro F1 at less than half the inference time, and ResNet50 beats it on melanoma recall. The speed row rests on the B0 vs V2S timing and on parameter counts, because inference time for ResNet50 and ConvNeXtTiny was not measured.

## 9. Limitations

- One seed (42) and one split (fold 1 of 5 as test). No seed-to-seed variance. The only confidence intervals are the bootstrap intervals for ResNet50 vs ConvNeXtTiny (section 7.1), which cover test-image sampling only.
- Recipes differ per model (section 3.2), tuning effort is unequal, and the test set was reused across iterations.
- Validation sets are small for minority classes (df 14, vasc 35, akiec 51 images), so early stopping and checkpoint choice on `val_bal_acc` are noisy.
- Test minority classes are small (df 22, vasc 34, akiec 68). Per-class numbers move by several points per handful of images.
- Inference time covers two of four models and hardware is unknown for two runs. Weights file size is now measured for all four, but it is the size of the saved `.weights.h5` file, not a deployment footprint, and its relation to parameter count is unexplained.
- Training time is not comparable across notebooks (unknown hardware, mixed precision in one).
- Per-class and AUC outputs mix single-pass and TTA bases. Confusion matrices exist for all four models on a TTA basis and for the EfficientNet pair on a single-pass basis.
- The paired bootstrap covers one pair and two metrics, uses TTA argmax predictions, and is run on the reused test set. Other pairs (including ResNet50 vs the EfficientNets) and melanoma recall were not bootstrapped.
- One dataset, one resolution (240x320), flip-only TTA, no calibration analysis, no external validation.
- Whether best-epoch weights were restored for ConvNeXtTiny is not verified.

## 10. Rerun or extend the comparison

1. Copy the data-loading and split cells unchanged (`StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)`, run twice). Check that the counts are 6409 / 1592 / 2014 and that the leakage assertions pass.
2. Fix one shared recipe for every model: loss, augmentation, learning rates and schedule, weight decay, epochs, early-stopping patience, precision. Where a model needs an exception, record it in the table of section 3.2.
3. Evaluate every model with the same function: single pass and 4-flip TTA, with accuracy, macro precision, macro recall, macro F1, OvR macro AUC, melanoma recall and AUC, a classification report and a normalized confusion matrix.
4. Record hardware, wall-clock training time including callbacks, `count_params()`, `os.path.getsize` of the weights file (done for all four models in `full-comparison.ipynb`), and inference ms/img with the same warm-up plus 5 repeats on one batch of 32.
5. Save `test_probs`, `test_tta` and `y_test` for each model. Repeat with seeds other than 42 by changing only `seed`, with the split fixed.
6. Choose settings on validation only. Score the test set once per final configuration.
7. Compare any two models with a paired bootstrap on the saved test probabilities. `full-comparison.ipynb` does this for ResNet50 vs ConvNeXtTiny (section 7.1, 2,000 resamples, seed 42). The same function applies to other pairs and to melanoma recall:

```python
import numpy as np
from sklearn.metrics import f1_score, balanced_accuracy_score

def paired_bootstrap(y, p_a, p_b, metric, n=2000, seed=0):
    """95% CI of metric(A) - metric(B), resampling test images with replacement."""
    rng = np.random.default_rng(seed)
    pa, pb = p_a.argmax(1), p_b.argmax(1)
    diffs = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        diffs.append(metric(y[i], pa[i]) - metric(y[i], pb[i]))
    return np.percentile(diffs, [2.5, 97.5])

macro_f1 = lambda t, p: f1_score(t, p, average='macro')

y = np.load('y_test.npy')                       # saved by the ConvNeXtTiny notebook
a = np.load('test_tta_resnet50_bnunfreeze80_seed42.npy')
b = np.load('test_tta_convnext_v2_seed42.npy')
print(paired_bootstrap(y, a, b, macro_f1))
print(paired_bootstrap(y, a, b, balanced_accuracy_score))
```

An interval that excludes 0 means the difference is unlikely to be resampling noise. The EfficientNet notebook writes its arrays to `/kaggle/working/probs/` as `test_tta_efficientnetb0_seed42.npy` and `test_tta_efficientnetv2s_seed42.npy`. Each Kaggle notebook keeps its outputs in its own `/kaggle/working`, so copy them into one folder before comparing.
