import os
import argparse
from pathlib import Path
from typing import Dict, Tuple, Callable
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    recall_score,
    roc_auc_score,
    classification_report,
    confusion_matrix,
)

from .config import SEED, CLASS_NAMES, MEL_IDX, MODEL_RECIPES
from .data import load_metadata, split_dataset, build_tf_datasets
from .models import build_model

REPO_ROOT = Path(__file__).resolve().parent.parent


def tta_predict(model: tf.keras.Model, ds: tf.data.Dataset) -> np.ndarray:
    """4-flip Test-Time Augmentation (identity, horizontal, vertical, both)."""
    fns = [
        lambda x: x,
        lambda x: tf.image.flip_left_right(x),
        lambda x: tf.image.flip_up_down(x),
        lambda x: tf.image.flip_up_down(tf.image.flip_left_right(x)),
    ]

    def flipped_ds(fn):
        return ds.map(lambda x, y: (fn(x), y), num_parallel_calls=tf.data.AUTOTUNE)

    outs = [model.predict(flipped_ds(fn), verbose=0) for fn in fns]
    return np.mean(outs, axis=0)


def print_metrics(tag: str, y_true: np.ndarray, probs: np.ndarray, mel_idx: int = MEL_IDX) -> None:
    pred = probs.argmax(axis=1)
    acc = accuracy_score(y_true, pred)
    bal = balanced_accuracy_score(y_true, pred)
    macro_f1 = f1_score(y_true, pred, average="macro")
    mel_rec = recall_score(y_true, pred, labels=[mel_idx], average=None)[0]
    auc = roc_auc_score(y_true, probs, multi_class="ovr", average="macro")
    print(
        f"{tag:26s} acc {acc:.4f} | bal {bal:.4f} | "
        f"macroF1 {macro_f1:.4f} | melRecall {mel_rec:.4f} | macroAUC {auc:.4f}"
    )


def paired_bootstrap(
    y_true: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    n_boot: int = 2000,
    seed: int = SEED,
) -> Tuple[float, float, float, float]:
    """Compute 95% confidence interval for metric(A) - metric(B) via paired resampling."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    diffs = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        diffs[i] = metric_fn(y_true[idx], pred_a[idx]) - metric_fn(y_true[idx], pred_b[idx])
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    p_val = float(min(np.mean(diffs <= 0) * 2, 1.0))
    return float(diffs.mean()), float(lo), float(hi), p_val


def plot_confusion_matrices(
    y_true: np.ndarray,
    preds_dict: Dict[str, np.ndarray],
    save_path: str,
) -> None:
    """Plot row-normalized confusion matrices side-by-side."""
    if not preds_dict:
        print("No prediction arrays found; skipping confusion matrix plot.")
        return

    fig, axes = plt.subplots(1, len(preds_dict), figsize=(6 * len(preds_dict), 5))
    if len(preds_dict) == 1:
        axes = [axes]

    for ax, (name, y_pred) in zip(axes, preds_dict.items()):
        cm = confusion_matrix(y_true, y_pred, normalize="true")
        sns.heatmap(
            cm,
            annot=True,
            fmt=".2f",
            cmap="Blues",
            xticklabels=CLASS_NAMES,
            yticklabels=CLASS_NAMES,
            ax=ax,
            cbar=False,
        )
        ax.set_title(f"{name} (TTA)")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"Saved confusion matrix figure to {save_path}")


def evaluate_model(
    model_name: str,
    data_dir: str = "data",
    output_dir: str = "outputs",
    use_tta: bool = True,
    seed: int = SEED,
) -> None:
    recipe = MODEL_RECIPES[model_name.lower()]
    df = load_metadata(data_dir)
    (X_train, y_train), (X_val, y_val), (X_test, y_test), _ = split_dataset(df, seed=seed)
    _, _, test_ds = build_tf_datasets(
        X_train, y_train, X_val, y_val, X_test, y_test, one_hot=False, seed=seed
    )

    model, _ = build_model(recipe.name, dropout=0.5)
    weights_path = os.path.join(output_dir, "weights", f"{recipe.name}_{recipe.tag}.weights.h5")
    if not os.path.exists(weights_path):
        raise FileNotFoundError(f"Weights file not found: {weights_path}")

    model.load_weights(weights_path)
    probs_dir = os.path.join(output_dir, "probs")
    os.makedirs(probs_dir, exist_ok=True)

    test_probs = model.predict(test_ds, verbose=0)
    print_metrics(recipe.name, y_test, test_probs)
    np.save(os.path.join(probs_dir, f"test_probs_{recipe.name}_{recipe.tag}.npy"), test_probs)

    if use_tta:
        test_tta = tta_predict(model, test_ds)
        print_metrics(f"{recipe.name} + TTA", y_test, test_tta)
        np.save(os.path.join(probs_dir, f"test_tta_{recipe.name}_{recipe.tag}.npy"), test_tta)
        print("\nClassification Report (TTA):")
        print(classification_report(y_test, test_tta.argmax(1), target_names=CLASS_NAMES, digits=3))
    else:
        print("\nClassification Report (Single-Pass):")
        print(classification_report(y_test, test_probs.argmax(1), target_names=CLASS_NAMES, digits=3))


def run_bootstrap_comparison(output_dir: str = "outputs", seed: int = SEED) -> None:
    probs_dir = os.path.join(output_dir, "probs")
    y_test_path = os.path.join(probs_dir, "y_test.npy")
    if not os.path.exists(y_test_path):
        raise FileNotFoundError(f"Saved test labels not found at {y_test_path}")

    y_test = np.load(y_test_path)
    preds = {}
    for _, recipe in MODEL_RECIPES.items():
        p_path = os.path.join(probs_dir, f"test_tta_{recipe.name}_{recipe.tag}.npy")
        if os.path.exists(p_path):
            preds[recipe.name] = np.load(p_path).argmax(axis=1)

    if "resnet50" in preds and "convnexttiny" in preds:
        print("\nPaired Bootstrap: ResNet50 minus ConvNeXtTiny (2,000 resamples)")
        for label, fn in [
            ("Macro F1", lambda yt, yp: f1_score(yt, yp, average="macro")),
            ("Balanced Acc", balanced_accuracy_score),
        ]:
            mean_d, lo, hi, p_val = paired_bootstrap(
                y_test, preds["resnet50"], preds["convnexttiny"], fn, n_boot=2000, seed=seed
            )
            sig = "Significant" if (lo > 0 or hi < 0) else "Not significant (within noise)"
            print(f"{label:14s}: diff = {mean_d:+.4f} | 95% CI [{lo:+.4f}, {hi:+.4f}] | p={p_val:.4f} | {sig}")

    if preds:
        fig_path = str(REPO_ROOT / "reports" / "assets" / "all_confusion_matrices.png")
        plot_confusion_matrices(y_test, preds, fig_path)


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate HAM10000 models.")
    parser.add_argument(
        "--model",
        type=str,
        choices=list(MODEL_RECIPES.keys()),
        help="Backbone architecture to evaluate.",
    )
    parser.add_argument("--data_dir", type=str, default="data", help="Path to HAM10000 directory.")
    parser.add_argument("--output_dir", type=str, default="outputs", help="Directory for outputs.")
    parser.add_argument("--tta", action="store_true", help="Run 4-flip Test-Time Augmentation.")
    parser.add_argument(
        "--bootstrap",
        action="store_true",
        help="Run paired bootstrap comparison and generate confusion matrices from saved TTA probs.",
    )
    parser.add_argument("--seed", type=int, default=SEED, help="Random seed (default: 42).")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.bootstrap:
        run_bootstrap_comparison(output_dir=args.output_dir, seed=args.seed)
    elif args.model:
        evaluate_model(
            model_name=args.model,
            data_dir=args.data_dir,
            output_dir=args.output_dir,
            use_tta=args.tta,
            seed=args.seed,
        )
    else:
        raise ValueError("Specify either --model <name> or --bootstrap.")
