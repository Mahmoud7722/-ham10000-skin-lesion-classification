import os
import json
import math
import argparse
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, callbacks
from sklearn.metrics import balanced_accuracy_score, f1_score, recall_score

from .config import SEED, BATCH_SIZE, MEL_IDX, MODEL_RECIPES
from .data import load_metadata, split_dataset, compute_weights, build_tf_datasets
from .models import build_model


class ValMetricsCallback(callbacks.Callback):
    """Compute validation balanced accuracy, macro F1, and melanoma recall per epoch."""

    def __init__(self, val_ds: tf.data.Dataset, y_val: np.ndarray, mel_idx: int = MEL_IDX):
        super().__init__()
        self.val_ds = val_ds
        self.y_val = y_val
        self.mel_idx = mel_idx

    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}
        probs = self.model.predict(self.val_ds, verbose=0)
        preds = probs.argmax(axis=1)
        bal_acc = balanced_accuracy_score(self.y_val, preds)
        macro_f1 = f1_score(self.y_val, preds, average="macro")
        mel_rec = recall_score(self.y_val, preds, labels=[self.mel_idx], average=None)[0]
        logs["val_bal_acc"] = float(bal_acc)
        logs["val_macro_f1"] = float(macro_f1)
        logs["val_mel_recall"] = float(mel_rec)
        print(
            f" - val_bal_acc: {bal_acc:.4f} - val_macro_f1: {macro_f1:.4f} - val_mel_recall: {mel_rec:.4f}"
        )


def train_model(
    model_name: str,
    data_dir: str = "data",
    output_dir: str = "outputs",
    seed: int = SEED,
) -> None:
    recipe = MODEL_RECIPES[model_name.lower()]
    tf.keras.utils.set_random_seed(seed)

    if recipe.use_mixed_precision:
        tf.keras.mixed_precision.set_global_policy("mixed_float16")
    else:
        tf.keras.mixed_precision.set_global_policy("float32")

    df = load_metadata(data_dir)
    (X_train, y_train), (X_val, y_val), (X_test, y_test), _ = split_dataset(df, seed=seed)
    class_weights, focal_alpha = compute_weights(y_train)

    use_focal = recipe.loss_type == "focal"
    train_ds, val_ds, _ = build_tf_datasets(
        X_train,
        y_train,
        X_val,
        y_val,
        X_test,
        y_test,
        one_hot=use_focal,
        class_weights=None if use_focal else class_weights,
        seed=seed,
    )

    def get_loss():
        if use_focal:
            return tf.keras.losses.CategoricalFocalCrossentropy(
                alpha=focal_alpha,
                gamma=2.0,
                label_smoothing=0.05,
            )
        return "sparse_categorical_crossentropy"

    model, base = build_model(recipe.name, dropout=0.5)
    print(f"Built {recipe.name}: {model.count_params():,} params, {len(base.layers)} base layers")

    # Phase 1: Train classification head only
    print("\n--- Phase 1: Training Classification Head ---")
    model.compile(
        optimizer=tf.keras.optimizers.AdamW(
            learning_rate=recipe.lr_head, weight_decay=recipe.weight_decay
        ),
        loss=get_loss(),
        metrics=["accuracy"],
    )

    cb_head = [
        ValMetricsCallback(val_ds, y_val),
        callbacks.EarlyStopping(
            monitor="val_bal_acc",
            mode="max",
            patience=recipe.patience_head,
            restore_best_weights=True,
        ),
        callbacks.ReduceLROnPlateau(
            monitor="val_bal_acc",
            mode="max",
            factor=0.3,
            patience=2,
            min_lr=1e-6,
        ),
    ]

    h1 = model.fit(train_ds, validation_data=val_ds, epochs=recipe.epochs_head, callbacks=cb_head)

    # Phase 2: Partial fine-tuning of top backbone layers
    print("\n--- Phase 2: Fine-Tuning Backbone ---")
    base.trainable = True
    for layer in base.layers[: -recipe.unfreeze_last]:
        layer.trainable = False
    if not recipe.unfreeze_bn:
        for layer in base.layers:
            if isinstance(layer, layers.BatchNormalization):
                layer.trainable = False

    if recipe.name == "convnexttiny":
        steps_per_epoch = math.ceil(len(X_train) / BATCH_SIZE)
        warmup_steps = 3 * steps_per_epoch
        decay_steps = max(1, (recipe.epochs_ft * steps_per_epoch) - warmup_steps)
        ft_lr = tf.keras.optimizers.schedules.CosineDecay(
            initial_learning_rate=1e-6,
            decay_steps=decay_steps,
            warmup_target=recipe.lr_ft,
            warmup_steps=warmup_steps,
            alpha=0.02,
        )
        cb_ft = [
            ValMetricsCallback(val_ds, y_val),
            callbacks.EarlyStopping(
                monitor="val_bal_acc",
                mode="max",
                patience=recipe.patience_ft,
                restore_best_weights=True,
            ),
        ]
    else:
        ft_lr = recipe.lr_ft
        cb_ft = [
            ValMetricsCallback(val_ds, y_val),
            callbacks.EarlyStopping(
                monitor="val_bal_acc",
                mode="max",
                patience=recipe.patience_ft,
                restore_best_weights=True,
            ),
            callbacks.ReduceLROnPlateau(
                monitor="val_bal_acc",
                mode="max",
                factor=0.3,
                patience=2,
                min_lr=1e-7,
            ),
        ]

    model.compile(
        optimizer=tf.keras.optimizers.AdamW(learning_rate=ft_lr, weight_decay=recipe.weight_decay),
        loss=get_loss(),
        metrics=["accuracy"],
    )

    h2 = model.fit(train_ds, validation_data=val_ds, epochs=recipe.epochs_ft, callbacks=cb_ft)

    # Save weights, training history, and split labels
    weights_dir = os.path.join(output_dir, "weights")
    history_dir = os.path.join(output_dir, "history")
    probs_dir = os.path.join(output_dir, "probs")
    os.makedirs(weights_dir, exist_ok=True)
    os.makedirs(history_dir, exist_ok=True)
    os.makedirs(probs_dir, exist_ok=True)

    weights_path = os.path.join(weights_dir, f"{recipe.name}_{recipe.tag}.weights.h5")
    model.save_weights(weights_path)
    print(f"Saved model weights to {weights_path}")

    common_keys = [k for k in h1.history if k in h2.history]
    hist = {k: [float(v) for v in (h1.history[k] + h2.history[k])] for k in common_keys}
    hist["switch"] = len(h1.history["loss"])

    hist_path = os.path.join(history_dir, f"history_{recipe.name}_{recipe.tag}.json")
    with open(hist_path, "w", encoding="utf-8") as f:
        json.dump(hist, f, indent=2)

    np.save(os.path.join(probs_dir, "y_val.npy"), y_val)
    np.save(os.path.join(probs_dir, "y_test.npy"), y_test)


def parse_args():
    parser = argparse.ArgumentParser(description="Train HAM10000 skin lesion classifier.")
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        choices=list(MODEL_RECIPES.keys()),
        help="Backbone architecture to train.",
    )
    parser.add_argument("--data_dir", type=str, default="data", help="Path to HAM10000 directory.")
    parser.add_argument("--output_dir", type=str, default="outputs", help="Directory for outputs.")
    parser.add_argument("--seed", type=int, default=SEED, help="Random seed (default: 42).")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train_model(
        model_name=args.model,
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        seed=args.seed,
    )
