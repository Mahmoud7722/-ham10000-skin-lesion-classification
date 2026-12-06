import os
import glob
from typing import Dict, Tuple, List, Optional
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_class_weight

from .config import SEED, IMG_H, IMG_W, BATCH_SIZE, NUM_CLASSES


def load_metadata(data_dir: str) -> pd.DataFrame:
    """Load HAM10000 metadata CSV and map each image_id to its JPEG path."""
    csv_path = os.path.join(data_dir, "HAM10000_metadata.csv")
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Metadata CSV not found at: {csv_path}")

    df = pd.read_csv(csv_path)
    image_paths = (
        glob.glob(os.path.join(data_dir, "HAM10000_images_part_1", "*.jpg"))
        + glob.glob(os.path.join(data_dir, "HAM10000_images_part_2", "*.jpg"))
    )
    if not image_paths:
        image_paths = glob.glob(os.path.join(data_dir, "**", "*.jpg"), recursive=True)

    image_dict = {os.path.splitext(os.path.basename(p))[0]: p for p in image_paths}
    df["image_path"] = df["image_id"].map(image_dict)

    missing = int(df["image_path"].isna().sum())
    if missing > 0:
        raise RuntimeError(f"Found {missing} missing image paths in {data_dir}")

    return df


def split_dataset(
    df: pd.DataFrame, seed: int = SEED
) -> Tuple[
    Tuple[np.ndarray, np.ndarray],
    Tuple[np.ndarray, np.ndarray],
    Tuple[np.ndarray, np.ndarray],
    List[str],
]:
    """
    Perform strict lesion-level stratified group splitting:
    - Outer 5-fold StratifiedGroupKFold on lesion_id -> 80% train_val, 20% test (2,014 images)
    - Inner 5-fold StratifiedGroupKFold on lesion_id -> 64% train (6,409), 16% val (1,592)
    Verifies zero lesion_id overlap across train, val, and test splits.
    """
    encoder = LabelEncoder()
    X = df["image_path"].values
    y = encoder.fit_transform(df["dx"])
    groups = df["lesion_id"].values

    outer_splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    train_val_idx, test_idx = next(outer_splitter.split(X, y, groups))

    X_train_val, y_train_val = X[train_val_idx], y[train_val_idx]
    X_test, y_test = X[test_idx], y[test_idx]
    group_train_val = groups[train_val_idx]

    inner_splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    train_idx, val_idx = next(inner_splitter.split(X_train_val, y_train_val, group_train_val))

    X_train, y_train = X_train_val[train_idx], y_train_val[train_idx]
    X_val, y_val = X_train_val[val_idx], y_train_val[val_idx]

    # Strict data leakage verification
    train_groups = set(group_train_val[train_idx])
    val_groups = set(group_train_val[val_idx])
    test_groups = set(groups[test_idx])

    assert not (train_groups & val_groups), "Data leakage detected between train and val!"
    assert not (train_groups & test_groups), "Data leakage detected between train and test!"
    assert not (val_groups & test_groups), "Data leakage detected between val and test!"

    class_names = list(encoder.classes_)
    return (X_train, y_train), (X_val, y_val), (X_test, y_test), class_names


def compute_weights(
    y_train: np.ndarray, num_classes: int = NUM_CLASSES
) -> Tuple[Dict[int, float], List[float]]:
    """Compute square-root balanced class weights and normalized focal alpha weights."""
    w = compute_class_weight(
        class_weight="balanced",
        classes=np.arange(num_classes),
        y=y_train,
    )
    w_sqrt = np.sqrt(w)
    class_weights = {k: float(v) for k, v in enumerate(w_sqrt)}
    focal_alpha = (w_sqrt / w_sqrt.mean()).astype(np.float32).tolist()
    return class_weights, focal_alpha


def build_tf_datasets(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    one_hot: bool = False,
    class_weights: Optional[Dict[int, float]] = None,
    img_h: int = IMG_H,
    img_w: int = IMG_W,
    batch_size: int = BATCH_SIZE,
    seed: int = SEED,
) -> Tuple[tf.data.Dataset, tf.data.Dataset, tf.data.Dataset]:
    """Create optimized tf.data pipelines for training, validation, and testing."""

    def load_image(image_path, label):
        image = tf.io.read_file(image_path)
        image = tf.image.decode_jpeg(image, channels=3)
        image = tf.image.resize(image, (img_h, img_w))
        if one_hot:
            label = tf.one_hot(label, NUM_CLASSES, dtype=tf.float32)
        return image, label

    train_ds = tf.data.Dataset.from_tensor_slices((X_train, y_train))
    train_ds = train_ds.shuffle(len(X_train), seed=seed, reshuffle_each_iteration=True)
    train_ds = train_ds.map(load_image, num_parallel_calls=tf.data.AUTOTUNE)

    if class_weights is not None and not one_hot:
        weight_tensor = tf.constant([class_weights[i] for i in range(NUM_CLASSES)], dtype=tf.float32)

        def add_weight(image, label):
            return image, label, tf.gather(weight_tensor, label)

        train_ds = train_ds.map(add_weight, num_parallel_calls=tf.data.AUTOTUNE)

    train_ds = train_ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)

    def make_eval_ds(X_arr, y_arr):
        ds = tf.data.Dataset.from_tensor_slices((X_arr, y_arr))
        ds = ds.map(load_image, num_parallel_calls=tf.data.AUTOTUNE)
        ds = ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)
        return ds

    val_ds = make_eval_ds(X_val, y_val)
    test_ds = make_eval_ds(X_test, y_test)
    return train_ds, val_ds, test_ds
