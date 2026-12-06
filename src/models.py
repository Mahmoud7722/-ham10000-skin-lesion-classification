from typing import Tuple
import tensorflow as tf
from tensorflow.keras import Sequential, layers
from tensorflow.keras.applications import (
    EfficientNetB0,
    EfficientNetV2S,
    ResNet50,
    ConvNeXtTiny,
    resnet50,
)

from .config import IMG_SHAPE, NUM_CLASSES


def get_augmentation(model_name: str) -> Sequential:
    """Return model-specific Keras augmentation pipeline."""
    name = model_name.lower()
    if name in ("efficientnetb0", "efficientnetv2s"):
        return Sequential(
            [
                layers.RandomFlip("horizontal_and_vertical"),
                layers.RandomRotation(0.25),
                layers.RandomZoom(0.15),
                layers.RandomTranslation(0.10, 0.10),
                layers.RandomContrast(0.10),
            ],
            name="augmentation",
        )
    elif name == "resnet50":
        return Sequential(
            [
                layers.RandomFlip("horizontal_and_vertical"),
                layers.RandomRotation(0.25),
                layers.RandomZoom(0.15),
                layers.RandomTranslation(0.10, 0.10),
            ],
            name="augmentation",
        )
    elif name == "convnexttiny":
        return Sequential(
            [
                layers.RandomFlip("horizontal_and_vertical"),
                layers.RandomRotation(0.25),
                layers.RandomZoom(0.15),
                layers.RandomTranslation(0.05, 0.05),
                layers.RandomBrightness(0.15),
                layers.RandomContrast(0.15),
            ],
            name="augmentation",
        )
    else:
        raise ValueError(f"Unsupported model name: {model_name}")


def build_model(
    model_name: str, dropout: float = 0.5, num_classes: int = NUM_CLASSES
) -> Tuple[tf.keras.Model, tf.keras.Model]:
    """Build ImageNet-pretrained classification model and return (model, base_backbone)."""
    name = model_name.lower()
    aug = get_augmentation(name)
    inputs = layers.Input(shape=IMG_SHAPE)
    x = aug(inputs)

    if name == "efficientnetb0":
        base = EfficientNetB0(include_top=False, weights="imagenet", input_shape=IMG_SHAPE)
        base.trainable = False
        x = base(x, training=False)
        x = layers.GlobalAveragePooling2D()(x)
        x = layers.Dropout(dropout)(x)
        outputs = layers.Dense(num_classes, activation="softmax")(x)

    elif name == "efficientnetv2s":
        base = EfficientNetV2S(include_top=False, weights="imagenet", input_shape=IMG_SHAPE)
        base.trainable = False
        x = base(x, training=False)
        x = layers.GlobalAveragePooling2D()(x)
        x = layers.Dropout(dropout)(x)
        outputs = layers.Dense(num_classes, activation="softmax")(x)

    elif name == "resnet50":
        base = ResNet50(include_top=False, weights="imagenet", input_shape=IMG_SHAPE)
        base.trainable = False
        x = layers.Lambda(resnet50.preprocess_input, name="preprocessor")(x)
        x = base(x, training=False)
        x = layers.GlobalAveragePooling2D()(x)
        x = layers.Dropout(dropout)(x)
        outputs = layers.Dense(num_classes, activation="softmax")(x)

    elif name == "convnexttiny":
        base = ConvNeXtTiny(include_top=False, weights="imagenet", input_shape=IMG_SHAPE)
        base.trainable = False
        x = base(x)  # ConvNeXt uses LayerNorm (no BatchNorm)
        x = layers.GlobalAveragePooling2D()(x)
        x = layers.Dropout(dropout)(x)
        # Keep output head in float32 for numerical stability under mixed_float16
        outputs = layers.Dense(num_classes, activation="softmax", dtype="float32")(x)

    else:
        raise ValueError(f"Unsupported model name: {model_name}")

    model = tf.keras.Model(inputs, outputs, name=name)
    return model, base
