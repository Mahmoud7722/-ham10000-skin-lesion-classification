from dataclasses import dataclass
from typing import Tuple, List

SEED: int = 42
IMG_H: int = 240
IMG_W: int = 320
IMG_SHAPE: Tuple[int, int, int] = (IMG_H, IMG_W, 3)
BATCH_SIZE: int = 32

CLASS_NAMES: List[str] = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
NUM_CLASSES: int = len(CLASS_NAMES)
MEL_IDX: int = CLASS_NAMES.index("mel")


@dataclass(frozen=True)
class ModelRecipe:
    name: str
    tag: str
    epochs_head: int
    epochs_ft: int
    unfreeze_last: int
    unfreeze_bn: bool
    lr_head: float
    lr_ft: float
    weight_decay: float
    patience_head: int
    patience_ft: int
    loss_type: str  # "ce_sample_weight" or "focal"
    use_mixed_precision: bool = False


MODEL_RECIPES = {
    "efficientnetb0": ModelRecipe(
        name="efficientnetb0",
        tag="seed42",
        epochs_head=10,
        epochs_ft=40,
        unfreeze_last=84,
        unfreeze_bn=False,
        lr_head=5e-4,
        lr_ft=2e-5,
        weight_decay=1e-4,
        patience_head=6,
        patience_ft=6,
        loss_type="ce_sample_weight",
        use_mixed_precision=False,
    ),
    "efficientnetv2s": ModelRecipe(
        name="efficientnetv2s",
        tag="seed42",
        epochs_head=10,
        epochs_ft=40,
        unfreeze_last=180,
        unfreeze_bn=False,
        lr_head=5e-4,
        lr_ft=2e-5,
        weight_decay=1e-4,
        patience_head=6,
        patience_ft=6,
        loss_type="ce_sample_weight",
        use_mixed_precision=False,
    ),
    "resnet50": ModelRecipe(
        name="resnet50",
        tag="bnunfreeze80_seed42",
        epochs_head=10,
        epochs_ft=40,
        unfreeze_last=80,
        unfreeze_bn=True,
        lr_head=1e-4,
        lr_ft=5e-6,
        weight_decay=1e-4,
        patience_head=5,
        patience_ft=5,
        loss_type="ce_sample_weight",
        use_mixed_precision=False,
    ),
    "convnexttiny": ModelRecipe(
        name="convnexttiny",
        tag="v2_seed42",
        epochs_head=10,
        epochs_ft=35,
        unfreeze_last=90,
        unfreeze_bn=True,
        lr_head=1e-3,
        lr_ft=1e-5,
        weight_decay=5e-2,
        patience_head=4,
        patience_ft=8,
        loss_type="focal",
        use_mixed_precision=True,
    ),
}
