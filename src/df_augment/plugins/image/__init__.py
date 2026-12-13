"""Image plug-ins -- importing this sub-package registers them all."""

from df_augment.plugins.image.augmix import AugMixImage
from df_augment.plugins.image.cutmix import CutMixImage
from df_augment.plugins.image.mixup import MixUpImage
from df_augment.plugins.image.random_erasing import RandomErasingImage
from df_augment.plugins.image.trivial_augment import TrivialAugmentImage

__all__ = [
    "AugMixImage",
    "CutMixImage",
    "MixUpImage",
    "RandomErasingImage",
    "TrivialAugmentImage",
]
