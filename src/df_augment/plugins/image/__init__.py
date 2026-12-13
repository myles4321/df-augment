"""Image plug-ins -- importing this sub-package registers them all."""

from df_augment.plugins.image.random_erasing import RandomErasingImage
from df_augment.plugins.image.trivial_augment import TrivialAugmentImage

__all__ = [
    "RandomErasingImage",
    "TrivialAugmentImage",
]
