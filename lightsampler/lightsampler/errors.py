"""lightsampler 异常类型（从 core 重新导出，保证类型身份一致）。

用法::

    from lightsampler.errors import InvalidPowerError, InvalidLayersError
"""

from .core import (  # noqa: F401
    LightSamplerError,
    InvalidPowerError,
    InvalidLayersError,
    InvalidSeedError,
    InvalidBucketConfigError,
    PowerError,
    ZeroPowerError,
    AllZeroPowerError,
    BadPowerError,
    BadWeightError,
    LayerError,
    LayersError,
    LayerCountError,
    InvalidLayerError,
    BadLayersError,
    BadLayerCountError,
    LayerConfigError,
    SeedError,
    BadSeedError,
    BucketError,
    BadBucketError,
    SamplerError,
    AliasError,
)

__all__ = [
    "LightSamplerError",
    "InvalidPowerError",
    "InvalidLayersError",
    "InvalidSeedError",
    "InvalidBucketConfigError",
    "PowerError",
    "ZeroPowerError",
    "AllZeroPowerError",
    "BadPowerError",
    "BadWeightError",
    "LayerError",
    "LayersError",
    "LayerCountError",
    "InvalidLayerError",
    "BadLayersError",
    "BadLayerCountError",
    "LayerConfigError",
    "SeedError",
    "BadSeedError",
    "BucketError",
    "BadBucketError",
    "SamplerError",
    "AliasError",
]
