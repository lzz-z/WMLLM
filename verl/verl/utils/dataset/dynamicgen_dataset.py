"""
Compatibility shim to expose the dynamic data generation dataset in the
historical import location (``verl.utils.dataset.dynamicgen_dataset``).

The implementation lives under ``verl.experimental.dynamic_dataset``.
"""

from verl.experimental.dynamic_dataset.dynamicgen_dataset import (  # noqa: F401
    AbstractDataGenerator,
    DynamicGenDataset,
    MockDataGenerator,
)

__all__ = ["AbstractDataGenerator", "DynamicGenDataset", "MockDataGenerator"]

