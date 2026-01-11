from __future__ import annotations

import os
from typing import Optional

import datasets
import ray

from verl.experimental.dynamic_dataset.dynamicgen_dataset import AbstractDataGenerator

from .verl_service import get_service, init_service


class MoleculeEvolutionGenerator(AbstractDataGenerator):
    """Dynamic data generator that fetches prompts from the evolution service."""

    def __init__(self, config) -> None:
        super().__init__(config)
        self.batch_size = int(config.get("batch_size", 10))
        self.skip_initial_append = bool(config.get("skip_initial_append", True))
        self._initialized = False

        config_path = config.get("config_path") or os.environ.get("EVOLUTION_CONFIG_PATH")
        if not config_path:
            raise RuntimeError("config.datagen.config_path or EVOLUTION_CONFIG_PATH must be provided.")
        run_timestamp: Optional[str] = config.get("run_timestamp") or os.environ.get("EVOLUTION_RUN_TIMESTAMP")
        init_service(config_path, run_timestamp)

    def generate(self, dataset) -> datasets.Dataset:
        if not self._initialized and self.skip_initial_append:
            self._initialized = True
            if hasattr(dataset, "dataframe"):
                return dataset.dataframe.select([])
            return datasets.Dataset.from_list([])

        self._initialized = True
        service = get_service()
        prompt_ref = service.get_prompts.remote(self.batch_size)
        prompt_payload = ray.get(prompt_ref)
        if not prompt_payload:
            return dataset.dataframe.select([]) if hasattr(dataset, "dataframe") else datasets.Dataset.from_list([])
        return datasets.Dataset.from_list(prompt_payload)

