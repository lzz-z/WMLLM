from __future__ import annotations

import json
import logging
import os
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import datasets

from inference.infer.inference import (
    _ensure_english,
    _format_candidates,
    _format_objectives,
    _format_population,
)
from inference.infer.prompt import SYSTEM_PROMPT, USER_PROMPT_WITH_MEMORY

from .base import ItemFactory
from .config import EvolutionConfig
from .engine import EvolutionEngine

try:
    import ray
except ModuleNotFoundError:
    ray = None

logger = logging.getLogger(__name__)

SERVICE_NAME = "molecule_evolution_service"


class EvolutionManager:
    """Central coordinator that maintains the molecule population and builds prompts."""

    def __init__(
        self,
        config_path: str | Path,
        run_timestamp: Optional[str] = None,
        api_key: Optional[str] = None,
    ) -> None:
        self.config_path = Path(config_path).expanduser().resolve()
        if not self.config_path.exists():
            raise FileNotFoundError(f"Evolution config not found: {self.config_path}")

        config = EvolutionConfig.from_yaml(self.config_path)
        if run_timestamp:
            config.timestamp = run_timestamp
        elif not config.timestamp:
            config.timestamp = time.strftime("%Y%m%d_%H%M%S", time.localtime())
        if api_key:
            config.model.api_key = api_key

        if config.training_bridge is None:
            raise ValueError("training_bridge section is required in the evolution config.")

        self.config = config
        self.reward_target = config.training_bridge.reward_target
        self.reward_min = config.training_bridge.reward_min
        self.reward_max = config.training_bridge.reward_max
        self.reward_epsilon = config.training_bridge.epsilon

        self.engine = EvolutionEngine(self.config, config.model.api_key or "")
        self.item_factory = ItemFactory(self.engine.property_names)

        self.lock = threading.Lock()
        self._queue: List[Dict[str, Any]] = []
        self._pending: Dict[str, Dict[str, Any]] = {}
        self.round_index = 0

        self.seed_dir = (self.config.training_bridge.seed_dir / self.config.experiment_name).resolve()
        self.seed_dir.mkdir(parents=True, exist_ok=True)
        self.seed_dataset_path = self.seed_dir / f"{self.config.experiment_name}_{self.config.timestamp}_seed.parquet"
        self.seed_metadata_path = self.seed_dataset_path.with_suffix(".meta.json")

        self._ensure_seed_dataset()

    # ---------------------------------------------------------------------#
    # Public helpers
    # ---------------------------------------------------------------------#
    def ensure_seed_dataset(self) -> Path:
        """Ensure the seed dataset exists and return its path."""
        with self.lock:
            self._ensure_seed_dataset()
        return self.seed_dataset_path

    def get_prompts(self, batch_size: int) -> List[Dict[str, Any]]:
        """Return the next batch of prompts suitable for VERL training."""
        with self.lock:
            while len(self._queue) < batch_size:
                generated = self._prepare_round()
                if not generated:
                    break
                self._queue.extend(generated)
            batch = self._queue[:batch_size]
            self._queue = self._queue[batch_size:]
        return batch

    def register_candidates(self, prompt_id: str, results: List[Dict[str, Any]]) -> float:
        """Register the evaluation results for a prompt and update the population."""
        with self.lock:
            self._pending.pop(prompt_id, None)

        best_score = float("-inf")
        new_items = []
        for entry in results:
            smiles = entry.get("smiles")
            if not smiles:
                continue
            best_score = max(best_score, entry.get("overall") or entry.get("overall_score") or float("-inf"))
            if smiles in self.engine.known_smiles:
                continue
            item = self.item_factory.create(smiles)
            item.assign_from_evaluation(entry)
            new_items.append(item)
            self.engine.known_smiles.add(smiles)

        if new_items:
            self.engine.history.record_items(new_items)
            self.engine._update_population(new_items)
            self.engine.generated_new += len(new_items)
            best_score = max(best_score, max(item.total or float("-inf") for item in new_items))

        reward = self._normalize_reward(best_score)
        return reward

    # ---------------------------------------------------------------------#
    # Internal helpers
    # ---------------------------------------------------------------------#
    def _ensure_seed_dataset(self) -> None:
        if self.seed_dataset_path.exists():
            logger.info("Loading existing seed dataset from %s", self.seed_dataset_path)
            dataset = datasets.load_dataset("parquet", data_files=str(self.seed_dataset_path))["train"]
            for row in dataset:
                prompt_id = row["extra_info"]["index"]
                self._pending[prompt_id] = {"created_at": row["extra_info"].get("created_at", time.time())}
            return

        logger.info("Seed dataset missing. Generating initial prompts.")
        prompts = self._prepare_round()
        if not prompts:
            raise RuntimeError("Failed to bootstrap prompts for the seed dataset.")

        dataset = datasets.Dataset.from_list(prompts)
        dataset.to_parquet(str(self.seed_dataset_path))

        meta_payload = {
            "config_path": str(self.config_path),
            "timestamp": self.config.timestamp,
            "prompt_ids": [row["extra_info"]["index"] for row in prompts],
        }
        self.seed_metadata_path.write_text(json.dumps(meta_payload, indent=2), encoding="utf-8")

    def _prepare_round(self) -> List[Dict[str, Any]]:
        parent_groups = self.engine.select_parents()
        if not parent_groups:
            logger.warning("No parents available for prompt generation.")
            return []

        prompts: List[Dict[str, Any]] = []
        for idx, parents in enumerate(parent_groups):
            prompt_id = f"{self.config.experiment_name}_r{self.round_index:03d}_p{idx:02d}"
            row = self._build_prompt_row(prompt_id, parents)
            prompts.append(row)
            self._pending[prompt_id] = {"created_at": time.time()}
        self.round_index += 1
        return prompts

    def _build_prompt_row(self, prompt_id: str, parents: List[Any]) -> Dict[str, Any]:
        identifier = prompt_id
        example = self.engine._build_example(parents, identifier)
        objective_overview = _format_objectives(example.get("objectives", []))
        initial_population_block = _format_population(example.get("initial_population", []))
        candidate_library_block = _format_candidates(example.get("recommended_candidates", [])) or (
            "(No additional suggestions available.)"
        )
        system_prompt = SYSTEM_PROMPT.format(
            dataset_identifier=example.get("dataset_identifier", "molecule_design"),
            objective_overview=objective_overview,
        )
        user_prompt = USER_PROMPT_WITH_MEMORY.format(
            task_description=_ensure_english(
                example.get("task_description"),
                "Design 1–2 improved small-molecule candidates under the stated multi-objective goals.",
            ),
            initial_population_block=initial_population_block,
            candidate_library_block=candidate_library_block,
            previous_turn_context=_ensure_english(
                example.get("tool_context", {}).get("previous_turn_context"),
                "No prior turns are available.",
            ),
        )
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

        tool_context = example.get("tool_context", {})
        tools_kwargs = {
            "molecule_analyzer": {
                "execute_kwargs": {"stdin_payload": tool_context},
            },
            "molecule_evaluator": {
                "execute_kwargs": {"stdin_payload": tool_context},
                "calc_reward_kwargs": {"prompt_id": prompt_id},
            },
        }

        extra_info = {
            "index": prompt_id,
            "tools_kwargs": tools_kwargs,
            "need_tools_kwargs": True,
            "created_at": time.time(),
        }

        reward_model = {
            "style": "tool",
            "name": "molecule_evaluator",
            "ground_truth": None,
        }

        return {
            "data_source": example.get("dataset_identifier", "molecule_evolution"),
            "prompt": messages,
            "reward_model": reward_model,
            "extra_info": extra_info,
        }

    def _normalize_reward(self, score: float) -> float:
        if score is None or score == float("-inf"):
            return self.reward_min
        denom = self.reward_target if abs(self.reward_target) > self.reward_epsilon else 1.0
        normalized = score / denom
        normalized = max(self.reward_min, normalized)
        normalized = min(self.reward_max, normalized)
        return normalized


if ray is not None:

    @ray.remote(name=SERVICE_NAME, lifetime="detached")
    class EvolutionRayService:
        """Ray actor wrapper around EvolutionManager for cross-process access."""

        def __init__(self, config_path: str, run_timestamp: str | None = None) -> None:
            self.manager = EvolutionManager(config_path, run_timestamp=run_timestamp)

        def ensure_seed_dataset(self) -> str:
            path = self.manager.ensure_seed_dataset()
            return str(path)

        def get_prompts(self, batch_size: int) -> List[Dict[str, Any]]:
            prompts = self.manager.get_prompts(batch_size)
            return json.loads(json.dumps(prompts))

        def register_candidates(self, prompt_id: str, results: List[Dict[str, Any]]) -> float:
            reward = self.manager.register_candidates(prompt_id, results)
            return reward


def init_service(config_path: str | Path, run_timestamp: Optional[str] = None) -> Any:
    """Start the Ray service if it is not already running."""
    if ray is None:
        raise RuntimeError("Ray is required to launch the evolution service.")
    try:
        actor = ray.get_actor(SERVICE_NAME)
        return actor
    except ValueError:
        logger.info("Launching evolution service with config %s", config_path)
        actor = EvolutionRayService.remote(str(config_path), run_timestamp)
        return actor


def get_service() -> Any:
    """Return the existing Ray service, starting a new one if required."""
    if ray is None:
        raise RuntimeError("Ray is required to access the evolution service.")
    try:
        return ray.get_actor(SERVICE_NAME)
    except ValueError as exc:
        config_path = os.environ.get("EVOLUTION_CONFIG_PATH")
        if not config_path:
            raise RuntimeError("EVOLUTION_CONFIG_PATH is not set.") from exc
        run_timestamp = os.environ.get("EVOLUTION_RUN_TIMESTAMP")
        return init_service(config_path, run_timestamp)

