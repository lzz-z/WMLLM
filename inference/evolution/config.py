from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import yaml


@dataclass
class ModelConfig:
    name: str
    api_key_env: Optional[str]
    api_key: Optional[str]
    base_url: Optional[str]
    sandbox_urls: List[str]


@dataclass
class InitialPopulationConfig:
    file: Path
    key: str
    limit: Optional[int]


@dataclass
class PopulationConfig:
    population_size: int
    evaluation_budget: int
    parents_per_prompt: int
    prompts_per_round: int


@dataclass
class ConcurrencyConfig:
    model_max_parallel: int
    tool_max_parallel: int


@dataclass
class InferenceConfig:
    max_assistant_turns: int


@dataclass
class TrainingBridgeConfig:
    seed_dir: Path
    reward_target: float
    reward_min: float
    reward_max: float
    epsilon: float


@dataclass
class EvolutionConfig:
    experiment_name: str
    description: str
    save_dir: Path
    save_suffix: str
    cal_div: bool
    task_description: str
    template_path: Path
    initial_population: Optional[InitialPopulationConfig]
    model: ModelConfig
    population: PopulationConfig
    concurrency: ConcurrencyConfig
    inference: InferenceConfig
    objectives: List[dict]
    timestamp: str
    training_bridge: Optional[TrainingBridgeConfig]

    @classmethod
    def from_yaml(cls, path: Path | str) -> "EvolutionConfig":
        with open(path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)

        model_cfg = data.get("model", {})
        population_cfg = data.get("population", {})
        concurrency_cfg = data.get("concurrency", {})
        inference_cfg = data.get("inference", {})
        init_cfg = data.get("initial_population")

        initial_population = None
        if init_cfg:
            initial_population = InitialPopulationConfig(
                file=Path(init_cfg["file"]).expanduser().resolve(),
                key=init_cfg["key"],
                limit=init_cfg.get("limit"),
            )

        bridge_cfg = data.get("training_bridge")
        training_bridge = None
        if bridge_cfg:
            training_bridge = TrainingBridgeConfig(
                seed_dir=Path(bridge_cfg.get("seed_dir", "./outputs")).expanduser().resolve(),
                reward_target=float(bridge_cfg.get("reward_target", 5.0)),
                reward_min=float(bridge_cfg.get("reward_min", 0.0)),
                reward_max=float(bridge_cfg.get("reward_max", 1.0)),
                epsilon=float(bridge_cfg.get("epsilon", 1e-6)),
            )

        timestamp = data.get("run_timestamp")

        return cls(
            experiment_name=data.get("exper_name", "evolution_run"),
            description=data.get("description", ""),
            save_dir=Path(data.get("save_dir", "./outputs")).expanduser().resolve(),
            save_suffix=data.get("save_suffix", ""),
            cal_div=bool(data.get("cal_div", False)),
            task_description=data.get("task_description", ""),
            template_path=Path(data["template_path"]).expanduser().resolve(),
            initial_population=initial_population,
            model=ModelConfig(
                name=model_cfg.get("name", "qwen3-8b"),
                api_key_env=model_cfg.get("api_key_env"),
                api_key=model_cfg.get("api_key"),
                base_url=model_cfg.get("base_url"),
                sandbox_urls=model_cfg.get("sandbox_urls") or [],
            ),
            population=PopulationConfig(
                population_size=population_cfg.get("pop_size", 20),
                evaluation_budget=population_cfg.get("eval_budget", 200),
                parents_per_prompt=population_cfg.get("parents_per_prompt", 3),
                prompts_per_round=population_cfg.get("prompts_per_round", 10),
            ),
            concurrency=ConcurrencyConfig(
                model_max_parallel=concurrency_cfg.get("model", 10),
                tool_max_parallel=concurrency_cfg.get("tool", 10),
            ),
            inference=InferenceConfig(
                max_assistant_turns=inference_cfg.get("max_assistant_turns", 3),
            ),
            objectives=data.get("objectives", []),
            timestamp=timestamp or "",
            training_bridge=training_bridge,
        )

