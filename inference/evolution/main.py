from __future__ import annotations

import argparse
import os
import sys

from .config import EvolutionConfig
from .engine import EvolutionEngine


def resolve_api_key(cfg: EvolutionConfig, provided: str | None) -> str:
    if provided:
        return provided
    if cfg.model.api_key:
        return cfg.model.api_key
    if cfg.model.api_key_env:
        key = os.getenv(cfg.model.api_key_env)
        if key:
            return key
    raise ValueError(
        "API key is required. Provide --api-key, specify model.api_key in the config, "
        "or set the environment variable "
        f"{cfg.model.api_key_env!r}."
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run evolutionary molecule design.")
    default_config = os.path.join(os.path.dirname(__file__), "config_default.yaml")
    parser.add_argument(
        "--config",
        type=str,
        default=default_config,
        help="Path to evolution config YAML.",
    )
    parser.add_argument(
        "--api-key",
        type=str,
        default=None,
        help="API key for the target model (optional if environment variable is set).",
    )
    args = parser.parse_args(argv)

    cfg = EvolutionConfig.from_yaml(args.config)
    api_key = resolve_api_key(cfg, args.api_key)

    engine = EvolutionEngine(cfg, api_key)
    engine.run()


if __name__ == "__main__":
    main(sys.argv[1:])

