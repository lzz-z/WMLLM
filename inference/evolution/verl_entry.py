from __future__ import annotations

import argparse
import sys

from .verl_service import EvolutionManager


def cmd_prepare_seed(args: argparse.Namespace) -> int:
    manager = EvolutionManager(args.config, run_timestamp=args.run_timestamp)
    path = manager.ensure_seed_dataset()
    print(path)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evolution and VERL integration utilities.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    seed_parser = subparsers.add_parser("prepare-seed", help="Generate the seed dataset for VERL training.")
    seed_parser.add_argument("--config", type=str, required=True, help="Path to evolution config YAML.")
    seed_parser.add_argument(
        "--run-timestamp",
        type=str,
        default=None,
        help="Explicit timestamp to embed into generated assets.",
    )
    seed_parser.set_defaults(func=cmd_prepare_seed)

    parsed = parser.parse_args(argv)
    return parsed.func(parsed)


if __name__ == "__main__":
    raise SystemExit(main())

