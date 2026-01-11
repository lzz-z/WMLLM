from __future__ import annotations

import json
from ast import literal_eval
from typing import Any, Dict, List, Optional

import ray

from verl.tools.base_tool import BaseTool
from verl.tools.schemas import OpenAIFunctionToolSchema, ToolResponse

from inference.infer.tool import analyzer, evaluater

from .verl_service import get_service, init_service


def _safe_parse_arguments(argument_str: str) -> Dict[str, Any]:
    stripped = (argument_str or "").strip()
    if not stripped:
        return {}
    try:
        parsed = json.loads(stripped)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        try:
            parsed = literal_eval(stripped)
            if isinstance(parsed, dict):
                return parsed
        except Exception:  # noqa: BLE001
            return {}
    return {}


class MoleculeAnalyzerTool(BaseTool):
    """Wrapper tool for structural analysis of molecules."""

    def __init__(self, config: dict, tool_schema: OpenAIFunctionToolSchema) -> None:
        super().__init__(config, tool_schema)

    async def execute(
        self,
        instance_id: str,
        parameters: dict[str, Any],
        stdin_payload: Optional[Dict[str, Any]] = None,
        **_: Any,
    ) -> tuple[ToolResponse, float, dict]:
        args = parameters if isinstance(parameters, dict) else _safe_parse_arguments(str(parameters))
        smiles = args.get("smiles") or []
        if isinstance(smiles, str):
            smiles = [smiles]
        addition_rule = bool(args.get("addition_rule", False))
        focus = args.get("focus", "")
        stdin_data = stdin_payload or {}
        stdout, metadata = await analyzer(
            smiles=smiles,
            stdin_data=stdin_data,
            addition_rule=addition_rule,
            focus=focus,
        )
        return ToolResponse(text=stdout), 0.0, metadata


class MoleculeEvaluatorTool(BaseTool):
    """Tool that evaluates molecules and reports a normalized reward."""

    def __init__(self, config: dict, tool_schema: OpenAIFunctionToolSchema) -> None:
        super().__init__(config, tool_schema)
        self.instances: Dict[str, List[Dict[str, Any]]] = {}
        config_path = config.get("config_path")
        run_timestamp = config.get("run_timestamp")
        if config_path:
            init_service(config_path, run_timestamp)

    async def execute(
        self,
        instance_id: str,
        parameters: dict[str, Any],
        stdin_payload: Optional[Dict[str, Any]] = None,
        **_: Any,
    ) -> tuple[ToolResponse, float, dict]:
        args = parameters if isinstance(parameters, dict) else _safe_parse_arguments(str(parameters))
        smiles = args.get("smiles") or []
        if isinstance(smiles, str):
            smiles = [smiles]
        tags = args.get("tags")
        if isinstance(tags, str):
            tags = [tags]
        stdin_data = stdin_payload or {}
        stdout, metadata = await evaluater(
            smiles=smiles,
            stdin_data=stdin_data,
            tags=tags,
        )
        details = metadata.get("details", {})
        results = details.get("results", [])
        if instance_id not in self.instances:
            self.instances[instance_id] = []
        self.instances[instance_id].extend(results)
        return ToolResponse(text=stdout), 0.0, metadata

    async def calc_reward(self, instance_id: str, prompt_id: Optional[str] = None, **_: Any) -> float:
        results = self.instances.pop(instance_id, [])
        service = get_service()
        reward_ref = service.register_candidates.remote(prompt_id or "", results)
        reward = ray.get(reward_ref)
        return float(reward)

