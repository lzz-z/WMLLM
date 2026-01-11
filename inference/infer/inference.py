import asyncio
import json
import logging
import os
import re
import time
import uuid
from ast import literal_eval
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import pandas as pd
from openai import AsyncOpenAI
from openai.types.chat import ChatCompletionMessageToolCall
from openai.types.chat.chat_completion_message_tool_call import Function

from .prompt import SYSTEM_PROMPT, USER_PROMPT_WITH_MEMORY
from .tool import tools, get_function_by_name

logging.getLogger("httpx").setLevel(logging.WARNING)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - [%(funcName)s:%(lineno)d] - %(message)s",
)

CHINESE_CHAR_PATTERN = re.compile(r"[\u4e00-\u9fff]")
DEFAULT_CHINESE_PLACEHOLDER = "Original content omitted (Chinese source text not translated)."

TRANSLATION_MAP = {
    "基于当前的两条父代分子，设计 1-2 个在 SA 最小化、DRD2/GSK3β 最小化、QED/JNK3 最大化条件下更优的小分子候选。": (
        "Design 1–2 improved small-molecule candidates that minimize SA, DRD2, GSK3β and maximize QED and JNK3 based on the current parent molecules."
    ),
    "父代 A：杂环骨架保持极低 DRD2，同时具备较高 QED。": (
        "Parent A: Heterocycle scaffold keeps very low DRD2 while maintaining high QED."
    ),
    "父代 B：合成可行性高且 gsk3b 接近零，兼具良好 QED。": (
        "Parent B: Highly synthesizable, with near-zero GSK3B and strong QED."
    ),
    "父代 C：含硫杂环并拥有高 QED，可补充提升 JNK3 活性的模板。": (
        "Parent C: Sulfur-containing heterocycle with high QED that can boost JNK3 activity."
    ),
    "在父代 B 基础上取消杂原子立体中心，保持低 SA 与低 gsk3b。": (
        "Remove the heteroatom stereocenter from parent B to maintain low SA and low GSK3B."
    ),
    "结合父代 C 的硫杂芳环与哌啶酰胺，强化 QED 与 JNK3。": (
        "Combine parent C’s sulfur heteroaryl ring with a piperidide amide to strengthen QED and JNK3."
    ),
}

TRANSLATION_SUBSTRINGS = {
    "父代": "Parent",
    "杂环": "heterocycle",
    "含硫": "sulfur-containing",
    "较高": "high",
    "极低": "very low",
    "合成可行性": "synthetic accessibility",
    "保持": "maintains",
    "提升": "improve",
    "活性": "activity",
}


def _ensure_english(text: Optional[str], fallback: Optional[str] = None) -> str:
    if not text:
        return fallback or DEFAULT_CHINESE_PLACEHOLDER
    cleaned = text.strip()
    if not cleaned:
        return fallback or DEFAULT_CHINESE_PLACEHOLDER
    mapped = TRANSLATION_MAP.get(cleaned)
    if mapped:
        return mapped
    if CHINESE_CHAR_PATTERN.search(cleaned):
        working = cleaned
        for zh, en in TRANSLATION_SUBSTRINGS.items():
            working = working.replace(zh, en)
        if CHINESE_CHAR_PATTERN.search(working):
            return fallback or DEFAULT_CHINESE_PLACEHOLDER
        return working
    return cleaned


class NumpyEncoder(json.JSONEncoder):
    def default(self, o):
        if hasattr(o, "tolist"):
            return o.tolist()
        return super().default(o)


@dataclass
class Branch:
    branch_id: int
    example_index: int
    status: str
    messages: List[Dict[str, Any]]
    tool_calls: List[Any] = field(default_factory=list)
    tool_executions: List[Dict[str, Any]] = field(default_factory=list)
    finish_reason: Optional[str] = None
    assistant_turn_count: int = 0


class BranchManager:
    def __init__(self):
        self.branches: Dict[int, Branch] = {}
        self.next_branch_id = 0

    def create_initial_branches(
        self,
        example_index: int,
        example: Dict[str, Any],
        num_responses: int,
        previous_turn_context: str = "",
    ):
        objective_overview = _format_objectives(example.get("objectives", []))
        initial_population_block = _format_population(example.get("initial_population", []))
        candidate_library_block = _format_candidates(
            example.get("recommended_candidates")
            or example.get("recommended_children")
            or []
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
            candidate_library_block=candidate_library_block or "(No additional suggestions available.)",
            previous_turn_context=_ensure_english(
                previous_turn_context,
                "No prior turns are available.",
            ),
        )

        initial_messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

        for _ in range(num_responses):
            branch = Branch(
                branch_id=self.next_branch_id,
                example_index=example_index,
                status="pending_model",
                messages=list(initial_messages),
            )
            self.branches[self.next_branch_id] = branch
            self.next_branch_id += 1

    def get_branches_by_status(self, status: str) -> List[Branch]:
        return [b for b in self.branches.values() if b.status == status]

    def active_branches_exist(self) -> bool:
        return any(b.status != "completed" for b in self.branches.values())


def _format_objectives(objectives: List[Dict[str, Any]]) -> str:
    if not objectives:
        return "(No objective description provided.)"
    lines = []
    for obj in objectives:
        name = obj.get("name", "unknown")
        direction = obj.get("direction", "max")
        direction_en = "maximize" if direction == "max" else "minimize"
        lines.append(f"- {name} ({direction_en})")
    return "\n".join(lines)


def _format_population(population: List[Dict[str, Any]]) -> str:
    if not population:
        return "(No parent molecules provided.)"
    lines = []
    for entry in population:
        smiles = entry.get("smiles", "N/A")
        note = _ensure_english(entry.get("notes"), "")
        if note:
            lines.append(f"- {smiles} ({note})")
        else:
            lines.append(f"- {smiles}")
    return "\n".join(lines)


def _format_candidates(candidates: List[Dict[str, Any]]) -> str:
    if not candidates:
        return ""
    lines = []
    for entry in candidates:
        smiles = entry.get("smiles", "N/A")
        rationale_raw = entry.get("rationale") or entry.get("notes") or ""
        rationale = _ensure_english(rationale_raw, "")
        lines.append(f"- {smiles}: {rationale}" if rationale else f"- {smiles}")
    return "\n".join(lines)


async def execute_tool_with_semaphore(
    tool_call: ChatCompletionMessageToolCall,
    fn_name: str,
    fn_args: Dict[str, Any],
    example_context: Dict[str, Any],
    semaphore: asyncio.Semaphore,
) -> Any:
    async with semaphore:
        start_time = time.time()
        tool_func = get_function_by_name(fn_name)
        stdin_payload = dict(example_context.get("tool_context", {}) or {})
        if "objectives" not in stdin_payload and example_context.get("objectives"):
            stdin_payload["objectives"] = example_context["objectives"]
        smiles = fn_args.get("smiles")
        if smiles is None:
            logging.warning("Tool %s missing 'smiles' argument, skipping execution.", fn_name)
            return tool_call, "{}", {"error": "missing_smiles", "duration": 0.0}, 0.0
        fn_res, meta_data = await tool_func(stdin_data=stdin_payload, **fn_args)
        duration = time.time() - start_time
        meta_data["duration"] = duration
        return tool_call, fn_res, meta_data, duration


def _safe_parse_arguments(argument_str: str) -> Dict[str, Any]:
    stripped = (argument_str or "").strip()
    parsed: Dict[str, Any] | None = None

    if stripped:
        try:
            candidate = json.loads(stripped)
            if isinstance(candidate, dict):
                parsed = candidate
        except json.JSONDecodeError as exc:
            try:
                literal_candidate = literal_eval(stripped)
                if isinstance(literal_candidate, dict):
                    parsed = literal_candidate
            except Exception:
                logging.warning(
                    "literal_eval failed for tool arguments: %s (%s)", stripped, exc
                )
    if parsed is None:
        logging.warning("Using fallback for malformed tool arguments: %s", stripped)
        parsed = {}

    if not isinstance(parsed, dict):
        parsed = {}

    smiles_value = parsed.get("smiles")
    if isinstance(smiles_value, str):
        smiles_list = [smiles_value] if smiles_value else []
    elif isinstance(smiles_value, list):
        smiles_list = smiles_value
    else:
        smiles_list = []

    if not smiles_list and stripped and stripped not in ("{}", "[]"):
        smiles_list = [stripped]

    parsed["smiles"] = smiles_list
    return parsed


async def process_branch_with_model(
    branch: Branch,
    client: AsyncOpenAI,
    model_name: str,
    semaphore: asyncio.Semaphore,
) -> Any:
    async with semaphore:
        try:
            response = await client.chat.completions.create(
                    model=model_name,
                    messages=branch.messages,
                    tools=tools,
                    n=1,
                    timeout=1200,
                max_completion_tokens=8192,
                temperature=0.7,
                top_p=1.0,
                )
            return branch, response
        except Exception as exc:
            logging.error(
                f"Branch {branch.branch_id}: API call failed with exception: {exc}",
                exc_info=True,
            )
            return branch, exc


def _load_examples(parquet_file_path: str) -> List[Dict[str, Any]]:
    if parquet_file_path.endswith(".json"):
        with open(parquet_file_path, "r", encoding="utf-8") as f:
            data = json.load(f)
    else:
        df = pd.read_parquet(parquet_file_path)
        data = df.to_dict(orient="records")
    if not isinstance(data, list):
        raise ValueError("Task file format error: expected a top-level array.")
    return data


def _extract_previous_context(responses: List[Dict[str, Any]], top_k: int) -> str:
    if not responses:
        return ""
    recent = responses[-top_k:]
    summaries = []
    for item in recent:
        messages = item.get("messages", [])
        assistant_msg = next((m for m in reversed(messages) if m.get("role") == "assistant"), None)
        if assistant_msg:
            summaries.append(
                _ensure_english(
                    assistant_msg.get("content"),
                    "Previous assistant message omitted because it was not in English.",
                )
            )
    if not summaries:
        return ""
    return "\n\n".join(summaries)


async def run_inference_batch(
    model_name: str,
    model_url: str,
    api_key: str,
    sandbox_urls: List[str],
    parquet_file_path: str,
    source: Optional[List[str]],
    mape_threshold: float,
    num_turns: int,
    top_k: int,
    output_json_path: str,
    max_assistant_turns: int,
    model_max_parallel: int = 32,
    tool_max_parallel: int = 16,
):
    logging.info("Loading examples from %s", parquet_file_path)
    raw_examples = _load_examples(parquet_file_path)

    if source:
        filtered = [
            ex for ex in raw_examples if ex.get("dataset_identifier") in source
        ]
    else:
        filtered = raw_examples

    example_lookup = {idx: example for idx, example in enumerate(filtered)}
    if not example_lookup:
        logging.warning("No examples found after applying filters.")
        return

    client = AsyncOpenAI(api_key=api_key, base_url=model_url)
    semaphore_model = asyncio.Semaphore(max(1, model_max_parallel))
    semaphore_tool = asyncio.Semaphore(max(1, tool_max_parallel))

    final_results_by_example = defaultdict(lambda: {"responses": []})
    completed_example_indices = set()

    for turn in range(num_turns):
        current_indices = [idx for idx in example_lookup if idx not in completed_example_indices]
        if not current_indices:
            logging.info("All examples completed before reaching the maximum number of turns.")
            break

        logging.info("===== Starting Turn %s/%s (%s examples) =====", turn + 1, num_turns, len(current_indices))
        manager = BranchManager()

        for example_index in current_indices:
            example = example_lookup[example_index]
            prev_context = _extract_previous_context(
                final_results_by_example[example_index]["responses"],
                top_k=top_k,
            )
            manager.create_initial_branches(
                example_index=example_index,
                example=example,
                num_responses=1,
                previous_turn_context=prev_context,
            )

        progress_branches = list(manager.branches.values())
        logging.info("Prepared %s branches for this turn.", len(progress_branches))

        async def handle_tool_calls(branch: Branch):
            example_context = example_lookup[branch.example_index]
            tool_tasks = [
                asyncio.create_task(
                    execute_tool_with_semaphore(
                        tc,
                        tc.function.name,
                        _safe_parse_arguments(tc.function.arguments),
                        example_context,
                        semaphore_tool,
                    )
                )
                for tc in branch.tool_calls
            ]

            for tool_call, fn_res, meta_data, duration in await asyncio.gather(*tool_tasks):
                branch.tool_executions.append(meta_data)
                branch.messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        "name": tool_call.function.name,
                        "content": fn_res,
                    }
                )
            branch.tool_calls = []
            branch.status = "pending_model"

        while manager.active_branches_exist():
            pending_model = manager.get_branches_by_status("pending_model")
            if pending_model:
                for branch in pending_model:
                    branch.assistant_turn_count += 1
                model_tasks = [
                    asyncio.create_task(
                        process_branch_with_model(branch, client, model_name, semaphore_model)
                    )
                    for branch in pending_model
                ]
                for branch in pending_model:
                    branch.status = "in_flight_model"

                for future in asyncio.as_completed(model_tasks):
                    branch, result = await future
                    if isinstance(result, Exception):
                        branch.status = "completed"
                        branch.finish_reason = "error"
                        continue

                    response_message = result.choices[0].message
                    branch.finish_reason = result.choices[0].finish_reason

                    if response_message.content and "to=functions." in response_message.content and "<|call|>" in response_message.content:
                        branch.finish_reason = "tool_calls"

                    if branch.finish_reason == "tool_calls":
                        if branch.assistant_turn_count >= max_assistant_turns:
                            branch.messages.append(response_message.model_dump())
                            branch.status = "completed"
                            branch.finish_reason = "turn_limit"
                        else:
                            if not response_message.tool_calls:
                                if response_message.content and "to=functions." in response_message.content and "<|call|>" in response_message.content:
                                    pattern = re.compile(
                                        r"to=functions\.(?P<name>\w+)[\s\S]*?<\|message\|>(?P<args>.*?)\s*<\|call\|>",
                                        re.DOTALL,
                                    )
                                    match = pattern.search(response_message.content)
                                    if match:
                                        tool_name = match.group("name")
                                        tool_args_str = match.group("args").strip()
                                        parsed_args = _safe_parse_arguments(tool_args_str)
                                        tool_args_str = json.dumps(parsed_args)
                                        function_obj = Function(name=tool_name, arguments=tool_args_str)
                                        tool_call = ChatCompletionMessageToolCall(
                                            id=f"call_{uuid.uuid4().hex}",
                                            function=function_obj,
                                            type="function",
                                        )
                                        response_message.tool_calls = [tool_call]
                                        response_message.content = None
                                    else:
                                        logging.warning(
                                            "Branch %s: received malformed tool call and failed to repair.",
                                            branch.branch_id,
                                        )
                            if response_message.tool_calls:
                                branch.tool_calls = response_message.tool_calls
                                branch.messages.append(response_message.model_dump())
                                branch.status = "in_flight_tool"
                                asyncio.create_task(handle_tool_calls(branch))
                            else:
                                branch.status = "completed"
                    else:
                        branch.messages.append(response_message.model_dump())
                        branch.status = "completed"

            await asyncio.sleep(0.05)

        for branch in manager.branches.values():
            branch_data = {
                    "turn": turn + 1,
                    "messages": branch.messages,
                    "finish_reason": branch.finish_reason,
                    "tool_executions": branch.tool_executions,
            }
            final_results_by_example[branch.example_index]["responses"].append(branch_data)
            completed_example_indices.add(branch.example_index)

    logging.info("Aggregating results and writing to %s", output_json_path)
    os.makedirs(os.path.dirname(output_json_path), exist_ok=True)

    saved_results = []
    for index in sorted(final_results_by_example.keys()):
        example = example_lookup[index]
        aggregated = final_results_by_example[index]
        final_assistant = None
        if aggregated["responses"]:
            last_messages = aggregated["responses"][-1].get("messages", [])
            for msg in reversed(last_messages):
                if msg.get("role") == "assistant":
                    final_assistant = msg
                    break
        saved_results.append(
            {
            "index": index,
                "dataset_identifier": example.get("dataset_identifier"),
                "task_description": example.get("task_description"),
                "objectives": example.get("objectives"),
                "responses": aggregated["responses"],
                "final_assistant_message": final_assistant,
                "tool_usage_count": sum(len(r.get("tool_executions", [])) for r in aggregated["responses"]),
            }
        )

    with open(output_json_path, "w", encoding="utf-8") as f:
        json.dump(saved_results, f, ensure_ascii=False, indent=4, cls=NumpyEncoder)

    logging.info("Run completed. Total examples: %s", len(saved_results))

