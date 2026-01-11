from __future__ import annotations

import asyncio
import json
import random
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple

import numpy as np

from ..infer.inference import run_inference_batch
from ..infer.tool import evaluater
from .base import HistoryBuffer, Item, ItemFactory
from .config import EvolutionConfig
from .metrics import compute_diversity, compute_hypervolume, top_auc, to_serializable


def _dominates(ind1: Item, ind2: Item) -> bool:
    if ind1.scores is None or ind2.scores is None:
        return False
    not_worse_in_all = True
    strictly_better_in_one = False
    for x, y in zip(ind1.scores, ind2.scores):
        if x > y:
            not_worse_in_all = False
        if x < y:
            strictly_better_in_one = True
    return not_worse_in_all and strictly_better_in_one


def _fast_non_dominated_sort(population: List[Item]) -> List[List[int]]:
    fronts: List[List[int]] = [[]]
    S: List[List[int]] = [[] for _ in population]
    n = [0 for _ in population]
    for p_idx, p in enumerate(population):
        S[p_idx] = []
        n[p_idx] = 0
        for q_idx, q in enumerate(population):
            if p_idx == q_idx:
                continue
            if _dominates(p, q):
                S[p_idx].append(q_idx)
            elif _dominates(q, p):
                n[p_idx] += 1
        if n[p_idx] == 0:
            fronts[0].append(p_idx)
    i = 0
    while fronts[i]:
        next_front: List[int] = []
        for p_idx in fronts[i]:
            for q_idx in S[p_idx]:
                n[q_idx] -= 1
                if n[q_idx] == 0:
                    next_front.append(q_idx)
        i += 1
        fronts.append(next_front)
    fronts.pop()
    return fronts


def _crowding_distance_assignment(front: List[int], population: List[Item]) -> List[float]:
    distances = [0.0 for _ in front]
    if not front:
        return distances
    num_objectives = len(population[front[0]].scores or [])
    if num_objectives == 0:
        return distances

    for m in range(num_objectives):
        front_sorted = sorted(front, key=lambda idx: population[idx].scores[m])  # type: ignore[index]
        distances[front.index(front_sorted[0])] = float("inf")
        distances[front.index(front_sorted[-1])] = float("inf")
        min_value = population[front_sorted[0]].scores[m]  # type: ignore[index]
        max_value = population[front_sorted[-1]].scores[m]  # type: ignore[index]
        if np.isclose(max_value, min_value):
            continue
        for i in range(1, len(front_sorted) - 1):
            prev_score = population[front_sorted[i - 1]].scores[m]  # type: ignore[index]
            next_score = population[front_sorted[i + 1]].scores[m]  # type: ignore[index]
            distances[front.index(front_sorted[i])] += (next_score - prev_score) / (max_value - min_value)
    return distances


def _so_selection(population: List[Item], pop_size: int) -> List[Item]:
    sorted_items = sorted(
        population,
        key=lambda item: item.total if item.total is not None else float("-inf"),
        reverse=True,
    )
    return sorted_items[:pop_size]


def nsga2_so_selection(population: List[Item], pop_size: int) -> List[Item]:
    usable = [item for item in population if item.total is not None and item.scores is not None]
    if len(usable) < pop_size:
        return _so_selection(population, pop_size)
    if pop_size >= len(usable):
        return list(usable)
    half_size = max(1, pop_size // 2)
    next_population = _so_selection(usable, half_size)
    selected_values = {item.value for item in next_population}
    fronts = _fast_non_dominated_sort(usable)
    for front in fronts:
        if len(next_population) >= pop_size:
            break
        candidates = [usable[idx] for idx in front]
        distances = _crowding_distance_assignment(front, usable)
        paired = sorted(
            zip(candidates, distances),
            key=lambda pair: (pair[1], pair[0].total if pair[0].total is not None else float("-inf")),
            reverse=True,
        )
        for candidate, _ in paired:
            if len(next_population) >= pop_size:
                break
            if candidate.value in selected_values:
                continue
            next_population.append(candidate)
            selected_values.add(candidate.value)
    if len(next_population) < pop_size:
        fallback = _so_selection(usable, pop_size)
        for item in fallback:
            if len(next_population) >= pop_size:
                break
            if item.value not in selected_values:
                next_population.append(item)
                selected_values.add(item.value)
    return next_population


class EvolutionEngine:
    """Coordinates an evolutionary search loop using the multi-turn tool pipeline."""

    def __init__(self, config: EvolutionConfig, api_key: str):
        self.config = config
        self.api_key = api_key
        self.history = HistoryBuffer()
        self.template_example = self._load_template(config.template_path)
        objectives = config.objectives or self.template_example.get("objectives", [])
        self.property_names = [entry["name"] for entry in objectives]
        self.item_factory = ItemFactory(self.property_names)
        initial_candidates = self._initialize_population()
        self.candidate_pool = list(initial_candidates)
        self.population = self._select_population(self.candidate_pool)
        self.known_smiles = {item.value for item in self.candidate_pool}
        self.generated_new = len(self.candidate_pool)
        self.round_index = 0
        timestamp = config.timestamp or time.strftime("%Y%m%d_%H%M%S", time.localtime())
        self.timestamp = timestamp
        self.save_dir = config.save_dir / f"{config.experiment_name}_{timestamp}"
        self.save_dir.mkdir(parents=True, exist_ok=True)
        self.cal_div = getattr(self.config, "cal_div", False)
        self.mol_buffer: List[Tuple[Item, int]] = []
        self.generated_num = 0
        self.invalid_total = 0
        self.repeated_total = 0
        self.llm_calls = 0
        self.input_tokens = 0
        self.output_tokens = 0
        self.start_time = time.time()
        self.time_step = 0
        self.results_log: Dict[str, Any] = {"results": []}
        self.metrics_output_path = self._build_metrics_output_path()
        self._final_logged = False
        self.history.record_items(self.candidate_pool)
        self._initialize_logging()

    @staticmethod
    def _load_template(path: Path) -> Dict:
        with open(path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        if isinstance(payload, list):
            return payload[0]
        return payload

    def _initialize_population(self) -> List[Item]:
        if self.config.initial_population:
            items = self._load_initial_population(self.config.initial_population)
        else:
            items = self._bootstrap_population()
        if not items:
            raise ValueError("No initial population defined in template.")
        return items

    def _load_initial_population(self, init_cfg) -> List[Item]:
        with open(init_cfg.file, "r", encoding="utf-8") as f:
            payload = json.load(f)
        smiles_list = payload.get(init_cfg.key)
        if not isinstance(smiles_list, list) or not smiles_list:
            raise ValueError(f"Initial population key '{init_cfg.key}' not found in {init_cfg.file}")
        if init_cfg.limit:
            smiles_list = smiles_list[: init_cfg.limit]
        evaluated = self._evaluate_smiles(smiles_list)
        evaluated.sort(key=lambda it: it.total or float("-inf"), reverse=True)
        return evaluated

    def _select_population(self, candidates: Sequence[Item]) -> List[Item]:
        target_size = self.config.population.population_size
        candidate_list = list(candidates)
        filtered = [item for item in candidate_list if item.total is not None and item.scores is not None]
        if len(filtered) < target_size:
            fallback = [item for item in candidate_list if item.total is not None]
            if not fallback:
                return candidate_list[:target_size]
            if len(fallback) <= target_size:
                return list(fallback)
            return _so_selection(fallback, target_size)
        if len(filtered) <= target_size:
            return list(filtered)
        return nsga2_so_selection(filtered, target_size)

    def _evaluate_smiles(self, smiles_list: Sequence[str]) -> List[Item]:
        if not smiles_list:
            return []
        objectives = self.config.objectives or self.template_example.get("objectives", [])

        async def _run() -> List[Item]:
            results: List[Item] = []
            for sm in smiles_list:
                stdout, metadata = await evaluater(
                    smiles=[sm],
                    stdin_data={"objectives": objectives},
                )
                details = metadata.get("details") or {}
                if details.get("log", {}).get("invalid_num"):
                    continue
                for entry in details.get("results") or []:
                    item = self.item_factory.create(entry.get("smiles", sm))
                    item.assign_from_evaluation(entry)
                    results.append(item)
            return results

        return asyncio.run(_run())

    def _bootstrap_population(self) -> List[Item]:
        initial_data = self.template_example.get("initial_population", [])
        evaluation_lookup = (
            self.template_example.get("tool_context", {})
            .get("evaluation_lookup", {})
        )
        population: List[Item] = []
        for entry in initial_data:
            item = self.item_factory.create(entry["smiles"])
            eval_details = evaluation_lookup.get(entry["smiles"], {})
            payload = {
                "raw_scores": eval_details.get("properties") or entry.get("properties"),
                "normalized_scores": None,
                "overall": eval_details.get("overall_score"),
                "constraint_results": eval_details.get("constraints"),
            }
            item.assign_from_evaluation(payload)
            population.append(item)
        return population

    def select_parents(self) -> List[Sequence[Item]]:
        """Select parent groups based on the current population ranking."""
        parent_group_size = self.config.population.parents_per_prompt
        prompts_per_round = self.config.population.prompts_per_round
        active_pool = [item for item in self.population if item.total is not None]
        if not active_pool:
            active_pool = list(self.population)
        if not active_pool:
            return []
        groups: List[Sequence[Item]] = []
        for _ in range(prompts_per_round):
            if len(active_pool) >= parent_group_size:
                group = tuple(random.sample(active_pool, parent_group_size))
            else:
                group = tuple(random.choices(active_pool, k=parent_group_size))
            groups.append(group)
        return groups

    def _build_example(self, parents: Sequence[Item], identifier: str) -> Dict:
        def serialize_item(item: Item) -> Dict:
            payload = {
                "smiles": item.value,
            }
            if item.properties:
                payload["properties"] = item.properties
            return payload

        evaluation_lookup = {
            item.value: {
                "properties": item.properties or {},
                "overall_score": item.total,
            }
            for item in parents
        }

        example = {
            "dataset_identifier": identifier,
            "task_description": self.config.task_description
            or self.template_example.get("task_description", ""),
            "objectives": self.config.objectives or self.template_example.get(
                "objectives", []
            ),
            "initial_population": [serialize_item(it) for it in parents],
            "recommended_candidates": [],
            "tool_context": {
                "evaluation_lookup": evaluation_lookup,
                "objectives": self.property_names,
            },
        }
        return example

    def _build_dataset(self, parent_groups: List[Sequence[Item]]) -> Path:
        examples = []
        for idx, group in enumerate(parent_groups):
            identifier = f"{self.config.experiment_name}_round{self.round_index}_prompt{idx}"
            examples.append(self._build_example(group, identifier))

        dataset_path = self.save_dir / f"dataset_round{self.round_index}.json"
        with open(dataset_path, "w", encoding="utf-8") as f:
            json.dump(examples, f, ensure_ascii=False, indent=2)
        return dataset_path

    async def _invoke_generation(self, dataset_path: Path, output_path: Path) -> None:
        await run_inference_batch(
            model_name=self.config.model.name,
            model_url=self.config.model.base_url or "",
            api_key=self.api_key,
            sandbox_urls=self.config.model.sandbox_urls,
            parquet_file_path=str(dataset_path),
            source=None,
            mape_threshold=0.0,
            num_turns=1,
            top_k=1,
            output_json_path=str(output_path),
            max_assistant_turns=self.config.inference.max_assistant_turns,
            model_max_parallel=self.config.concurrency.model_max_parallel,
            tool_max_parallel=self.config.concurrency.tool_max_parallel,
        )

    def _parse_results(self, output_path: Path) -> Tuple[List[Item], int, int, int, int, int]:
        if not output_path.exists():
            return [], 0, 0, 0, 0, 0
        with open(output_path, "r", encoding="utf-8") as f:
            payload = json.load(f)

        new_items: List[Item] = []
        invalid_total = 0
        repeated_total = 0
        assistant_messages = 0
        prompt_tokens = 0
        completion_tokens = 0

        for example in payload:
            for response in example.get("responses", []):
                for message in response.get("messages", []):
                    if message.get("role") == "assistant":
                        assistant_messages += 1
                        usage = message.get("usage") or {}
                        prompt_tokens += usage.get("prompt_tokens", 0)
                        completion_tokens += usage.get("completion_tokens", 0)
                tool_execs = response.get("tool_executions", [])
                for exec_meta in tool_execs:
                    if exec_meta.get("tool_name") != "evaluater":
                        continue
                    details = exec_meta.get("details") or {}
                    log_info = details.get("log") or {}
                    invalid_total += log_info.get("invalid_num", 0)
                    repeated_total += log_info.get("repeated_num", 0)
                    for result in details.get("results") or []:
                        smiles = result.get("smiles")
                        if not smiles or smiles in self.known_smiles:
                            continue
                        item = self.item_factory.create(smiles)
                        item.assign_from_evaluation(result)
                        new_items.append(item)
                        self.known_smiles.add(smiles)
        return new_items, invalid_total, repeated_total, assistant_messages, prompt_tokens, completion_tokens

    def _update_population(self, new_items: Iterable[Item]) -> None:
        self.candidate_pool.extend(new_items)
        self.population = self._select_population(self.candidate_pool)

    def run_round(self) -> bool:
        parents = self.select_parents()
        if not parents:
            return False
        dataset_path = self._build_dataset(parents)
        output_path = self.save_dir / f"results_round{self.round_index}.json"

        asyncio.run(self._invoke_generation(dataset_path, output_path))
        (
            new_items,
            invalid,
            repeated,
            assistant_messages,
            prompt_tokens,
            completion_tokens,
        ) = self._parse_results(output_path)
        self._update_generation_stats(
            new_items=new_items,
            invalid=invalid,
            repeated=repeated,
            assistant_messages=assistant_messages,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
        )

        if not new_items:
            print(
                f"[Round {self.round_index}] parents: {len(parents)}, "
                "no new valid molecules generated. Stopping."
            )
            self._log_generation(finish=True)
            return False

        self.history.record_items(new_items)
        self._update_population(new_items)
        self.generated_new += len(new_items)

        budget = self.config.population.evaluation_budget
        self.round_index += 1
        self.time_step = self.round_index
        self._log_generation()

        best_total = self.population[0].total if self.population else None
        best_total_str = f"{best_total:.6f}" if best_total is not None else "nan"
        summary_line = (
            "[Round %d] parents=%d, new_items=%d, invalid=%d, repeated=%d, "
            "best_total=%s, total_generated=%d"
            % (
                self.round_index,
                len(parents),
                len(new_items),
                invalid,
                repeated,
                best_total_str,
                self.generated_new,
            )
        )
        print(summary_line, flush=True)

        return self.generated_new < budget

    def run(self) -> None:
        while self.run_round():
            pass
        if not self._final_logged:
            self._log_generation(finish=True)
        self._save_summary()

    def _save_summary(self) -> None:
        summary_path = self.save_dir / f"summary_{self.config.save_suffix or 'latest'}.json"
        payload = {
            "experiment": self.config.experiment_name,
            "description": self.config.description,
            "total_generated": self.generated_new,
            "population": [
                {
                    "smiles": item.value,
                    "overall": item.total,
                    "properties": item.properties,
                }
                for item in self.population
            ],
        }
        with open(summary_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)

    def _build_metrics_output_path(self) -> Path:
        property_part = "_".join(self.property_names) if self.property_names else "properties"
        suffix_part = self.config.save_suffix or "run"
        file_name = f"{property_part}_{suffix_part}_{self.timestamp}.json"
        return self.save_dir.parent / file_name

    def _initialize_logging(self) -> None:
        if not self.candidate_pool:
            return
        for item in self.candidate_pool:
            if item.total is None:
                continue
            self.mol_buffer.append((item, len(self.mol_buffer) + 1))
        self.generated_num = len(self.mol_buffer)
        if "params" not in self.results_log:
            self.results_log["params"] = self._config_to_serializable()
        self.time_step = 0
        self._log_generation()

    def _update_generation_stats(
        self,
        new_items: Sequence[Item],
        invalid: int,
        repeated: int,
        assistant_messages: int,
        prompt_tokens: int,
        completion_tokens: int,
    ) -> None:
        self.invalid_total += invalid
        self.repeated_total += repeated
        generated_this_round = len(new_items) + invalid + repeated
        if generated_this_round:
            self.generated_num += generated_this_round
        self.llm_calls += assistant_messages
        self.input_tokens += prompt_tokens
        self.output_tokens += completion_tokens
        for item in new_items:
            if item.total is None:
                continue
            self.mol_buffer.append((item, len(self.mol_buffer) + 1))

    def _log_generation(self, finish: bool = False) -> None:
        if not self.mol_buffer:
            return
        valid_entries = [entry for entry in self.mol_buffer if entry[0].total is not None]
        if not valid_entries:
            return
        valid_items = sorted((entry[0] for entry in valid_entries), key=lambda it: it.total, reverse=True)
        if not valid_items:
            return

        top100 = valid_items[:100]
        top10 = top100[:10]
        avg_top1 = top10[0].total if top10 else 0.0
        avg_top10 = float(np.mean([item.total for item in top10])) if top10 else 0.0
        avg_top100 = float(np.mean([item.total for item in top100])) if top100 else 0.0

        hv_scores = np.array([item.scores for item in top100 if item.scores is not None])
        hypervolume = compute_hypervolume(hv_scores) if hv_scores.size else 0.0
        diversity = (
            compute_diversity([item.value for item in top100])
            if self.cal_div
            else 0.0
        )

        budget = self.config.population.evaluation_budget
        auc1 = top_auc(self.mol_buffer, 1, finish=finish, freq_log=100, max_oracle_calls=budget)
        auc10 = top_auc(self.mol_buffer, 10, finish=finish, freq_log=100, max_oracle_calls=budget)
        auc100 = top_auc(self.mol_buffer, 100, finish=finish, freq_log=100, max_oracle_calls=budget)

        denom = self.generated_num + 1e-6
        uniqueness = 1 - (self.repeated_total / denom)
        validity = 1 - (self.invalid_total / denom)

        result_entry = {
            "all_unique_moles": len(self.known_smiles),
            "llm_calls": self.llm_calls,
            "Uniqueness": uniqueness,
            "Validity": validity,
            "Training_step": self.time_step,
            "avg_top1": avg_top1 if avg_top1 is not None else 0.0,
            "avg_top10": avg_top10,
            "avg_top100": avg_top100,
            "top1_auc": auc1,
            "top10_auc": auc10,
            "top100_auc": auc100,
            "hypervolume": hypervolume,
            "div": diversity,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "generated_num": self.generated_num,
            "running_time[s]": time.time() - self.start_time,
        }
        self.results_log.setdefault("results", []).append(result_entry)
        if finish:
            self._final_logged = True
        self._write_metrics_file()

    def _write_metrics_file(self) -> None:
        if not self.metrics_output_path:
            return
        self.metrics_output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.metrics_output_path, "w", encoding="utf-8") as f:
            json.dump(to_serializable(self.results_log), f, ensure_ascii=False, indent=4)

    def _config_to_serializable(self) -> Dict[str, Any]:
        def _convert(obj: Any):
            if isinstance(obj, Path):
                return str(obj)
            if isinstance(obj, list):
                return [_convert(v) for v in obj]
            if isinstance(obj, dict):
                return {k: _convert(v) for k, v in obj.items()}
            return obj

        return _convert(asdict(self.config))

