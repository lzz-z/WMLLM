from __future__ import annotations

from collections import defaultdict
from typing import Any, Dict, Iterable, List

import torch

from verl import DataProto
from verl.workers.reward_manager import register
from verl.workers.reward_manager.abstract import AbstractRewardManager


def _to_python(obj: Any) -> Any:
    """Best-effort conversion of numpy/object containers into Python dicts."""
    if isinstance(obj, dict):
        return obj
    if hasattr(obj, "item"):
        try:
            extracted = obj.item()
            if isinstance(extracted, dict):
                return extracted
        except Exception:  # noqa: BLE001
            return {}
    return {}


@register("molecule")
class MoleculeRewardManager(AbstractRewardManager):
    """Reward manager that consumes tool rewards emitted by molecule_evaluator."""

    def __init__(
        self,
        tokenizer: Any,
        num_examine: int,
        compute_score: Any = None,
        reward_fn_key: str = "data_source",
        tool_name: str = "molecule_evaluator",
        reward_field: str = "reward_scores",
        **_: Any,
    ) -> None:
        self.tokenizer = tokenizer
        self.num_examine = num_examine
        self.compute_score = compute_score  # kept for API parity
        self.reward_fn_key = reward_fn_key
        self.tool_name = tool_name
        self.reward_field = reward_field
        self._printed = 0

    def __call__(self, data: DataProto, return_dict: bool = False) -> torch.Tensor | Dict[str, Any]:
        if "rm_scores" in data.batch:
            rm_scores = data.batch["rm_scores"]
            return {"reward_tensor": rm_scores} if return_dict else rm_scores

        responses = data.batch["responses"]
        attention_mask = data.batch["attention_mask"]
        prompts = data.batch["prompts"]
        prompt_len = prompts.shape[-1]
        valid_response_lengths = attention_mask[:, prompt_len:].sum(dim=-1)

        reward_tensor = torch.zeros_like(responses, dtype=torch.float32)
        reward_extra_info: Dict[str, List[float]] = defaultdict(list)

        reward_entries = data.non_tensor_batch.get(self.reward_field)
        if reward_entries is None:
            raise KeyError(f"'{self.reward_field}' missing in non_tensor_batch; cannot compute rewards.")

        if hasattr(reward_entries, "tolist"):
            reward_entries = reward_entries.tolist()

        data_sources: Iterable[Any]
        if self.reward_fn_key in data.non_tensor_batch:
            sources = data.non_tensor_batch[self.reward_fn_key]
            data_sources = sources.tolist() if hasattr(sources, "tolist") else list(sources)
        else:
            data_sources = [""] * len(data)

        for idx in range(len(data)):
            score_dict = _to_python(reward_entries[idx])
            reward = float(score_dict.get(self.tool_name, 0.0))
            response_len = int(valid_response_lengths[idx].item())
            if response_len > 0:
                reward_tensor[idx, response_len - 1] = reward
            reward_extra_info["tool_reward"].append(reward)

            if self._printed < self.num_examine:
                prompt_ids = prompts[idx]
                prompt_valid = int(attention_mask[idx, :prompt_len].sum().item())
                response_ids = responses[idx, :response_len]
                prompt_str = self.tokenizer.decode(prompt_ids[-prompt_valid:], skip_special_tokens=True)
                response_str = self.tokenizer.decode(response_ids, skip_special_tokens=True)
                print("[prompt]", prompt_str)
                print("[response]", response_str)
                print("[reward]", reward)
                if idx < len(data_sources):
                    print("[data_source]", data_sources[idx])
                self._printed += 1

        if return_dict:
            return {"reward_tensor": reward_tensor, "reward_extra_info": reward_extra_info}
        return reward_tensor

