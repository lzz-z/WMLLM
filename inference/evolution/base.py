from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional


@dataclass
class Item:
    """Container for a single molecule and its evaluation metadata."""

    value: str
    property_list: List[str]
    total: Optional[float] = None
    scores: Optional[List[float]] = None
    properties: Optional[Dict[str, Any]] = None
    constraints: Optional[Dict[str, Any]] = None
    raw_payload: Dict[str, Any] = field(default_factory=dict)

    def assign_from_evaluation(self, details: Dict[str, Any]) -> None:
        """Populate cached attributes from an evaluater tool payload."""
        self.raw_payload = details
        self.properties = details.get("raw_scores") or details.get("original_results")
        transformed = details.get("normalized_scores") or details.get("transformed_results")
        if transformed:
            self.scores = [transformed.get(obj) for obj in self.property_list]
        self.total = details.get("overall") or details.get("overall_score")
        if "constraint_results" in details:
            self.constraints = details["constraint_results"]


class ItemFactory:
    """Factory for creating items pre-configured with the active property list."""

    def __init__(self, property_list: Iterable[str]):
        self.property_list = list(property_list)

    def create(self, value: str) -> Item:
        return Item(value=value, property_list=self.property_list)


class HistoryBuffer:
    """Tracks prompts, generations, and responses during the evolution process."""

    def __init__(self) -> None:
        self.prompts: List[Any] = []
        self.generations: List[Any] = []
        self.responses: List[Any] = []
        self.new_items: List[Item] = []
        self.invalid_smiles: List[str] = []

    def push(self, prompts: Any, generation: Any, responses: Any) -> None:
        self.prompts.append(prompts)
        self.generations.append(generation)
        self.responses.append(responses)

    def record_items(self, items: Iterable[Item]) -> None:
        self.new_items.extend(items)

    def record_invalid(self, smiles_list: Iterable[str]) -> None:
        self.invalid_smiles.extend(smiles_list)

