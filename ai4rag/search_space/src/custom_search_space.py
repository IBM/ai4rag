# -----------------------------------------------------------------------------
# Copyright IBM Corp. 2026
# SPDX-License-Identifier: Apache-2.0
# -----------------------------------------------------------------------------
"""Grouped scalar overrides for remote RAG requests."""

from copy import deepcopy
from decimal import Decimal
from fractions import Fraction
from itertools import product
from typing import Any, Self

from ai4rag.search_space.src.endpoint_config import validate_endpoint_config, validate_json, validate_override
from ai4rag.search_space.src.json_pointer import replace, resolve

type Scalar = str | int | float | bool


def _scalar_type(value: Any) -> type | None:
    if type(value) in (int, float):
        return float
    return type(value) if isinstance(value, (bool, str)) else None


def _choices(pointer: str, spec: Any, original: Any) -> list[Scalar]:
    validate_json(spec, pointer)
    if isinstance(spec, dict):
        if set(spec) != {"min", "max", "step"} or any(_scalar_type(v) != float for v in spec.values()):
            raise ValueError(f"{pointer}: range requires numeric min, max, and step.")
        # Exact decimal inputs, including when the bounds span more than 28 digits.
        start, stop, step = (Fraction(Decimal(str(spec[k]))) for k in ("min", "max", "step"))
        if start > stop or step <= 0:
            raise ValueError(f"{pointer}: range requires ordered bounds and a positive step.")
        values = []
        while start <= stop:
            values.append(int(start) if start.denominator == 1 else float(start))
            start += step
    else:
        values = spec if isinstance(spec, list) else [spec]
    target_type = _scalar_type(original)
    if not values or target_type is None or any(_scalar_type(v) != target_type for v in values):
        raise ValueError(f"{pointer}: choices must be nonempty and match the target scalar type.")
    return values


class CustomSearchSpace:
    """Compile the union of independent candidate groups against a fixed request.

    Parameters
    ----------
    endpoint_config : dict
        Protocol, base request, optional name, and HTTP JSON mappings.
    search_space_config : dict
        Ordered candidate sets mapping request-relative pointers to choices.
    """

    def __init__(self, endpoint_config: dict, search_space_config: dict) -> None:
        validate_endpoint_config(endpoint_config)
        if not isinstance(search_space_config, dict) or set(search_space_config) != {"candidate_sets"}:
            raise ValueError("/candidate_sets: expected a grouped search space.")
        groups = search_space_config["candidate_sets"]
        if not isinstance(groups, list) or not groups or any(not isinstance(group, dict) for group in groups):
            raise ValueError("/candidate_sets: expected a nonempty list of objects.")
        self._endpoint = deepcopy(endpoint_config)
        self._groups = deepcopy(groups)
        base = self._endpoint["request"]
        pointers = {key for group in groups for key in group}
        if not all(isinstance(key, str) for key in pointers):
            raise ValueError("/candidate_sets: expected JSON Pointer keys.")
        defaults = {pointer: resolve(base, pointer) for pointer in sorted(pointers)}
        for pointer, value in defaults.items():
            if _scalar_type(value) is None:
                raise ValueError(f"{pointer}: target must be a string, number, or boolean.")
            validate_override(self._endpoint, pointer)
        self._baseline = defaults if {} in groups else None
        self._combinations = self._compile(groups, defaults)

    def _compile(self, groups: list[dict], defaults: dict) -> list[dict]:
        combinations = []
        seen = set()
        for group in groups:
            keys = sorted(group)
            choices = [_choices(key, group[key], defaults[key]) for key in keys]
            for values in product(*choices):
                combination = defaults | dict(zip(keys, values))
                identity = tuple(combination.values())
                if identity not in seen:
                    request = self._apply(combination)
                    validate_endpoint_config(self._endpoint | {"request": request})
                    combinations.append(combination)
                    seen.add(identity)
        return combinations

    @property
    def endpoint_config(self) -> dict:
        """Return an independent copy of the validated endpoint configuration."""
        return deepcopy(self._endpoint)

    @property
    def combinations(self) -> list[dict]:
        """All distinct configurations in stable first-seen order."""
        return [row.copy() for row in self._combinations]

    @property
    def max_combinations(self) -> int:
        """Number of distinct effective requests."""
        return len(self._combinations)

    @property
    def baseline(self) -> dict | None:
        """Return the original combination when an explicit baseline was requested."""
        return None if self._baseline is None else self._baseline.copy()

    def _apply(self, combination: dict) -> dict:
        request = deepcopy(self._endpoint["request"])
        for pointer, value in combination.items():
            replace(request, pointer, value)
        return request

    def build_request(self, combination: dict) -> dict:
        """Build a fresh request from the canonical optimizer row."""
        for row in self._combinations:
            if row == combination and all(_scalar_type(v) == _scalar_type(combination[k]) for k, v in row.items()):
                return self._apply(row)
        raise ValueError("Unknown candidate combination.")

    def to_dict(self) -> dict:
        """Serialize the grouped space, preserving baseline intent."""
        return {
            "endpoint_config": self.endpoint_config,
            "search_space_config": {"candidate_sets": deepcopy(self._groups)},
        }

    @classmethod
    def from_dict(cls, report: dict) -> Self:
        """Restore and revalidate a grouped search-space report."""
        return cls(report["endpoint_config"], report["search_space_config"])
