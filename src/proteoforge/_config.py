"""Frozen configuration for ProteoForge pipelines."""

from __future__ import annotations

import json
import operator
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field, replace
from numbers import Real
from pathlib import Path
from typing import Any, Literal, Self, SupportsIndex

from proteoforge._exceptions import ProteoForgeIOError, ProteoForgeValidationError
from proteoforge.types import ColumnMap, DesignTable

ModelName = Literal["rlm", "wls"]
CutMethod = Literal["hybrid_outlier", "fixed_count", "elbow"]
CenteringMethod = Literal["control", "grand_mean"]

_VALID_MODELS: frozenset[str] = frozenset({"rlm", "wls"})


def _whole_number(value: object) -> int | None:
    """
    Return ``value`` as an integer, or None when it is not a whole number.

    A number with a fraction is not rounded, and true and false are not 1 and
    0: either would run the analysis under a setting the file does not state.
    """
    if isinstance(value, bool):
        return None
    if isinstance(value, float):
        return int(value) if value.is_integer() else None
    if isinstance(value, str):
        try:
            return int(value)
        except ValueError:
            return None
    # int, and the integer types of NumPy.
    return operator.index(value) if isinstance(value, SupportsIndex) else None


def _optional_int(value: object) -> int | None:
    if value is None:
        return None
    number = _whole_number(value)
    if number is None:
        msg = f"cluster_max_clusters must be an integer or null, got {value!r}."
        raise ProteoForgeValidationError(msg)
    return number


def _as_int(data: dict[str, Any], key: str, default: int) -> int:
    value = data.get(key, default)
    number = _whole_number(value)
    if number is None:
        msg = f"Config value '{key}' must be an integer, got {value!r}."
        raise ProteoForgeValidationError(msg)
    return number


def _as_float(data: dict[str, Any], key: str, default: float) -> float:
    value = data.get(key, default)
    msg = f"Config value '{key}' must be a number, got {value!r}."
    # float() would read true and false as 1 and 0.
    if isinstance(value, bool):
        raise ProteoForgeValidationError(msg)
    try:
        return float(value)
    except (TypeError, ValueError):
        raise ProteoForgeValidationError(msg) from None


def _is_one_of(value: object, names: frozenset[str]) -> bool:
    """Whether ``value`` is one of ``names``; a list or a mapping is not."""
    # The type is checked first: an unhashable value cannot be looked up.
    return isinstance(value, str) and value in names


def _as_bool(data: dict[str, Any], key: str, default: bool) -> bool:
    # bool() would turn any non-empty text, "false" included, into True.
    value = data.get(key, default)
    if not isinstance(value, bool):
        msg = f"Config value '{key}' must be true or false, got {value!r}."
        raise ProteoForgeValidationError(msg)
    return value


def _as_name(value: object, what: str) -> str:
    """
    Return a condition name or a sample ID as text.

    A number is taken as its text. A null becomes the empty name, which the
    configuration refuses. True, false, a list, or a mapping is refused: a
    sample ID is text in the peptide table.
    """
    msg = f"{what} must be text, got {value!r}."
    if value is None:
        return ""
    if isinstance(value, bool):
        raise ProteoForgeValidationError(msg)
    if isinstance(value, str):
        return value
    if isinstance(value, Real):
        return str(value)
    raise ProteoForgeValidationError(msg)


def _as_column_map(value: object) -> ColumnMap:
    if isinstance(value, ColumnMap):
        return value
    names = sorted(ColumnMap.__dataclass_fields__)
    if not isinstance(value, dict):
        msg = (
            "column_map must be a mapping from ProteoForge column names to the "
            f"names in your table, got {type(value).__name__}. Keys: {names}."
        )
        raise ProteoForgeValidationError(msg)
    unknown = sorted(str(key) for key in value if key not in names)
    if unknown:
        msg = f"column_map has unknown key(s) {unknown}. Keys: {names}."
        raise ProteoForgeValidationError(msg)
    return ColumnMap(**{key: str(name) for key, name in value.items()})


_VALID_CENTERING: frozenset[str] = frozenset({"control", "grand_mean"})
_VALID_LINKAGE_METHODS: frozenset[str] = frozenset({"ward"})
_VALID_CUT_STRATEGIES: frozenset[str] = frozenset(
    {"hybrid_outlier", "fixed_count", "elbow"}
)


@dataclass(frozen=True)
class Config:
    """
    Immutable pipeline configuration.

    The experimental design is embedded in ``conditions``: each key is a
    condition label and each value lists the sample IDs to include. Only
    samples listed here are used; extra samples present in the peptide table
    are dropped. ``control_condition`` must be one of the condition keys.

    ``centering`` says what each peptide is centered on after the per-sample
    z-score: ``"control"``, the mean of its control samples, or
    ``"grand_mean"``, the mean of its condition means, for a design without
    a control. With ``"grand_mean"`` the results do not depend on which
    condition ``control_condition`` names.
    """

    control_condition: str
    conditions: dict[str, tuple[str, ...]]
    min_peptides: int = 4
    input_is_log2: bool = False
    column_map: ColumnMap = field(default_factory=ColumnMap)
    model: ModelName = "rlm"
    fdr: float = 0.001
    linkage: str = "ward"
    cut: CutMethod = "hybrid_outlier"
    cluster_min_clusters: int = 1
    cluster_max_clusters: int | None = None
    fixed_n_clusters: int = 2
    hybrid_outlier_threshold: float = 0.05
    cluster_min_peptides: int = 2
    n_jobs: int = -1
    wls_biological_weight: float = 0.5
    correction_within: str = "bonferroni"
    correction_global: str = "fdr_bh"
    centering: CenteringMethod = "control"

    def __post_init__(self) -> None:
        if not self.control_condition.strip():
            msg = "control_condition must be a non-empty string."
            raise ProteoForgeValidationError(msg)
        if not self.conditions:
            msg = (
                "conditions must list at least one condition with sample IDs. "
                "Example: conditions: {day1: [S1, S2], day3: [S3, S4]}"
            )
            raise ProteoForgeValidationError(msg)
        if self.control_condition not in self.conditions:
            valid = sorted(self.conditions)
            msg = (
                f"control_condition '{self.control_condition}' is not a key in "
                f"conditions. Valid condition keys: {valid}."
            )
            raise ProteoForgeValidationError(msg)
        if len(self.conditions) < 2:
            msg = "conditions must include at least two condition keys."
            raise ProteoForgeValidationError(msg)

        seen_samples: set[str] = set()
        for condition, samples in self.conditions.items():
            if not condition.strip():
                msg = "Condition keys in conditions must be non-empty strings."
                raise ProteoForgeValidationError(msg)
            if len(samples) < 2:
                msg = (
                    f"Condition '{condition}' lists fewer than 2 samples "
                    f"({len(samples)}). Add replicates in config.conditions."
                )
                raise ProteoForgeValidationError(msg)
            for index, sample in enumerate(samples):
                if not str(sample).strip():
                    msg = f"Condition '{condition}' contains an empty sample ID."
                    raise ProteoForgeValidationError(msg)
                if sample in samples[:index]:
                    msg = (
                        f"Sample '{sample}' is listed twice in condition '{condition}'."
                    )
                    raise ProteoForgeValidationError(msg)
                if sample in seen_samples:
                    msg = (
                        f"Sample '{sample}' appears in more than one condition. "
                        "Each sample must belong to exactly one condition."
                    )
                    raise ProteoForgeValidationError(msg)
                seen_samples.add(sample)

        if self.min_peptides < 2:
            msg = "min_peptides must be at least 2."
            raise ProteoForgeValidationError(msg)
        if not 0.0 < self.fdr < 1.0:
            msg = "fdr must be between 0 and 1 (exclusive)."
            raise ProteoForgeValidationError(msg)
        if self.n_jobs == 0 or self.n_jobs < -1:
            msg = "n_jobs must be -1 or a positive integer."
            raise ProteoForgeValidationError(msg)
        if not 0.0 < self.wls_biological_weight <= 1.0:
            msg = "wls_biological_weight must be in (0, 1]."
            raise ProteoForgeValidationError(msg)
        if not _is_one_of(self.model, _VALID_MODELS):
            valid = sorted(_VALID_MODELS)
            msg = f"model '{self.model}' is not supported. Valid: {valid}."
            raise ProteoForgeValidationError(msg)
        if not _is_one_of(self.centering, _VALID_CENTERING):
            valid = sorted(_VALID_CENTERING)
            msg = f"centering '{self.centering}' is not supported. Valid: {valid}."
            raise ProteoForgeValidationError(msg)
        if not _is_one_of(self.cut, _VALID_CUT_STRATEGIES):
            valid = sorted(_VALID_CUT_STRATEGIES)
            msg = f"cut '{self.cut}' is not supported. Valid: {valid}."
            raise ProteoForgeValidationError(msg)
        if not _is_one_of(self.linkage, _VALID_LINKAGE_METHODS):
            valid = sorted(_VALID_LINKAGE_METHODS)
            msg = f"linkage '{self.linkage}' is not supported. Valid: {valid}."
            raise ProteoForgeValidationError(msg)
        if self.cluster_min_clusters < 1:
            msg = "cluster_min_clusters must be at least 1."
            raise ProteoForgeValidationError(msg)
        if self.cluster_max_clusters is not None and (
            self.cluster_max_clusters < self.cluster_min_clusters
        ):
            msg = "cluster_max_clusters cannot be less than cluster_min_clusters."
            raise ProteoForgeValidationError(msg)
        if self.fixed_n_clusters < 1:
            msg = "fixed_n_clusters must be at least 1."
            raise ProteoForgeValidationError(msg)
        if self.cluster_min_peptides < 1:
            msg = "cluster_min_peptides must be at least 1."
            raise ProteoForgeValidationError(msg)
        if not -1.0 <= self.hybrid_outlier_threshold <= 1.0:
            msg = "hybrid_outlier_threshold must be between -1 and 1."
            raise ProteoForgeValidationError(msg)

        from proteoforge.correction import VALID_METHODS

        for field_name in ("correction_within", "correction_global"):
            method = getattr(self, field_name)
            if not isinstance(method, str) or method not in VALID_METHODS:
                valid = sorted(str(m) for m in VALID_METHODS if m is not None)
                msg = (
                    f"{field_name} '{method}' is not a supported correction "
                    f"method. Valid: {valid}."
                )
                raise ProteoForgeValidationError(msg)
        if self.correction_within == "none" and self.correction_global == "none":
            msg = (
                "correction_within and correction_global cannot both be 'none': "
                "raw p-values would be compared with fdr. Name a method for one "
                "of them."
            )
            raise ProteoForgeValidationError(msg)

    @property
    def condition_levels(self) -> tuple[str, ...]:
        """Condition order with control first, then remaining config keys."""
        others = [name for name in self.conditions if name != self.control_condition]
        return (self.control_condition, *others)

    @property
    def selected_sample_ids(self) -> frozenset[str]:
        """Sample IDs listed across all configured conditions."""
        return frozenset(
            sample for samples in self.conditions.values() for sample in samples
        )

    def to_design_table(self) -> DesignTable:
        """Build a ``DesignTable`` from configured conditions and samples."""
        sample_to_condition: dict[str, str] = {}
        for condition, samples in self.conditions.items():
            for sample in samples:
                sample_to_condition[sample] = condition

        ordered_samples: list[str] = []
        condition_to_samples: dict[str, tuple[str, ...]] = {}
        for condition in self.condition_levels:
            samples = self.conditions[condition]
            condition_to_samples[condition] = samples
            ordered_samples.extend(samples)

        return DesignTable(
            sample_ids=tuple(ordered_samples),
            sample_to_condition=sample_to_condition,
            condition_to_samples=condition_to_samples,
        )

    def replace(self, **changes: Any) -> Self:
        """Return a copy with selected fields replaced."""
        return replace(self, **changes)

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-compatible dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Self:
        """
        Construct from a dictionary, for example parsed YAML.

        Parameters
        ----------
        data
            ``Config`` field names and their values. ``control_condition``
            and ``conditions`` are required; every other field has a
            default.

        Returns
        -------
        Config
            The validated configuration.

        Raises
        ------
        ProteoForgeValidationError
            If a key is not a ``Config`` field, a required key is missing,
            or a value has the wrong type or fails validation.
        """
        names = sorted(cls.__dataclass_fields__)
        given: object = data
        if not isinstance(given, Mapping):
            msg = (
                "Config must be a mapping of setting names to values, got "
                f"{type(given).__name__}. Keys: {names}."
            )
            raise ProteoForgeValidationError(msg)
        unknown = sorted(str(key) for key in data if key not in names)
        if unknown:
            msg = f"Config has unknown key(s) {unknown}. Keys: {names}."
            raise ProteoForgeValidationError(msg)

        column_map = _as_column_map(data.get("column_map", {}))
        conditions_raw = data.get("conditions")
        if conditions_raw is None:
            msg = (
                "Config must include a 'conditions' mapping of "
                "condition_name: [sample_id, ...]."
            )
            raise ProteoForgeValidationError(msg)
        if not isinstance(conditions_raw, dict):
            msg = "conditions must be a mapping of condition names to sample lists."
            raise ProteoForgeValidationError(msg)

        conditions: dict[str, tuple[str, ...]] = {}
        for condition, samples in conditions_raw.items():
            name = _as_name(condition, "A condition name")
            if not isinstance(samples, (list, tuple)):
                msg = (
                    f"conditions['{name}'] must be a list of sample IDs, "
                    f"got {type(samples).__name__}."
                )
                raise ProteoForgeValidationError(msg)
            if name in conditions:
                # 1 and "1" are two keys of a dictionary and one condition.
                msg = f"Condition '{name}' is listed twice in conditions."
                raise ProteoForgeValidationError(msg)
            conditions[name] = tuple(
                _as_name(sample, f"A sample ID of condition '{name}'")
                for sample in samples
            )

        if "control_condition" not in data:
            msg = "Config must include 'control_condition'."
            raise ProteoForgeValidationError(msg)

        return cls(
            control_condition=_as_name(data["control_condition"], "control_condition"),
            conditions=conditions,
            min_peptides=_as_int(data, "min_peptides", 4),
            input_is_log2=_as_bool(data, "input_is_log2", False),
            column_map=column_map,
            model=data.get("model", "rlm"),
            fdr=_as_float(data, "fdr", 0.001),
            linkage=str(data.get("linkage", "ward")),
            cut=data.get("cut", "hybrid_outlier"),
            cluster_min_clusters=_as_int(data, "cluster_min_clusters", 1),
            cluster_max_clusters=_optional_int(data.get("cluster_max_clusters")),
            fixed_n_clusters=_as_int(data, "fixed_n_clusters", 2),
            hybrid_outlier_threshold=_as_float(data, "hybrid_outlier_threshold", 0.05),
            cluster_min_peptides=_as_int(data, "cluster_min_peptides", 2),
            n_jobs=_as_int(data, "n_jobs", -1),
            wls_biological_weight=_as_float(data, "wls_biological_weight", 0.5),
            correction_within=str(data.get("correction_within", "bonferroni")),
            correction_global=str(data.get("correction_global", "fdr_bh")),
            centering=data.get("centering", "control"),
        )

    def to_yaml(self) -> str:
        """Serialize to YAML."""
        try:
            import yaml
        except ImportError as exc:
            msg = "PyYAML is required for YAML serialization."
            raise ProteoForgeValidationError(msg) from exc
        return yaml.safe_dump(self.to_dict(), sort_keys=False)

    @classmethod
    def from_yaml(cls, text: str) -> Self:
        """
        Parse YAML configuration text.

        Condition names, sample IDs, and the names in ``column_map`` are read
        as written, so ``01`` stays ``01`` and ``NO`` stays ``NO``. A key
        written twice in one mapping is refused.
        """
        try:
            import yaml

            from proteoforge._config_yaml import load_config_yaml
        except ImportError as exc:
            msg = "PyYAML is required for YAML parsing."
            raise ProteoForgeValidationError(msg) from exc
        try:
            data = load_config_yaml(text)
        except yaml.YAMLError as exc:
            mark = getattr(exc, "problem_mark", None)
            where = (
                f" at line {mark.line + 1}, column {mark.column + 1}" if mark else ""
            )
            problem = getattr(exc, "problem", None) or "syntax error"
            msg = f"Config is not valid YAML: {problem}{where}."
            raise ProteoForgeValidationError(msg) from exc
        if not isinstance(data, dict):
            msg = "YAML root must be a mapping."
            raise ProteoForgeValidationError(msg)
        return cls.from_dict(data)

    @classmethod
    def from_yaml_path(cls, path: str | Path) -> Self:
        """
        Load configuration from a YAML file.

        Raises
        ------
        ProteoForgeIOError
            If the file does not exist or cannot be read as UTF-8 text.
        ProteoForgeValidationError
            If the file cannot be parsed or validation fails.
        """
        config_path = Path(path)
        try:
            text = config_path.read_text(encoding="utf-8")
        except FileNotFoundError as exc:
            msg = f"Config file not found: {config_path}"
            raise ProteoForgeIOError(msg) from exc
        except (OSError, UnicodeDecodeError) as exc:
            msg = f"Cannot read config file {config_path}: {exc}"
            raise ProteoForgeIOError(msg) from exc
        return cls.from_yaml(text)

    @classmethod
    def to_json_schema(cls) -> dict[str, Any]:
        """Return a JSON Schema describing ``Config``."""
        return {
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "title": "ProteoForge Config",
            "type": "object",
            "required": ["control_condition", "conditions"],
            "properties": {
                "control_condition": {"type": "string", "minLength": 1},
                "conditions": {
                    "type": "object",
                    "minProperties": 2,
                    "additionalProperties": {
                        "type": "array",
                        "minItems": 2,
                        "items": {"type": "string", "minLength": 1},
                    },
                },
                "min_peptides": {"type": "integer", "minimum": 2, "default": 4},
                "input_is_log2": {"type": "boolean", "default": False},
                "column_map": {
                    "type": "object",
                    "properties": {
                        "protein_id": {"type": "string"},
                        "peptide_id": {"type": "string"},
                        "sample_id": {"type": "string"},
                        "condition": {"type": "string"},
                        "intensity": {"type": "string"},
                        "is_real": {"type": "string"},
                        "is_complete_missing": {"type": "string"},
                        "weight": {"type": "string"},
                    },
                    "additionalProperties": False,
                },
                "model": {
                    "type": "string",
                    "enum": ["rlm", "wls"],
                    "default": "rlm",
                },
                "fdr": {
                    "type": "number",
                    "exclusiveMinimum": 0,
                    "exclusiveMaximum": 1,
                    "default": 0.001,
                },
                "linkage": {
                    "type": "string",
                    "enum": ["ward"],
                    "default": "ward",
                },
                "cut": {
                    "type": "string",
                    "enum": ["hybrid_outlier", "fixed_count", "elbow"],
                    "default": "hybrid_outlier",
                },
                "cluster_min_clusters": {
                    "type": "integer",
                    "minimum": 1,
                    "default": 1,
                },
                "cluster_max_clusters": {
                    "type": ["integer", "null"],
                    "minimum": 1,
                    "default": None,
                },
                "fixed_n_clusters": {
                    "type": "integer",
                    "minimum": 1,
                    "default": 2,
                },
                "hybrid_outlier_threshold": {
                    "type": "number",
                    "minimum": -1,
                    "maximum": 1,
                    "default": 0.05,
                },
                "cluster_min_peptides": {
                    "type": "integer",
                    "minimum": 1,
                    "default": 2,
                },
                "n_jobs": {"type": "integer", "default": -1},
                "wls_biological_weight": {
                    "type": "number",
                    "exclusiveMinimum": 0,
                    "maximum": 1,
                    "default": 0.5,
                },
                "correction_within": {
                    "type": "string",
                    "enum": [
                        "bonferroni",
                        "holm",
                        "hommel",
                        "hochberg",
                        "fdr",
                        "fdr_bh",
                        "BY",
                        "qvalue",
                        "none",
                    ],
                    "default": "bonferroni",
                },
                "correction_global": {
                    "type": "string",
                    "enum": [
                        "bonferroni",
                        "holm",
                        "hommel",
                        "hochberg",
                        "fdr",
                        "fdr_bh",
                        "BY",
                        "qvalue",
                        "none",
                    ],
                    "default": "fdr_bh",
                },
                "centering": {
                    "type": "string",
                    "enum": ["control", "grand_mean"],
                    "default": "control",
                },
            },
            "additionalProperties": False,
        }

    def write_json_schema(self, path: str | Path) -> None:
        """Write the JSON Schema artifact to ``path``."""
        schema_path = Path(path)
        schema_path.parent.mkdir(parents=True, exist_ok=True)
        schema_path.write_text(
            json.dumps(self.to_json_schema(), indent=2) + "\n",
            encoding="utf-8",
        )
