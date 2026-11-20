"""Reading a configuration from YAML text."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import yaml
from yaml.constructor import ConstructorError
from yaml.nodes import MappingNode, Node, ScalarNode, SequenceNode

if TYPE_CHECKING:
    from collections.abc import Hashable

_MERGE_TAG = "tag:yaml.org,2002:merge"


class _ConfigLoader(yaml.SafeLoader):
    """A safe loader that refuses a key written twice in one mapping."""

    def construct_mapping(
        self, node: MappingNode, deep: bool = False
    ) -> dict[Hashable, Any]:
        seen: set[str] = set()
        for key_node, _ in node.value:
            # Keys are compared as written: as values, yes and true, or 1 and
            # 01, would be the same key.
            if not isinstance(key_node, ScalarNode) or key_node.tag == _MERGE_TAG:
                continue
            if key_node.value in seen:
                raise ConstructorError(
                    "while reading a mapping",
                    node.start_mark,
                    f"the key '{key_node.value}' is written twice",
                    key_node.start_mark,
                )
            seen.add(key_node.value)
        return super().construct_mapping(node, deep=deep)


def load_config_yaml(text: str) -> object:
    """
    Parse configuration text, keeping condition and sample names as written.

    YAML 1.1 reads ``yes`` and ``off`` as true and false, and ``01`` as the
    number 1, so a sample named ``NO`` would turn into ``False``. The names in
    ``control_condition``, ``conditions`` and ``column_map`` are therefore
    taken as the text of the file. Every other value is read as YAML reads it.

    Raises
    ------
    yaml.YAMLError
        If the text is not valid YAML or repeats a key in one mapping.
    """
    # The text is read twice, as nodes for the names and as values for the
    # rest; a configuration is a few lines long.
    root = yaml.compose(text, Loader=_ConfigLoader)
    data = yaml.load(text, Loader=_ConfigLoader)
    if not isinstance(root, MappingNode) or not isinstance(data, dict):
        return data
    for key_node, value_node in root.value:
        if not isinstance(key_node, ScalarNode):
            continue
        key = key_node.value
        if key == "control_condition" and _is_text(value_node):
            data[key] = value_node.value
        elif key == "conditions":
            data[key] = _conditions_as_written(value_node, data[key])
        elif key == "column_map":
            data[key] = _column_map_as_written(value_node, data[key])
    return data


def _is_text(node: Node) -> bool:
    """Whether ``node`` is a scalar that is not empty and not null."""
    return isinstance(node, ScalarNode) and node.tag != "tag:yaml.org,2002:null"


def _conditions_as_written(node: Node, read: object) -> object:
    """
    Return the condition mapping with its names as written.

    A mapping of another shape, such as a sample list holding a list, is left
    as YAML read it, so that the configuration refuses it with its own message.
    """
    if not isinstance(node, MappingNode):
        return read
    conditions: dict[str, list[str]] = {}
    for key_node, value_node in node.value:
        if not (_is_text(key_node) and isinstance(value_node, SequenceNode)):
            return read
        if not all(_is_text(item) for item in value_node.value):
            return read
        conditions[key_node.value] = [item.value for item in value_node.value]
    return conditions


def _column_map_as_written(node: Node, read: object) -> object:
    """Return the column map with the table's column names as written."""
    if not isinstance(node, MappingNode):
        return read
    names: dict[str, str] = {}
    for key_node, value_node in node.value:
        if not (_is_text(key_node) and _is_text(value_node)):
            return read
        names[key_node.value] = value_node.value
    return names
