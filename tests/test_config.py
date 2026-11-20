"""Tests for Config serialization and validation."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from proteoforge import Config
from proteoforge._exceptions import ProteoForgeValidationError
from proteoforge.types import ColumnMap


def test_config_defaults() -> None:
    cfg = Config(
        control_condition="control",
        conditions={"control": ("S1", "S2"), "treated": ("S3", "S4")},
    )
    assert cfg.min_peptides == 4
    assert cfg.model == "rlm"
    assert cfg.fdr == 0.001
    assert cfg.correction_within == "bonferroni"
    assert cfg.correction_global == "fdr_bh"
    assert cfg.cut == "hybrid_outlier"
    assert cfg.cluster_min_clusters == 1
    assert cfg.cluster_max_clusters is None
    assert cfg.fixed_n_clusters == 2
    assert cfg.hybrid_outlier_threshold == 0.05
    assert cfg.cluster_min_peptides == 2


def test_config_rejects_empty_control() -> None:
    with pytest.raises(ProteoForgeValidationError, match="control_condition"):
        Config(
            control_condition="  ",
            conditions={"control": ("S1", "S2"), "treated": ("S3", "S4")},
        )


def test_config_rejects_control_not_in_conditions() -> None:
    with pytest.raises(ProteoForgeValidationError, match="not a key in conditions"):
        Config(
            control_condition="day1",
            conditions={"control": ("S1", "S2"), "treated": ("S3", "S4")},
        )


def test_config_rejects_duplicate_sample_across_conditions() -> None:
    with pytest.raises(ProteoForgeValidationError, match="more than one condition"):
        Config(
            control_condition="a",
            conditions={"a": ("S1", "S2"), "b": ("S2", "S3")},
        )


def test_config_rejects_invalid_fdr() -> None:
    with pytest.raises(ProteoForgeValidationError, match="fdr"):
        Config(
            control_condition="control",
            conditions={"control": ("S1", "S2"), "treated": ("S3", "S4")},
            fdr=1.0,
        )


def test_config_replace() -> None:
    cfg = Config(
        control_condition="control",
        conditions={"control": ("S1", "S2"), "treated": ("S3", "S4")},
        min_peptides=4,
    )
    updated = cfg.replace(min_peptides=6)
    assert updated.min_peptides == 6
    assert cfg.min_peptides == 4


def test_config_to_design_table() -> None:
    cfg = Config(
        control_condition="control",
        conditions={"control": ("S1", "S2"), "treated": ("S3", "S4")},
    )
    design = cfg.to_design_table()
    assert design.sample_ids == ("S1", "S2", "S3", "S4")
    assert design.condition_to_samples["control"] == ("S1", "S2")


def test_config_round_trip_dict() -> None:
    cfg = Config(
        control_condition="day1",
        conditions={"day1": ("S1", "S2"), "day3": ("S3", "S4")},
        min_peptides=5,
        column_map=ColumnMap(intensity="ms1"),
    )
    restored = Config.from_dict(cfg.to_dict())
    assert restored.control_condition == "day1"
    assert restored.min_peptides == 5
    assert restored.column_map.intensity == "ms1"
    assert restored.conditions["day3"] == ("S3", "S4")


def test_config_yaml_round_trip() -> None:
    pytest.importorskip("yaml")
    cfg = Config(
        control_condition="control",
        conditions={"control": ("S1", "S2"), "treated": ("S3", "S4")},
        min_peptides=4,
    )
    text = cfg.to_yaml()
    restored = Config.from_yaml(text)
    assert restored.control_condition == "control"
    assert restored.min_peptides == 4


def test_config_from_dict_requires_control_condition() -> None:
    with pytest.raises(ProteoForgeValidationError, match="control_condition"):
        Config.from_dict(
            {
                "conditions": {
                    "control": ["S1", "S2"],
                    "treated": ["S3", "S4"],
                },
            }
        )


def test_config_from_dict_requires_conditions_mapping() -> None:
    with pytest.raises(ProteoForgeValidationError, match="conditions"):
        Config.from_dict({"control_condition": "control"})


def test_config_rejects_single_condition() -> None:
    with pytest.raises(ProteoForgeValidationError, match="at least two"):
        Config(control_condition="only", conditions={"only": ("S1", "S2")})


def test_config_rejects_fewer_than_two_samples_per_condition() -> None:
    with pytest.raises(ProteoForgeValidationError, match="fewer than 2 samples"):
        Config(
            control_condition="control",
            conditions={"control": ("S1",), "treated": ("S2", "S3")},
        )


def test_config_rejects_invalid_n_jobs() -> None:
    with pytest.raises(ProteoForgeValidationError, match="n_jobs"):
        Config(
            control_condition="control",
            conditions={"control": ("S1", "S2"), "treated": ("S3", "S4")},
            n_jobs=0,
        )


def test_config_rejects_unknown_correction_method() -> None:
    with pytest.raises(ProteoForgeValidationError, match="correction_within 'sidak'"):
        Config(
            control_condition="control",
            conditions={"control": ("S1", "S2"), "treated": ("S3", "S4")},
            correction_within="sidak",
        )


@pytest.mark.parametrize(
    ("within", "across"),
    [("none", "fdr_bh"), ("bonferroni", "none")],
    ids=["across-proteins-only", "within-protein-only"],
)
def test_config_accepts_none_for_one_correction_step(within: str, across: str) -> None:
    cfg = Config(
        control_condition="control",
        conditions={"control": ("S1", "S2"), "treated": ("S3", "S4")},
        correction_within=within,
        correction_global=across,
    )

    assert (cfg.correction_within, cfg.correction_global) == (within, across)
    assert Config.from_yaml(cfg.to_yaml()) == cfg


def test_config_rejects_none_for_both_correction_steps() -> None:
    with pytest.raises(ProteoForgeValidationError, match="cannot both be 'none'"):
        Config(
            control_condition="control",
            conditions={"control": ("S1", "S2"), "treated": ("S3", "S4")},
            correction_within="none",
            correction_global="none",
        )


def test_config_accepts_qvalue_correction() -> None:
    cfg = Config(
        control_condition="control",
        conditions={"control": ("S1", "S2"), "treated": ("S3", "S4")},
        correction_global="qvalue",
    )
    assert cfg.correction_global == "qvalue"


def test_config_accepts_hommel_correction() -> None:
    cfg = Config(
        control_condition="control",
        conditions={"control": ("S1", "S2"), "treated": ("S3", "S4")},
        correction_within="hommel",
    )
    assert cfg.correction_within == "hommel"


def test_config_rejects_invalid_wls_biological_weight() -> None:
    with pytest.raises(ProteoForgeValidationError, match="wls_biological_weight"):
        Config(
            control_condition="control",
            conditions={"control": ("S1", "S2"), "treated": ("S3", "S4")},
            wls_biological_weight=0.0,
        )


def test_config_rejects_min_peptides_below_two() -> None:
    with pytest.raises(ProteoForgeValidationError, match="min_peptides"):
        Config(
            control_condition="control",
            conditions={"control": ("S1", "S2"), "treated": ("S3", "S4")},
            min_peptides=1,
        )


def test_config_json_schema_matches_artifact() -> None:
    schema = Config.to_json_schema()
    artifact = json.loads(
        Path("src/proteoforge/schemas/config.schema.json").read_text(encoding="utf-8")
    )
    assert schema == artifact


def test_config_rejects_unknown_model() -> None:
    with pytest.raises(ProteoForgeValidationError, match="model 'foo'"):
        Config(
            control_condition="control",
            conditions={"control": ("S1", "S2"), "treated": ("S3", "S4")},
            model="foo",  # type: ignore[arg-type]
        )


def test_config_rejects_unknown_model_from_dict() -> None:
    with pytest.raises(ProteoForgeValidationError, match="model 'foo'"):
        Config.from_dict(
            {
                "control_condition": "control",
                "conditions": {
                    "control": ["S1", "S2"],
                    "treated": ["S3", "S4"],
                },
                "model": "foo",
            }
        )


def test_config_rejects_invalid_cut() -> None:
    with pytest.raises(ProteoForgeValidationError, match="cut 'bad'"):
        Config(
            control_condition="control",
            conditions={"control": ("S1", "S2"), "treated": ("S3", "S4")},
            cut="bad",  # type: ignore[arg-type]
        )


def test_config_rejects_invalid_linkage() -> None:
    with pytest.raises(ProteoForgeValidationError, match="linkage 'complete'"):
        Config(
            control_condition="control",
            conditions={"control": ("S1", "S2"), "treated": ("S3", "S4")},
            linkage="complete",
        )


def test_config_rejects_cluster_max_below_min() -> None:
    with pytest.raises(ProteoForgeValidationError, match="cluster_max_clusters"):
        Config(
            control_condition="control",
            conditions={"control": ("S1", "S2"), "treated": ("S3", "S4")},
            cluster_min_clusters=3,
            cluster_max_clusters=2,
        )


_MINIMAL = {
    "control_condition": "control",
    "conditions": {"control": ["S1", "S2"], "treated": ["S3", "S4"]},
}


@pytest.mark.parametrize(
    "extra",
    [
        {"min_peptide": 2},
        {"profile_aggregation": "median"},
        {"cuts": "elbow", 7: "seven"},
    ],
    ids=["misspelled", "not-a-setting", "several"],
)
def test_config_from_dict_rejects_and_names_unknown_keys(
    extra: dict[object, object],
) -> None:
    with pytest.raises(ProteoForgeValidationError, match="unknown key") as error:
        Config.from_dict({**_MINIMAL, **extra})

    for key in extra:
        assert repr(str(key)) in str(error.value)
    assert "'min_peptides'" in str(error.value)


def test_config_from_yaml_rejects_unknown_key(tmp_path: Path) -> None:
    text = Config.from_dict(_MINIMAL).to_yaml() + "min_peptide: 2\n"
    config_path = tmp_path / "config.yaml"
    config_path.write_text(text, encoding="utf-8")

    with pytest.raises(ProteoForgeValidationError, match="'min_peptide'"):
        Config.from_yaml(text)
    with pytest.raises(ProteoForgeValidationError, match="'min_peptide'"):
        Config.from_yaml_path(config_path)


@pytest.mark.parametrize("cut", ["dynamic_tree", "fixed_height"])
def test_config_rejects_former_cut_names(cut: str) -> None:
    with pytest.raises(ProteoForgeValidationError, match=f"cut '{cut}'"):
        Config.from_dict({**_MINIMAL, "cut": cut})


def test_config_centering_defaults_to_control_and_round_trips() -> None:
    default = Config.from_dict(_MINIMAL)
    grand = Config.from_dict({**_MINIMAL, "centering": "grand_mean"})

    assert default.centering == "control"
    assert grand.centering == "grand_mean"
    assert Config.from_dict(grand.to_dict()) == grand
    assert Config.from_yaml(grand.to_yaml()) == grand


def test_config_rejects_unknown_centering() -> None:
    with pytest.raises(ProteoForgeValidationError, match="centering 'median'"):
        Config.from_dict({**_MINIMAL, "centering": "median"})


def test_config_cluster_fields_round_trip() -> None:
    cfg = Config(
        control_condition="control",
        conditions={"control": ("S1", "S2"), "treated": ("S3", "S4")},
        linkage="ward",
        cut="elbow",
        cluster_min_clusters=2,
        cluster_max_clusters=5,
        hybrid_outlier_threshold=0.1,
        cluster_min_peptides=3,
    )
    restored = Config.from_dict(cfg.to_dict())
    assert restored.cut == "elbow"
    assert restored.cluster_max_clusters == 5
    assert restored.cluster_min_peptides == 3


def test_config_from_yaml_path_missing_file(tmp_path: Path) -> None:
    from proteoforge._exceptions import ProteoForgeIOError

    with pytest.raises(ProteoForgeIOError, match="Config file not found"):
        Config.from_yaml_path(tmp_path / "missing.yaml")


def test_config_from_yaml_path_rejects_unreadable_file(tmp_path: Path) -> None:
    from proteoforge._exceptions import ProteoForgeIOError

    with pytest.raises(ProteoForgeIOError, match="Cannot read config file"):
        Config.from_yaml_path(tmp_path)


def test_config_from_yaml_rejects_invalid_yaml() -> None:
    with pytest.raises(
        ProteoForgeValidationError,
        match=r"Config is not valid YAML: .* at line 2, column 1\.",
    ):
        Config.from_yaml("control_condition: [unclosed\n")


@pytest.mark.parametrize(
    ("key", "value", "message"),
    [
        ("fdr", "high", "Config value 'fdr' must be a number, got 'high'"),
        ("min_peptides", "many", "Config value 'min_peptides' must be an integer"),
        ("min_peptides", None, "Config value 'min_peptides' must be an integer"),
        ("n_jobs", [2], "Config value 'n_jobs' must be an integer"),
        ("input_is_log2", "false", "'input_is_log2' must be true or false"),
        ("cluster_max_clusters", "two", "cluster_max_clusters must be an integer"),
        ("column_map", "Protein", "column_map must be a mapping"),
        ("column_map", {"protein": "Protein"}, r"unknown key\(s\) \['protein'\]"),
        ("min_peptides", 2.5, "'min_peptides' must be an integer, got 2.5"),
        ("n_jobs", True, "'n_jobs' must be an integer, got True"),
        ("cluster_max_clusters", 2.5, "must be an integer or null, got 2.5"),
        ("cluster_max_clusters", True, "must be an integer or null, got True"),
        ("wls_biological_weight", True, "must be a number, got True"),
        ("model", ["rlm"], r"model '\['rlm'\]' is not supported"),
        ("cut", {"rule": "elbow"}, r"cut '\{'rule': 'elbow'\}' is not supported"),
        ("centering", ["control"], r"centering '\['control'\]' is not supported"),
    ],
    ids=[
        "text-for-number",
        "text-for-integer",
        "null-for-integer",
        "list-for-integer",
        "text-for-boolean",
        "text-for-optional-integer",
        "text-for-column-map",
        "unknown-column-map-key",
        "fraction-for-integer",
        "boolean-for-integer",
        "fraction-for-optional-integer",
        "boolean-for-optional-integer",
        "boolean-for-number",
        "list-for-model",
        "mapping-for-cut",
        "list-for-centering",
    ],
)
def test_config_from_dict_names_the_key_with_a_wrong_value(
    key: str, value: object, message: str
) -> None:
    data = {
        "control_condition": "control",
        "conditions": {"control": ["S1", "S2"], "treated": ["S3", "S4"]},
        key: value,
    }
    with pytest.raises(ProteoForgeValidationError, match=message):
        Config.from_dict(data)


def test_config_from_dict_accepts_numbers_written_as_text() -> None:
    config = Config.from_dict(
        {
            "control_condition": "control",
            "conditions": {"control": ["S1", "S2"], "treated": ["S3", "S4"]},
            "fdr": "0.01",
            "min_peptides": "5",
        }
    )
    assert config.fdr == 0.01
    assert config.min_peptides == 5


def test_config_from_dict_accepts_a_whole_number_written_with_a_fraction() -> None:
    config = Config.from_dict(
        {
            "control_condition": "control",
            "conditions": {"control": ["S1", "S2"], "treated": ["S3", "S4"]},
            "min_peptides": 5.0,
            "cluster_max_clusters": 3.0,
        }
    )
    assert (config.min_peptides, config.cluster_max_clusters) == (5, 3)
    assert isinstance(config.min_peptides, int)
    assert isinstance(config.cluster_max_clusters, int)


@pytest.mark.parametrize(
    "field", ["model", "cut", "linkage", "correction_within", "correction_global"]
)
def test_config_rejects_a_list_where_it_takes_a_name(field: str) -> None:
    # A list cannot be hashed, so looking it up among the names would raise.
    with pytest.raises(ProteoForgeValidationError, match=field):
        Config(
            control_condition="control",
            conditions={"control": ("S1", "S2"), "treated": ("S3", "S4")},
            **{field: ["ward"]},  # type: ignore[arg-type]
        )


def test_config_from_yaml_keeps_condition_and_sample_names_as_written() -> None:
    # YAML 1.1 reads yes, no, and NO as true and false, and 01 as the number 1.
    text = (
        "control_condition: 01\n"
        "conditions:\n"
        "  01: [yes, NO]\n"
        "  off: [007, 1.50]\n"
        "column_map:\n"
        "  sample_id: on\n"
    )

    config = Config.from_yaml(text)

    assert config.control_condition == "01"
    assert config.conditions == {"01": ("yes", "NO"), "off": ("007", "1.50")}
    assert config.column_map.sample_id == "on"


def test_config_from_yaml_still_reads_other_values_as_yaml() -> None:
    config = Config.from_yaml(
        "control_condition: control\n"
        "conditions: {control: [S1, S2], treated: [S3, S4]}\n"
        "input_is_log2: yes\n"
        "fdr: 0.01\n"
    )

    assert config.input_is_log2 is True
    assert config.fdr == 0.01


@pytest.mark.parametrize(
    ("text", "key"),
    [
        (
            "control_condition: control\n"
            "conditions:\n"
            "  control: [S1, S2]\n"
            "  treated: [S3, S4]\n"
            "  treated: [S5, S6]\n",
            "treated",
        ),
        (
            "control_condition: control\n"
            "conditions:\n"
            "  control: [S1, S2]\n"
            "  1: [S3, S4]\n"
            "  '1': [S5, S6]\n",
            "1",
        ),
        (
            "control_condition: control\n"
            "fdr: 0.01\n"
            "conditions: {control: [S1, S2], treated: [S3, S4]}\n"
            "fdr: 0.05\n",
            "fdr",
        ),
    ],
    ids=["condition", "number-and-text", "setting"],
)
def test_config_from_yaml_rejects_a_key_written_twice(text: str, key: str) -> None:
    # A YAML reader keeps the last value and drops the first without a word.
    with pytest.raises(
        ProteoForgeValidationError,
        match=rf"Config is not valid YAML: the key '{key}' is written twice at line",
    ):
        Config.from_yaml(text)


def test_config_from_yaml_rejects_an_empty_sample_id() -> None:
    with pytest.raises(
        ProteoForgeValidationError,
        match="Condition 'control' contains an empty sample ID",
    ):
        Config.from_yaml(
            "control_condition: control\n"
            "conditions:\n  control: [S1, ~]\n  treated: [S3, S4]\n"
        )


def test_config_from_yaml_rejects_a_list_as_a_sample_id() -> None:
    with pytest.raises(
        ProteoForgeValidationError,
        match=r"A sample ID of condition 'control' must be text, got \['S1'\]",
    ):
        Config.from_yaml(
            "control_condition: control\n"
            "conditions:\n  control: [[S1], S2]\n  treated: [S3, S4]\n"
        )


def test_config_from_dict_rejects_two_condition_names_that_are_one_text() -> None:
    with pytest.raises(
        ProteoForgeValidationError, match="Condition '1' is listed twice in conditions"
    ):
        Config.from_dict(
            {
                "control_condition": "1",
                "conditions": {1: ["S1", "S2"], "1": ["S3", "S4"], "t": ["S5", "S6"]},
            }
        )


@pytest.mark.parametrize(
    ("conditions", "message"),
    [
        (
            {"control": [True, "S2"], "treated": ["S3", "S4"]},
            "A sample ID of condition 'control' must be text, got True",
        ),
        (
            {True: ["S1", "S2"], "treated": ["S3", "S4"]},
            "A condition name must be text, got True",
        ),
    ],
    ids=["boolean-sample", "boolean-condition"],
)
def test_config_from_dict_rejects_a_name_that_is_not_text(
    conditions: dict[object, list[object]], message: str
) -> None:
    with pytest.raises(ProteoForgeValidationError, match=message):
        Config.from_dict({"control_condition": "treated", "conditions": conditions})


def test_config_from_dict_reads_numbers_as_sample_ids() -> None:
    config = Config.from_dict(
        {"control_condition": "1", "conditions": {1: [11, 12], 2: [21, 22]}}
    )

    assert config.conditions == {"1": ("11", "12"), "2": ("21", "22")}


def test_config_from_dict_rejects_a_value_that_is_not_a_mapping() -> None:
    with pytest.raises(
        ProteoForgeValidationError,
        match="Config must be a mapping of setting names to values, got list",
    ):
        Config.from_dict(["control_condition"])  # type: ignore[arg-type]


def test_config_names_a_sample_listed_twice_in_one_condition() -> None:
    with pytest.raises(
        ProteoForgeValidationError,
        match="Sample 'S1' is listed twice in condition 'control'",
    ):
        Config(
            control_condition="control",
            conditions={"control": ("S1", "S1"), "treated": ("S3", "S4")},
        )
