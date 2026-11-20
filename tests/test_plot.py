"""Tests for the figures of one protein."""

from __future__ import annotations

import builtins
import io
import struct
import subprocess
import sys
from dataclasses import replace

import numpy as np
import polars as pl
import pytest
from matplotlib.colors import to_hex
from matplotlib.figure import Figure

from proteoforge import (
    Config,
    DiscoveryResult,
    ProteoForgeMissingExtraError,
    ProteoForgeValidationError,
    discover,
    plot,
    read_results,
)
from proteoforge.clustering._profiles import build_profile_blocks
from proteoforge.plot._data import (
    ProteinFigureData,
    protein_figure_data,
    scaled_distances,
)
from proteoforge.plot._draw import draw_clusters, draw_profiles

CONDITIONS = {"control": ("S1", "S2", "S3"), "treated": ("S4", "S5", "S6")}
GRAY, BLUE, ORANGE, AQUA, RED, INK, WHITE = (
    "#a8a8a8",
    "#257de0",
    "#f47230",
    "#00b894",
    "#ec4647",
    "#191919",
    "#ffffff",
)


def _planted_frame() -> pl.DataFrame:
    """
    Two proteins; in P1 two peptides rise together and a third falls.

    The pipeline puts PEP0 and PEP1 in ``dPF_1`` (cluster 2), PEP2 in
    ``dPF_-1`` (cluster 1), and the five others in ``dPF_0`` (cluster 3).
    P2 has no call.
    """
    # Noise keeps the residual scale of every fit above zero.
    rng = np.random.default_rng(11)
    shift = {0: 2.0, 1: 2.0, 2: -2.5}
    rows: list[dict[str, object]] = []
    for protein, n_peptides in (("P1", 8), ("P2", 4)):
        for i in range(n_peptides):
            for condition, samples in CONDITIONS.items():
                for sample in samples:
                    value = 10.0 + 0.5 * i + rng.normal(scale=0.1)
                    if protein == "P1" and condition == "treated":
                        value += shift.get(i, 0.0)
                    rows.append(
                        {
                            "protein_id": protein,
                            "peptide_id": f"PEP{i}",
                            "sample_id": sample,
                            "intensity": value,
                        }
                    )
    return pl.DataFrame(rows)


@pytest.fixture(scope="module")
def planted() -> DiscoveryResult:
    config = Config(
        control_condition="control",
        conditions=CONDITIONS,
        input_is_log2=True,
        n_jobs=1,
    )
    return discover(_planted_frame(), config)


def _figure_data(
    dpf_id: list[int],
    is_discordant: list[bool],
    *,
    cluster_id: list[int] | None = None,
    ends: list[float] | None = None,
    peptide_ids: list[str] | None = None,
    condition_levels: tuple[str, ...] = ("control", "treated"),
) -> ProteinFigureData:
    """Hand-built figure input; every profile starts at 0 and stops at its end."""
    n_peptides = len(dpf_id)
    stops = np.asarray(ends if ends is not None else np.arange(n_peptides), float)
    profiles = np.linspace(np.zeros(n_peptides), stops, len(condition_levels), axis=1)
    return ProteinFigureData(
        protein_id="P1",
        peptide_ids=tuple(peptide_ids or [f"PEP{i:03d}" for i in range(n_peptides)]),
        condition_levels=condition_levels,
        profiles=profiles,
        is_discordant=np.asarray(is_discordant, dtype=np.bool_),
        cluster_id=np.asarray(cluster_id or [1] * n_peptides, dtype=np.int64),
        dpf_id=np.asarray(dpf_id, dtype=np.int64),
    )


def _legend_labels(figure: Figure) -> list[str]:
    return [text.get_text() for text in figure.legends[0].get_texts()]


def _png_size(png: bytes) -> tuple[int, int]:
    """Width and height in pixels, from the header of a PNG."""
    assert png[:8] == b"\x89PNG\r\n\x1a\n"
    width, height = struct.unpack(">II", png[16:24])
    return width, height


def test_peptide_profiles_draws_one_line_per_peptide_in_its_dpf_color(
    planted: DiscoveryResult,
) -> None:
    figure = plot.peptide_profiles(planted, "P1")

    (axes,) = figure.axes
    assert isinstance(figure, Figure)
    assert axes.get_title(loc="left") == "P1: peptide profiles"
    assert [label.get_text() for label in axes.get_xticklabels()] == [
        "control",
        "treated",
    ]
    assert axes.get_ylabel() == "Normalized intensity (median per condition)"
    # Drawing order: canonical PEP3 to PEP7, then dPF_1, then the singleton.
    assert [to_hex(line.get_color()) for line in axes.lines] == [GRAY] * 5 + [
        BLUE,
        BLUE,
        INK,
    ]
    assert [line.get_marker() for line in axes.lines] == ["None"] * 5 + ["o", "o", "D"]
    expected = protein_figure_data(planted, "P1").profiles[[3, 4, 5, 6, 7, 0, 1, 2]]
    np.testing.assert_array_equal(
        np.vstack([line.get_ydata() for line in axes.lines]), expected
    )
    assert _legend_labels(figure) == [
        "dPF_0, canonical (5 peptides)",
        "dPF_1 (2 peptides)",
        "dPF_-1, on its own (1 peptide)",
    ]
    assert [text.get_text() for text in axes.texts] == ["dPF_1", "dPF_-1"]


def test_peptide_profiles_of_a_protein_without_calls_is_all_canonical(
    planted: DiscoveryResult,
) -> None:
    figure = plot.peptide_profiles(planted, "P2")

    (axes,) = figure.axes
    assert [to_hex(line.get_color()) for line in axes.lines] == [GRAY] * 4
    assert _legend_labels(figure) == ["dPF_0, canonical (4 peptides)"]
    assert list(axes.texts) == []


def test_peptide_clusters_maps_the_clustered_distances_in_cluster_order(
    planted: DiscoveryResult,
) -> None:
    figure = plot.peptide_clusters(planted, "P1")

    axes, bar_axes = figure.axes
    data = protein_figure_data(planted, "P1")
    # PEP2 is cluster 1, PEP0 and PEP1 cluster 2, the others cluster 3.
    order = [2, 0, 1, 3, 4, 5, 6, 7]
    assert axes.get_title(loc="left") == "P1: distances between peptide profiles"
    assert [label.get_text() for label in axes.get_yticklabels()] == [
        f"PEP{index}" for index in order
    ]
    np.testing.assert_array_equal(
        axes.images[0].get_array(), scaled_distances(data.profiles)[order][:, order]
    )
    assert axes.images[0].get_clim() == (0.0, 1.0)
    assert axes.get_xlabel() == "Cluster"
    assert [label.get_text() for label in axes.get_xticklabels()] == ["1", "2", "3"]
    np.testing.assert_array_equal(axes.get_xticks(), [0.0, 1.5, 5.0])
    assert bar_axes.get_xlabel() == "Euclidean distance (largest = 1)"
    assert _legend_labels(figure) == [
        "dPF_0, canonical (5 peptides)",
        "dPF_1 (2 peptides)",
        "dPF_-1, on its own (1 peptide)",
        " ",
        "discordant",
        "not discordant",
    ]


def test_peptide_clusters_marks_every_row_with_its_dpf_and_call(
    planted: DiscoveryResult,
) -> None:
    figure = plot.peptide_clusters(planted, "P1")

    axes = figure.axes[0]
    markers = [line for line in axes.lines if line.get_linestyle() == "None"]
    gaps = [line for line in axes.lines if line.get_linestyle() == "-"]
    rows = {
        (
            to_hex(line.get_markeredgecolor()),
            to_hex(line.get_markerfacecolor()),
        ): sorted(float(row) for row in line.get_ydata())
        for line in markers
    }
    assert rows == {
        (GRAY, WHITE): [3.0, 4.0, 5.0, 6.0, 7.0],
        (BLUE, BLUE): [1.0, 2.0],
        (INK, INK): [0.0],
    }
    # Two cluster boundaries, each one line across and one line down.
    assert len(gaps) == 4
    assert {to_hex(line.get_color()) for line in gaps} == {WHITE}


def test_peptide_figures_reject_a_protein_outside_the_results(
    planted: DiscoveryResult,
) -> None:
    with pytest.raises(ProteoForgeValidationError, match="'P9' is not in the results"):
        plot.peptide_profiles(planted, "P9")
    with pytest.raises(ProteoForgeValidationError, match="'P9' is not in the results"):
        plot.peptide_clusters(planted, "P9")


def test_peptide_figures_name_min_peptides_for_a_dropped_protein() -> None:
    frame = _planted_frame().filter(
        (pl.col("protein_id") == "P1") | pl.col("peptide_id").is_in(["PEP0", "PEP1"])
    )
    config = Config(
        control_condition="control",
        conditions=CONDITIONS,
        input_is_log2=True,
        n_jobs=1,
    )
    with pytest.warns(UserWarning, match="P2"):
        result = discover(frame, config)

    with pytest.raises(
        ProteoForgeValidationError,
        match=r"'P2' was left out of the run: it has fewer than 4 peptides",
    ):
        plot.peptide_profiles(result, "P2")


def test_peptide_figures_name_the_extra_when_matplotlib_is_missing(
    planted: DiscoveryResult, monkeypatch: pytest.MonkeyPatch
) -> None:
    # None in sys.modules makes ``import matplotlib`` fail as if not installed.
    monkeypatch.setitem(sys.modules, "matplotlib", None)

    for draw in (plot.peptide_profiles, plot.peptide_clusters):
        with pytest.raises(
            ProteoForgeMissingExtraError,
            match=r'pip install "proteoforge\[plots\]"',
        ):
            draw(planted, "P1")


def test_peptide_figures_keep_the_error_of_a_broken_matplotlib(
    planted: DiscoveryResult, monkeypatch: pytest.MonkeyPatch
) -> None:
    real_import = builtins.__import__

    def _import(name: str, *args: object, **kwargs: object) -> object:
        if name == "matplotlib":
            raise ModuleNotFoundError("No module named 'kiwisolver'", name="kiwisolver")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _import)

    with pytest.raises(ModuleNotFoundError, match="kiwisolver") as raised:
        plot.peptide_profiles(planted, "P1")
    assert not isinstance(raised.value, ProteoForgeMissingExtraError)


def test_importing_proteoforge_does_not_import_matplotlib() -> None:
    code = (
        "import sys\n"
        "import proteoforge\n"
        "import proteoforge.plot\n"
        "assert proteoforge.plot.peptide_profiles\n"
        "leaked = sorted(m for m in sys.modules if m.split('.')[0] == 'matplotlib')\n"
        "assert not leaked, leaked\n"
    )
    completed = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=False
    )
    assert completed.returncode == 0, completed.stderr


def test_figure_data_matches_the_profiles_that_were_clustered(
    planted: DiscoveryResult,
) -> None:
    blocks = build_profile_blocks(planted.dataset, planted.discordance)

    for block in blocks:
        data = protein_figure_data(planted, block.protein_id)

        assert data.peptide_ids == block.peptide_ids
        assert data.condition_levels == block.condition_levels
        np.testing.assert_array_equal(data.profiles, block.profiles)
        np.testing.assert_array_equal(data.is_discordant, block.is_discordant)


def test_figures_of_a_saved_folder_show_the_numbers_of_the_run(
    planted: DiscoveryResult, tmp_path
) -> None:
    saved = read_results(planted.save(tmp_path / "results"))

    for protein_id in ("P1", "P2"):
        live = protein_figure_data(planted, protein_id)
        read = protein_figure_data(saved, protein_id)

        assert read.peptide_ids == live.peptide_ids
        assert read.condition_levels == live.condition_levels
        np.testing.assert_array_equal(read.profiles, live.profiles)
        np.testing.assert_array_equal(read.is_discordant, live.is_discordant)
        np.testing.assert_array_equal(read.cluster_id, live.cluster_id)
        np.testing.assert_array_equal(read.dpf_id, live.dpf_id)
    assert isinstance(plot.peptide_profiles(saved, "P1"), Figure)
    assert isinstance(plot.peptide_clusters(saved, "P1"), Figure)


def test_figures_of_a_saved_folder_name_a_protein_that_was_left_out(
    tmp_path,
) -> None:
    frame = _planted_frame().filter(
        (pl.col("protein_id") == "P1") | pl.col("peptide_id").is_in(["PEP0", "PEP1"])
    )
    config = Config(
        control_condition="control",
        conditions=CONDITIONS,
        input_is_log2=True,
        n_jobs=1,
    )
    with pytest.warns(UserWarning, match="P2"):
        saved = read_results(discover(frame, config).save(tmp_path / "results"))

    with pytest.raises(
        ProteoForgeValidationError,
        match=r"'P2' was left out of the run: it has fewer than 4 peptides",
    ):
        plot.peptide_clusters(saved, "P2")
    with pytest.raises(ProteoForgeValidationError, match="'P9' is not in the results"):
        plot.peptide_profiles(saved, "P9")


def test_figure_data_takes_clusters_and_dpfs_from_the_results(
    planted: DiscoveryResult,
) -> None:
    data = protein_figure_data(planted, "P1")

    assert data.protein_id == "P1"
    assert data.peptide_ids == tuple(f"PEP{i}" for i in range(8))
    assert data.cluster_id.tolist() == [2, 2, 1, 3, 3, 3, 3, 3]
    assert data.dpf_id.tolist() == [1, 1, -1, 0, 0, 0, 0, 0]
    assert data.is_discordant.tolist() == [True, True, True] + [False] * 5


def test_scaled_distances_are_euclidean_distances_over_the_largest() -> None:
    profiles = np.array([[0.0, 0.0], [3.0, 4.0], [6.0, 8.0], [0.0, 1.0]])

    scaled = scaled_distances(profiles)

    # NumPy oracle: norms of the pairwise differences; the largest is 10.
    oracle = np.linalg.norm(profiles[:, None, :] - profiles[None, :, :], axis=2)
    np.testing.assert_allclose(scaled, oracle / 10.0, rtol=1e-10, atol=1e-12)
    assert scaled.max() == 1.0


@pytest.mark.parametrize(
    "profiles",
    [np.array([[1.0, 2.0, 3.0]]), np.ones((3, 2))],
    ids=["one-peptide", "equal-profiles"],
)
def test_scaled_distances_are_zero_when_no_two_profiles_differ(
    profiles: np.ndarray,
) -> None:
    scaled = scaled_distances(profiles)

    np.testing.assert_array_equal(scaled, np.zeros((len(profiles), len(profiles))))


def test_draw_profiles_fills_the_markers_of_discordant_peptides() -> None:
    data = _figure_data([1, 1, -1], [True, False, True])

    axes = draw_profiles(data).axes[0]

    faces = [to_hex(line.get_markerfacecolor()) for line in axes.lines]
    edges = [to_hex(line.get_markeredgecolor()) for line in axes.lines]
    assert faces == [BLUE, WHITE, INK]
    assert edges == [WHITE, BLUE, WHITE]


def test_draw_profiles_adds_the_fill_key_only_when_both_fills_are_drawn() -> None:
    both = draw_profiles(_figure_data([0, 1, 1], [False, True, False]))
    filled = draw_profiles(_figure_data([0, 1, 1], [False, True, True]))

    assert _legend_labels(both) == [
        "dPF_0, canonical (1 peptide)",
        "dPF_1 (2 peptides)",
        " ",
        "discordant",
        "not discordant",
    ]
    assert _legend_labels(filled) == [
        "dPF_0, canonical (1 peptide)",
        "dPF_1 (2 peptides)",
    ]


def test_draw_profiles_keeps_the_color_of_a_dpf_when_another_is_absent() -> None:
    data = _figure_data([1, 3, 3], [True, True, True])

    axes = draw_profiles(data).axes[0]

    assert [to_hex(line.get_color()) for line in axes.lines] == [BLUE, AQUA, AQUA]


@pytest.mark.parametrize(
    ("last", "label"),
    [(8, "dPF_8 (1 peptide)"), (10, "dPF_8 to dPF_10 (3 peptides)")],
    ids=["one-beyond-seven", "several-beyond-seven"],
)
def test_draw_profiles_gives_every_dpf_from_the_eighth_on_one_color(
    last: int, label: str
) -> None:
    dpf_id = list(range(1, last + 1))
    data = _figure_data(dpf_id, [True] * len(dpf_id))

    figure = draw_profiles(data)

    colors = [to_hex(line.get_color()) for line in figure.axes[0].lines]
    assert len(set(colors[:7])) == 7
    assert colors[7:] == [RED] * (last - 7)
    assert _legend_labels(figure)[-1] == label
    # More than four line ends: the legend alone names them.
    assert list(figure.axes[0].texts) == []


def test_draw_profiles_names_each_lone_peptide_at_its_own_line_end() -> None:
    data = _figure_data(
        [0, 1, 1, -1, -1],
        [False, True, True, True, True],
        ends=[0.0, 2.0, 2.2, 5.0, -4.0],
    )

    axes = draw_profiles(data).axes[0]

    named = [(text.get_text(), round(text.xy[1], 6)) for text in axes.texts]
    assert named == [("dPF_1", 2.1), ("dPF_-1", 5.0), ("dPF_-1", -4.0)]


def test_draw_profiles_leaves_line_end_names_out_when_they_would_touch() -> None:
    data = _figure_data([1, 2, 0], [True, True, False], ends=[5.0, 5.1, 0.0])

    figure = draw_profiles(data)

    assert list(figure.axes[0].texts) == []
    assert _legend_labels(figure) == [
        "dPF_0, canonical (1 peptide)",
        "dPF_1 (1 peptide)",
        "dPF_2 (1 peptide)",
    ]


def test_draw_profiles_slants_long_condition_names() -> None:
    short = _figure_data([0, 0], [False, False])
    levels = tuple(f"condition number {i:02d}" for i in range(6))
    long = _figure_data([0, 0], [False, False], condition_levels=levels)

    short_labels = draw_profiles(short).axes[0].get_xticklabels()
    long_labels = draw_profiles(long).axes[0].get_xticklabels()

    assert {label.get_rotation() for label in short_labels} == {0.0}
    assert {label.get_rotation() for label in long_labels} == {30.0}
    assert [label.get_text() for label in long_labels] == list(levels)


def test_figures_draw_ids_with_dollar_signs_as_written() -> None:
    # matplotlib reads text between two dollar signs as math, and fails on
    # some of it when the figure is drawn.
    data = replace(
        _figure_data(
            [0, 1],
            [False, True],
            peptide_ids=["PEP$\\frac$", "PEP$A$B"],
            condition_levels=("ctrl$1", "treat$\\frac$"),
        ),
        protein_id="SYN$\\frac$",
    )

    profiles = draw_profiles(data)
    clusters = draw_clusters(data)
    for figure in (profiles, clusters):
        figure.savefig(io.BytesIO(), format="png")

    assert profiles.axes[0].get_title(loc="left") == "SYN$\\frac$: peptide profiles"
    assert [label.get_text() for label in profiles.axes[0].get_xticklabels()] == [
        "ctrl$1",
        "treat$\\frac$",
    ]
    names = [label.get_text() for label in clusters.axes[0].get_yticklabels()]
    assert sorted(names) == ["PEP$A$B", "PEP$\\frac$"]


def test_draw_profiles_thins_the_lines_of_a_protein_with_many_peptides() -> None:
    few = draw_profiles(_figure_data([1] * 5, [True] * 5)).axes[0].lines[0]
    many = draw_profiles(_figure_data([1] * 150, [True] * 150)).axes[0].lines[0]

    assert many.get_linewidth() < few.get_linewidth()
    assert many.get_markersize() < few.get_markersize()


def test_draw_clusters_keeps_the_map_square_and_every_label_inside() -> None:
    names = [f"PROTEIN-{'ACDEFGHIKLMNPQRSTVWY' * 3}-{i}" for i in range(12)]
    data = _figure_data(
        [0] * 8 + [1, 1, -1, -1],
        [False] * 8 + [True, False, True, True],
        cluster_id=[1] * 8 + [2, 2, 3, 4],
        peptide_ids=names,
    )

    figure = draw_clusters(data)

    axes = figure.axes[0]
    width, height = figure.get_size_inches()
    box = axes.get_position()
    # 12 peptides give a map of 1.6 + 0.2 * 12 inches.
    np.testing.assert_allclose([box.width * width, box.height * height], [4.0, 4.0])
    inked = figure.get_tightbbox()
    assert inked.x0 >= 0.0
    assert inked.y0 >= 0.0
    assert inked.x1 <= width
    assert inked.y1 <= height
    shown = [label.get_text() for label in axes.get_yticklabels()]
    assert shown[0] == "PROTEIN-ACDEF...LMNPQRSTVWY-0"
    assert max(len(name) for name in shown) <= 30


def test_draw_clusters_counts_the_peptides_instead_of_naming_too_many() -> None:
    named = draw_clusters(_figure_data([0] * 60, [False] * 60)).axes[0]
    counted = draw_clusters(_figure_data([0] * 61, [False] * 61)).axes[0]

    assert len(named.get_yticklabels()) == 60
    assert named.get_ylabel() == ""
    assert counted.get_yticklabels() == []
    assert counted.get_ylabel() == "61 peptides, ordered by cluster"


def test_draw_clusters_leaves_out_cluster_numbers_that_would_touch() -> None:
    # 80 peptides in a map of 8 inches: a tenth of an inch per peptide.
    cluster_id = [1] * 40 + list(range(2, 12)) + [12] * 30
    data = _figure_data([0] * 80, [False] * 80, cluster_id=cluster_id)

    axes = draw_clusters(data).axes[0]

    assert [label.get_text() for label in axes.get_xticklabels()] == [
        "1",
        "2",
        "5",
        "8",
        "11",
        "12",
    ]


def test_figure_shows_itself_in_a_notebook_at_twice_its_pixels() -> None:
    figure = draw_profiles(_figure_data([0, 1], [False, True]))

    png, metadata = figure._repr_png_()

    width, height = (round(value) for value in figure.get_size_inches() * figure.dpi)
    assert metadata == {"width": width, "height": height}
    assert _png_size(png) == (2 * width, 2 * height)
