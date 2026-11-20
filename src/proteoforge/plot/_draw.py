"""Matplotlib drawing of one protein's figures."""

from __future__ import annotations

import io
from dataclasses import dataclass
from itertools import pairwise
from typing import TYPE_CHECKING

import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.transforms import blended_transform_factory, offset_copy

from proteoforge.plot._data import scaled_distances

if TYPE_CHECKING:
    import numpy.typing as npt
    from matplotlib.axes import Axes
    from matplotlib.legend import Legend

    from proteoforge.plot._data import ProteinFigureData

# One hue per dPF, in a fixed order that keeps neighboring hues apart for
# readers with a color-vision deficiency. A dPF never takes another slot:
# dPF_1 is always the first hue.
_DPF_HUES = (
    "#257de0",
    "#f47230",
    "#00b894",
    "#f2a600",
    "#ee7fac",
    "#008a17",
    "#6a4ce2",
    "#ec4647",
)
# One hue, light to dark: a larger distance is darker.
_DISTANCE_RAMP = (
    "#cce3fd",
    "#9dc8f7",
    "#6aabf1",
    "#338ced",
    "#2370cd",
    "#1757ac",
    "#0e3d7e",
)
_SURFACE = "#ffffff"
_INK = "#191919"
_INK_SECONDARY = "#666666"
_CANONICAL = "#a8a8a8"
_GRID = "#e7e7e7"
_AXIS = "#c2c2c2"

_LINE_WIDTH = 1.6
_CANONICAL_LINE_WIDTH = 1.0
_MARKER_SIZE = 6.5
_MARKER_EDGE_WIDTH = 1.2
# Direct labels are drawn for up to this many line ends; the legend carries more.
_MAX_DIRECT_LABELS = 4
# Peptide names are printed beside the distance map up to this many peptides.
_MAX_NAMED_PEPTIDES = 60
# A longer peptide name is cut in the middle.
_MAX_NAME_LENGTH = 30
# Condition names longer than this in total are slanted so that they stay apart.
_MAX_LEVEL_CHARACTERS = 60


class ProteinFigure(Figure):
    """
    A figure that a notebook shows without pyplot.

    A Jupyter kernel prints a figure built outside pyplot as text unless the
    figure brings its own image. The figure stays outside pyplot so that
    nothing holds it once the caller drops it.
    """

    def _repr_png_(self) -> tuple[bytes, dict[str, int]]:
        # Twice the pixels at the same displayed size, for high-density screens.
        buffer = io.BytesIO()
        self.savefig(buffer, format="png", dpi=2 * self.dpi)
        width, height = self.get_size_inches() * self.dpi
        return buffer.getvalue(), {"width": round(width), "height": round(height)}


@dataclass(frozen=True)
class _Group:
    """The peptides that share one legend entry, and how they are drawn."""

    name: str
    color: str
    marker: str
    members: npt.NDArray[np.intp]
    note: str = ""
    is_canonical: bool = False
    is_alone: bool = False

    @property
    def legend_label(self) -> str:
        n_members = int(self.members.size)
        noun = "peptide" if n_members == 1 else "peptides"
        name = f"{self.name}, {self.note}" if self.note else self.name
        return f"{name} ({n_members} {noun})"


def draw_profiles(data: ProteinFigureData) -> ProteinFigure:
    """
    Draw one line per peptide through its condition medians, colored by dPF.

    Parameters
    ----------
    data
        One protein's profiles, calls, clusters, and dPFs.

    Returns
    -------
    ProteinFigure
        One axes with a line per peptide, and the legend beside it.
    """
    groups = _dpf_groups(data.dpf_id)
    positions = np.arange(len(data.condition_levels))
    # Many peptides: thinner lines and smaller markers keep them apart.
    density = float(np.clip(1.0 - (len(data.peptide_ids) - 30) / 200.0, 0.6, 1.0))

    figure = ProteinFigure(figsize=(7.6, 4.2), layout="constrained")
    figure.set_facecolor(_SURFACE)
    axes = figure.add_subplot()
    for layer, group in enumerate(groups):
        line_width = _CANONICAL_LINE_WIDTH if group.is_canonical else _LINE_WIDTH
        for member in group.members:
            face, edge = _marker_colors(group, discordant=data.is_discordant[member])
            axes.plot(
                positions,
                data.profiles[member],
                color=group.color,
                linewidth=max(line_width * density, 0.8),
                marker=None if group.is_canonical else group.marker,
                markersize=_MARKER_SIZE * density,
                markerfacecolor=face,
                markeredgecolor=edge,
                markeredgewidth=_MARKER_EDGE_WIDTH * density,
                solid_capstyle="round",
                solid_joinstyle="round",
                zorder=2 + layer,
            )

    levels = list(data.condition_levels)
    # IDs and names are drawn as written: matplotlib reads text between two
    # dollar signs as math, and fails on some of it.
    axes.set_xticks(positions, labels=levels, parse_math=False)
    if sum(len(level) for level in levels) > _MAX_LEVEL_CHARACTERS:
        axes.tick_params(axis="x", labelrotation=30)
        for tick_label in axes.get_xticklabels():
            tick_label.set_horizontalalignment("right")
    axes.set_xlim(-0.25, len(positions) - 0.75)
    axes.set_ylabel("Normalized intensity (median per condition)")
    axes.set_title(
        f"{data.protein_id}: peptide profiles",
        loc="left",
        color=_INK,
        parse_math=False,
    )
    _quiet_axes(axes)
    axes.grid(axis="y", color=_GRID, linewidth=0.8)
    axes.set_axisbelow(True)

    _label_line_ends(axes, data, groups, positions)
    _add_legend(figure, data, groups, with_lines=True)
    return figure


def draw_clusters(data: ProteinFigureData) -> ProteinFigure:
    """
    Draw the distances between the peptide profiles, peptides ordered by cluster.

    Parameters
    ----------
    data
        One protein's profiles, calls, clusters, and dPFs.

    Returns
    -------
    ProteinFigure
        A square map with its color bar below, a dPF marker beside each row,
        and the legend beside the map.
    """
    n_peptides = len(data.peptide_ids)
    # Peptides keep their sorted order inside a cluster.
    order = np.lexsort((np.arange(n_peptides), data.cluster_id))
    clusters = data.cluster_id[order]
    matrix = scaled_distances(data.profiles)[np.ix_(order, order)]

    # The map's side in inches and one row's height in points.
    side = float(np.clip(1.6 + 0.2 * n_peptides, 2.4, 8.0))
    row_height = side * 72.0 / n_peptides
    # A first size with a square box for the map; _fit_around_map sets the final one.
    figure = ProteinFigure(figsize=(side + 4.0, side + 2.0))
    figure.set_facecolor(_SURFACE)
    axes = figure.add_axes((0.0, 0.0, side / (side + 4.0), side / (side + 2.0)))
    image = axes.imshow(
        matrix,
        cmap=LinearSegmentedColormap.from_list("distance", _DISTANCE_RAMP),
        vmin=0.0,
        vmax=1.0,
        interpolation="nearest",
        aspect="equal",
    )
    gap_width = float(np.clip(0.4 * row_height, 0.5, 2.0))
    for boundary in np.flatnonzero(np.diff(clusters)) + 0.5:
        axes.axhline(boundary, color=_SURFACE, linewidth=gap_width)
        axes.axvline(boundary, color=_SURFACE, linewidth=gap_width)

    groups = _dpf_groups(data.dpf_id)
    row_of = np.empty(n_peptides, dtype=np.intp)
    row_of[order] = np.arange(n_peptides)
    marker_size = float(np.clip(0.8 * row_height, 1.5, _MARKER_SIZE))
    beside_rows = offset_copy(
        blended_transform_factory(axes.transAxes, axes.transData),
        fig=figure,
        x=-9.0,
        units="points",
    )
    for group in groups:
        for discordant in (True, False):
            members = group.members[data.is_discordant[group.members] == discordant]
            if members.size == 0:
                continue
            axes.plot(
                np.zeros(members.size),
                row_of[members],
                transform=beside_rows,
                linestyle="none",
                marker=group.marker,
                markersize=marker_size,
                markerfacecolor=group.color if discordant else _SURFACE,
                markeredgecolor=group.color,
                markeredgewidth=min(_MARKER_EDGE_WIDTH, marker_size / 5.0),
                clip_on=False,
            )
    axes.set_xlim(-0.5, n_peptides - 0.5)
    axes.set_ylim(n_peptides - 0.5, -0.5)

    starts = np.flatnonzero(np.r_[True, np.diff(clusters) != 0])
    centers = (starts + np.r_[starts[1:], n_peptides] - 1) / 2.0
    # Cluster numbers that would touch are left out, as on any axis that does
    # not label every tick. A number needs 0.2 inch, with two digits 0.28.
    number_width = 0.2 if clusters[-1] < 10 else 0.28
    shown = _spaced(centers, min_gap=number_width * 72.0 / row_height)
    axes.set_xticks(centers[shown], labels=[str(c) for c in clusters[starts][shown]])
    axes.xaxis.tick_top()
    axes.xaxis.set_label_position("top")
    axes.set_xlabel("Cluster")
    if n_peptides <= _MAX_NAMED_PEPTIDES:
        names = [_short_name(data.peptide_ids[index]) for index in order]
        font_size = float(np.clip(9.0 - 0.1 * (n_peptides - 15), 5.5, 9.0))
        axes.set_yticks(
            np.arange(n_peptides), labels=names, fontsize=font_size, parse_math=False
        )
    else:
        axes.set_yticks([])
        axes.set_ylabel(f"{n_peptides} peptides, ordered by cluster", labelpad=20)
    axes.tick_params(axis="y", pad=18, length=0)
    axes.tick_params(axis="x", length=0)
    _quiet_axes(axes)
    for spine in axes.spines.values():
        spine.set_visible(False)
    axes.set_title(
        f"{data.protein_id}: distances between peptide profiles",
        loc="left",
        color=_INK,
        parse_math=False,
    )

    bar_axes = figure.add_axes((0.0, 0.0, 0.1, 0.1))
    colorbar = figure.colorbar(image, cax=bar_axes, orientation="horizontal")
    colorbar.set_label("Euclidean distance (largest = 1)", color=_INK_SECONDARY)
    colorbar.outline.set_visible(False)
    bar_axes.tick_params(colors=_INK_SECONDARY, length=0)
    legend = _add_legend(figure, data, groups, with_lines=False)
    _fit_around_map(figure, axes, bar_axes, legend, side=side)
    return figure


def _fit_around_map(
    figure: ProteinFigure,
    axes: Axes,
    bar_axes: Axes,
    legend: Legend,
    *,
    side: float,
) -> None:
    """
    Size the figure around a square map and place the color bar and the legend.

    The text around the map is measured, so peptide names of any length fit
    and the map keeps its side. A layout engine is not used: it does not keep
    the margins of axes with a fixed aspect.

    Parameters
    ----------
    figure
        The figure to size.
    axes
        The map, in a square box.
    bar_axes
        The color bar, placed under the map.
    legend
        The legend, placed beside the map.
    side
        The map's side in inches.
    """
    dpi = figure.dpi
    left, top, _ = _text_around(axes, dpi)
    _, _, under_bar = _text_around(bar_axes, dpi)
    key = legend.get_window_extent()

    pad, gap, bar_gap, bar_height = 0.15, 0.3, 0.12, 0.13
    bar_width = min(side, 2.6)
    below = bar_gap + bar_height + under_bar
    width = pad + left + side + gap + key.width / dpi + pad
    height = pad + top + max(side + below, key.height / dpi) + pad
    figure.set_size_inches(width, height)

    x0, y1 = (pad + left) / width, 1.0 - (pad + top) / height
    axes.set_position((x0, y1 - side / height, side / width, side / height))
    bar_y0 = y1 - (side + bar_gap + bar_height) / height
    bar_axes.set_position((x0, bar_y0, bar_width / width, bar_height / height))
    legend.set_bbox_to_anchor((x0 + (side + gap) / width, y1))


def _text_around(axes: Axes, dpi: float) -> tuple[float, float, float]:
    """Inches that the text of an axes takes left of, above, and below its box."""
    box = axes.get_window_extent()
    # An axes that is not drawn has no extent beyond its box.
    around = axes.get_tightbbox() or box
    return (
        (box.x0 - around.x0) / dpi,
        (around.y1 - box.y1) / dpi,
        (box.y0 - around.y0) / dpi,
    )


def _dpf_groups(dpf_id: npt.NDArray[np.int64]) -> list[_Group]:
    """
    Group peptides by dPF, in drawing order: canonical, dPFs by number, singletons.

    dPF_1 to dPF_7 take the first seven hues. Every dPF from 8 on shares the
    eighth, because a ninth hue could not be told from the others.
    """
    groups: list[_Group] = []
    canonical = np.flatnonzero(dpf_id == 0)
    if canonical.size:
        groups.append(
            _Group(
                "dPF_0",
                _CANONICAL,
                "o",
                canonical,
                note="canonical",
                is_canonical=True,
            )
        )
    last_own_hue = len(_DPF_HUES) - 1
    for number in np.unique(dpf_id[(dpf_id >= 1) & (dpf_id <= last_own_hue)]):
        members = np.flatnonzero(dpf_id == number)
        groups.append(_Group(f"dPF_{number}", _DPF_HUES[int(number) - 1], "o", members))
    shared = np.flatnonzero(dpf_id > last_own_hue)
    if shared.size:
        first, last = int(dpf_id[shared].min()), int(dpf_id[shared].max())
        name = f"dPF_{first}" if first == last else f"dPF_{first} to dPF_{last}"
        groups.append(_Group(name, _DPF_HUES[last_own_hue], "o", shared))
    alone = np.flatnonzero(dpf_id == -1)
    if alone.size:
        groups.append(
            _Group("dPF_-1", _INK, "D", alone, note="on its own", is_alone=True)
        )
    return groups


def _marker_colors(group: _Group, *, discordant: bool | np.bool_) -> tuple[str, str]:
    """Face and edge: filled inside a surface ring when discordant, open otherwise."""
    return (group.color, _SURFACE) if discordant else (_SURFACE, group.color)


def _add_legend(
    figure: ProteinFigure,
    data: ProteinFigureData,
    groups: list[_Group],
    *,
    with_lines: bool,
) -> Legend:
    """
    Add the legend: one entry per dPF, then the two marker fills when both are drawn.

    With lines, as on the profiles, canonical peptides have no marker and the
    layout engine places the legend. Without them, as beside the distance map,
    every peptide has a marker and the caller places the legend.
    """
    handles: list[Line2D] = []
    for group in groups:
        handles.append(
            Line2D(
                [],
                [],
                color=group.color,
                linewidth=_CANONICAL_LINE_WIDTH if group.is_canonical else _LINE_WIDTH,
                linestyle="-" if with_lines else "none",
                marker=None if with_lines and group.is_canonical else group.marker,
                markersize=_MARKER_SIZE,
                markerfacecolor=_SURFACE if group.is_canonical else group.color,
                markeredgecolor=_SURFACE if with_lines else group.color,
                markeredgewidth=_MARKER_EDGE_WIDTH,
                label=group.legend_label,
            )
        )

    marked = data.dpf_id != 0 if with_lines else np.ones_like(data.is_discordant)
    calls = data.is_discordant[marked]
    if calls.any() and not calls.all():
        # An entry without a mark, as the gap between the two keys.
        handles.append(Line2D([], [], linestyle="none", label=" "))
        fills = (("discordant", _INK_SECONDARY), ("not discordant", _SURFACE))
        for label, face in fills:
            handles.append(
                Line2D(
                    [],
                    [],
                    linestyle="none",
                    marker="o",
                    markersize=_MARKER_SIZE,
                    markerfacecolor=face,
                    markeredgecolor=_INK_SECONDARY,
                    markeredgewidth=_MARKER_EDGE_WIDTH,
                    label=label,
                )
            )
    if with_lines:
        return figure.legend(
            handles=handles, loc="outside right upper", frameon=False, labelcolor=_INK
        )
    return figure.legend(
        handles=handles,
        loc="upper left",
        bbox_to_anchor=(0.0, 1.0),
        borderaxespad=0.0,
        borderpad=0.0,
        frameon=False,
        labelcolor=_INK,
    )


def _label_line_ends(
    axes: Axes,
    data: ProteinFigureData,
    groups: list[_Group],
    positions: npt.NDArray[np.intp],
) -> None:
    """
    Name the dPFs at the right end of their lines when the names stay apart.

    A dPF of several peptides is named once, at the mean of its line ends. A
    peptide on its own is named at its own end.
    """
    ends = data.profiles[:, -1]
    targets: list[tuple[str, float]] = []
    for group in groups:
        if group.is_canonical:
            continue
        if group.is_alone:
            targets.extend((group.name, float(end)) for end in ends[group.members])
        else:
            targets.append((group.name, float(ends[group.members].mean())))
    if not targets or len(targets) > _MAX_DIRECT_LABELS:
        return
    low, high = axes.get_ylim()
    clearance = 0.07 * (high - low)
    heights = sorted(height for _, height in targets)
    if any(upper - lower < clearance for lower, upper in pairwise(heights)):
        return
    for name, height in targets:
        axes.annotate(
            name,
            xy=(float(positions[-1]), height),
            xytext=(9, 0),
            textcoords="offset points",
            va="center",
            color=_INK,
            fontsize=9,
            annotation_clip=False,
        )


def _spaced(centers: npt.NDArray[np.float64], *, min_gap: float) -> list[int]:
    """Indices of the centers kept, left to right, so that neighbors are apart."""
    kept: list[int] = []
    for index, center in enumerate(centers):
        if not kept or center - centers[kept[-1]] >= min_gap:
            kept.append(index)
    return kept


def _short_name(name: str) -> str:
    """Cut a long peptide name in the middle, keeping both ends."""
    if len(name) <= _MAX_NAME_LENGTH:
        return name
    keep = (_MAX_NAME_LENGTH - 3) // 2
    return f"{name[:keep]}...{name[-keep:]}"


def _quiet_axes(axes: Axes) -> None:
    """Recede the frame: no top or right edge, gray axis lines and tick text."""
    axes.set_facecolor(_SURFACE)
    for side in ("top", "right"):
        axes.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        axes.spines[side].set_color(_AXIS)
    axes.tick_params(colors=_INK_SECONDARY, color=_AXIS)
    axes.xaxis.label.set_color(_INK_SECONDARY)
    axes.yaxis.label.set_color(_INK_SECONDARY)
