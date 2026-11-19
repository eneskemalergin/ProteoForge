"""Tests for the check that runs before the wiki is published."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

REPOSITORY = Path(__file__).resolve().parents[1]
WIKI_CHECK = REPOSITORY / ".github" / "scripts" / "wiki_check.py"

pytestmark = pytest.mark.skipif(
    not WIKI_CHECK.is_file(),
    reason="the wiki and its check are not part of the source distribution",
)

# The smallest PNG file: an 8-byte signature is all the check looks at.
PNG = b"\x89PNG\r\n\x1a\n"


def _run(wiki_dir: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(WIKI_CHECK), str(wiki_dir)],
        check=False,
        capture_output=True,
        text=True,
    )


def _write(wiki_dir: Path, **pages: str) -> Path:
    """Write a wiki of the three required pages plus ``pages``."""
    wiki_dir.mkdir()
    contents = {
        "Home": "# Home\n\n## Start here\n",
        "_Sidebar": "- [Home](Home)\n",
        "_Footer": "[Home](Home)\n",
        **pages,
    }
    for name, content in contents.items():
        (wiki_dir / f"{name}.md").write_text(content, encoding="utf-8")
    return wiki_dir


def _errors(wiki_dir: Path) -> list[str]:
    result = _run(wiki_dir)
    assert result.returncode == 1, result.stdout
    return result.stderr.splitlines()


def test_wiki_check_passes_the_wiki_of_this_repository() -> None:
    result = _run(REPOSITORY / "wiki")

    assert result.returncode == 0, result.stderr
    assert result.stdout.startswith("checked ")
    assert result.stderr == ""


def test_wiki_check_accepts_links_by_page_name_with_an_anchor(tmp_path: Path) -> None:
    wiki = _write(
        tmp_path / "wiki",
        **{
            "Quick-Start": (
                "# Quick start\n\n## 1. The `matrix.csv` file\n\n## Read it, twice\n\n"
                "## Read it, twice\n"
            ),
            "Other": (
                "[home](Home#start-here) [[Quick Start]] [[Quick-Start|shown]]\n"
                "[file](Quick-Start#1-the-matrixcsv-file)\n"
                "[again](quick_start#read-it-twice-1) [here](#heading)\n\n## Heading\n"
                '<a href="Quick-Start">in HTML</a> [out](https://example.org/x.md)\n'
            ),
        },
    )

    result = _run(wiki)

    assert result.returncode == 0, result.stderr
    assert result.stdout == f"checked 5 pages and 0 images in {wiki}\n"


def test_wiki_check_reports_a_link_to_a_missing_page_or_heading(
    tmp_path: Path,
) -> None:
    wiki = _write(
        tmp_path / "wiki",
        Other=(
            "# Other\n\n[gone](Missing) and [[Also Missing]]\n\n"
            "[no such heading](Home#nowhere)\n[file](Home.md)\n"
            '<a href="Lost">in HTML</a>\n'
        ),
    )

    assert _errors(wiki) == [
        "wiki/Other.md:3: link to a missing page, Missing",
        "wiki/Other.md:3: link to a missing page, Also Missing",
        "wiki/Other.md:5: link to a missing heading, Home#nowhere",
        "wiki/Other.md:6: link to a file, Home.md; a wiki link names the page "
        "without .md",
        "wiki/Other.md:7: link to a missing page, Lost",
    ]


def test_wiki_check_does_not_read_links_inside_code(tmp_path: Path) -> None:
    wiki = _write(
        tmp_path / "wiki",
        Other=(
            "# Other\n\n```markdown\n[gone](Missing)\n## Not a heading\n```\n\n"
            "`[[Missing]]` and ~~~\n\n~~~text\n[gone](Missing)\n~~~\n"
        ),
    )

    assert _run(wiki).returncode == 0
    # A heading inside a fence gives no anchor to link to.
    (wiki / "Other.md").write_text(
        "```\n## Fenced\n```\n[x](#fenced)\n", encoding="utf-8"
    )
    assert _errors(wiki) == ["wiki/Other.md:4: link to a missing heading, #fenced"]


def test_wiki_check_follows_an_image_in_each_form_to_the_assets_folder(
    tmp_path: Path,
) -> None:
    wiki = _write(
        tmp_path / "wiki",
        Other=(
            "# Other\n\n![a](assets/a.png)\n"
            '<img alt="b" src="/owner/repo/wiki/assets/b.png">\n'
            '<source srcset="https://github.com/owner/repo/wiki/assets/c.png">\n'
            '<img alt="elsewhere" src="https://example.org/d.png">\n'
        ),
    )
    (wiki / "assets").mkdir()
    for name in ("a.png", "b.png", "c.png"):
        (wiki / "assets" / name).write_bytes(PNG)

    result = _run(wiki)

    assert result.returncode == 0, result.stderr
    assert result.stdout == f"checked 4 pages and 3 images in {wiki}\n"


def test_wiki_check_reports_a_missing_image_and_an_image_no_page_shows(
    tmp_path: Path,
) -> None:
    wiki = _write(tmp_path / "wiki", Other="# Other\n\n![a](assets/absent.png)\n")
    (wiki / "assets").mkdir()
    (wiki / "assets" / "unused.png").write_bytes(PNG)

    assert _errors(wiki) == [
        "wiki/Other.md:3: image that is not in the folder, assets/absent.png",
        "wiki/assets/unused.png: no page shows this image",
    ]


def test_wiki_check_reports_what_cannot_be_published(tmp_path: Path) -> None:
    wiki = _write(tmp_path / "wiki", Empty="", **{"quick start": "# One\n"})
    (wiki / "Quick-Start.md").write_text("# Two\n", encoding="utf-8")
    (wiki / "notes.txt").write_text("not a page\n", encoding="utf-8")
    (wiki / "drafts").mkdir()
    (wiki / "assets").mkdir()
    (wiki / "assets" / "figure.svg").write_text("<svg/>\n", encoding="utf-8")
    (wiki / "assets" / "empty.png").write_bytes(b"")
    (wiki / "_Footer.md").unlink()

    assert _errors(wiki) == [
        "wiki/assets/empty.png: the image is empty",
        "wiki/assets/figure.svg: only PNG images are published",
        "wiki/drafts: not a page; only pages and assets/ are published",
        "wiki/Empty.md: the page is empty",
        "wiki/notes.txt: not a Markdown page",
        "wiki/Quick-Start.md: same wiki address as quick start.md",
        "wiki/_Footer.md: the page is required and missing",
    ]


def test_wiki_check_reports_a_folder_that_does_not_exist(tmp_path: Path) -> None:
    missing = tmp_path / "nowhere"

    assert _errors(missing) == [f"{missing}: the wiki folder does not exist"]
