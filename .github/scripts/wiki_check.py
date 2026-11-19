#!/usr/bin/env python3
"""Check the wiki source folder before it is published as the GitHub wiki."""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from urllib.parse import unquote

REQUIRED_PAGES = ("Home", "_Sidebar", "_Footer")
ASSET_DIR = "assets"

# Characters that some file systems refuse in a file name.
_NOT_PORTABLE = re.compile(r'[\\/:*?"<>|]')
_FENCE = re.compile(r"^ {0,3}(`{3,}|~{3,})")
_INLINE_CODE = re.compile(r"`+[^`\n]*`+")
_HEADING = re.compile(r"^#{1,6}[ \t]+(.+?)[ \t]*#*[ \t]*$", re.MULTILINE)
_WIKI_LINK = re.compile(r"\[\[([^\]\n]+)\]\]")
_MARKDOWN_LINK = re.compile(r"(?<!!)\[[^\]\n]*\]\(([^)\s]+)[^)\n]*\)")
_HTML_LINK = re.compile(r"""<a\s[^>]*?href\s*=\s*["']([^"']+)["']""")
_IMAGE = re.compile(
    r"""(?:src|srcset)\s*=\s*["']([^"']+)["']|!\[[^\]\n]*\]\(([^)\s]+)"""
)
# The wiki's own images, written from the site root or with the host. The
# Home page is served one level above the other pages, so a relative path
# works on every page but that one.
_OWN_IMAGE = re.compile(r"^(?:https://github\.com)?/[^/]+/[^/]+/wiki/(assets/[^/?#]+)$")
_EXTERNAL = re.compile(r"^(?:[a-z][a-z0-9+.-]*:|//)", re.IGNORECASE)


def page_key(name: str) -> str:
    """
    Return the key under which GitHub's wiki finds a page.

    Parameters
    ----------
    name
        Page name as written in a link or as a file name without ``.md``.

    Returns
    -------
    str
        The name in lower case, with every run of spaces, hyphens, and
        underscores as one hyphen. Two pages with one key collide.
    """
    return re.sub(r"[\s_-]+", "-", unquote(name).strip().casefold())


def heading_anchor(heading: str) -> str:
    """
    Return the anchor GitHub gives a heading.

    Parameters
    ----------
    heading
        Heading text without its ``#`` marks.

    Returns
    -------
    str
        The text in lower case, without code marks, emphasis marks, and
        punctuation, with each space as a hyphen.
    """
    text = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", heading)
    text = re.sub(r"[`*]", "", text).strip().lower()
    text = re.sub(r"[^\w\- ]", "", text)
    return text.replace(" ", "-")


def without_fences(text: str) -> str:
    """
    Blank out fenced code, keeping every line and its length.

    Parameters
    ----------
    text
        Markdown source of one page.

    Returns
    -------
    str
        The source with the lines of every fenced block, the fences
        included, replaced by spaces.
    """
    out: list[str] = []
    fence: str | None = None
    for line in text.splitlines(keepends=True):
        opening = _FENCE.match(line)
        if fence is None and opening is None:
            out.append(line)
            continue
        out.append(re.sub(r"[^\n]", " ", line))
        if fence is None and opening is not None:
            fence = opening.group(1)
        elif fence is not None and _closes(line, fence):
            fence = None
    return "".join(out)


def _closes(line: str, fence: str) -> bool:
    """Whether a line closes a block opened by ``fence``: the same mark, as long."""
    marks = line.strip()
    return marks.startswith(fence) and set(marks) == {fence[0]}


def without_code(text: str) -> str:
    """
    Blank out fenced and inline code, keeping every line and its length.

    Parameters
    ----------
    text
        Markdown source of one page.

    Returns
    -------
    str
        The source with code replaced by spaces, so that text that only
        looks like a link inside code is not read as one.
    """
    return _INLINE_CODE.sub(
        lambda found: " " * len(found.group(0)), without_fences(text)
    )


def anchors_of(text: str) -> set[str]:
    """
    Return the anchors of a page's headings.

    Parameters
    ----------
    text
        Markdown source of one page, with fenced code blanked out. Inline
        code stays, because a heading may hold some.

    Returns
    -------
    set of str
        One anchor per heading. A repeated heading gets ``-1``, ``-2``, and
        so on, as on GitHub.
    """
    anchors: set[str] = set()
    for found in _HEADING.finditer(text):
        base = heading_anchor(found.group(1))
        anchor, repeat = base, 0
        while anchor in anchors:
            repeat += 1
            anchor = f"{base}-{repeat}"
        anchors.add(anchor)
    return anchors


def _line(text: str, position: int) -> int:
    return text.count("\n", 0, position) + 1


def _check_files(wiki_dir: Path) -> tuple[list[str], dict[str, Path], set[str]]:
    """Check what the folder holds; return errors, pages by key, and images."""
    errors: list[str] = []
    pages: dict[str, Path] = {}
    images: set[str] = set()
    for entry in sorted(wiki_dir.iterdir(), key=lambda path: path.name.casefold()):
        where = f"{wiki_dir.name}/{entry.name}"
        if entry.name == ASSET_DIR and entry.is_dir() and not entry.is_symlink():
            for image in sorted(entry.iterdir()):
                inside = f"{where}/{image.name}"
                if image.is_symlink() or not image.is_file():
                    errors.append(f"{inside}: not a regular file")
                elif image.suffix != ".png":
                    errors.append(f"{inside}: only PNG images are published")
                elif _NOT_PORTABLE.search(image.name):
                    errors.append(
                        f"{inside}: the name has a character that is not portable"
                    )
                elif image.stat().st_size == 0:
                    errors.append(f"{inside}: the image is empty")
                else:
                    images.add(f"{ASSET_DIR}/{image.name}")
            continue
        if entry.is_symlink() or not entry.is_file():
            errors.append(
                f"{where}: not a page; only pages and {ASSET_DIR}/ are published"
            )
            continue
        if entry.suffix != ".md":
            errors.append(f"{where}: not a Markdown page")
            continue
        if _NOT_PORTABLE.search(entry.name):
            errors.append(f"{where}: the name has a character that is not portable")
        if entry.stat().st_size == 0:
            errors.append(f"{where}: the page is empty")
        key = page_key(entry.stem)
        if key in pages:
            errors.append(f"{where}: same wiki address as {pages[key].name}")
        else:
            pages[key] = entry
    for name in REQUIRED_PAGES:
        if page_key(name) not in pages:
            errors.append(
                f"{wiki_dir.name}/{name}.md: the page is required and missing"
            )
    return errors, pages, images


def _check_link(
    target: str, pages: dict[str, Path], anchors: dict[str, set[str]], own: str
) -> str | None:
    """Return what is wrong with a link target, or None."""
    target = unquote(target.strip())
    if _EXTERNAL.match(target):
        return None
    name, _, anchor = target.partition("#")
    if name.casefold().endswith(".md"):
        return f"link to a file, {target}; a wiki link names the page without .md"
    key = page_key(name) if name else own
    if key not in pages:
        return f"link to a missing page, {target}"
    if anchor and anchor not in anchors[key]:
        return f"link to a missing heading, {target}"
    return None


def check(wiki_dir: Path) -> list[str]:
    """
    Check a wiki source folder.

    Parameters
    ----------
    wiki_dir
        Folder with the pages as top-level ``.md`` files and the images in
        ``assets/``.

    Returns
    -------
    list of str
        One line per problem, empty when the folder can be published: an
        entry that is not a page or an image, an empty or badly named file,
        two pages with one address, a missing required page, a link to a
        page or heading that does not exist, an image a page shows and the
        folder lacks, and an image no page shows.
    """
    if not wiki_dir.is_dir():
        return [f"{wiki_dir}: the wiki folder does not exist"]
    errors, pages, images = _check_files(wiki_dir)

    sources: dict[str, str] = {}
    for key, path in pages.items():
        try:
            sources[key] = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as error:
            errors.append(
                f"{wiki_dir.name}/{path.name}: cannot be read as UTF-8 ({error})"
            )
            sources[key] = ""
    anchors = {key: anchors_of(without_fences(text)) for key, text in sources.items()}

    shown: set[str] = set()
    for key, path in pages.items():
        text = without_code(sources[key])
        where = f"{wiki_dir.name}/{path.name}"
        targets = [
            (found.start(), found.group(1)) for found in _MARKDOWN_LINK.finditer(text)
        ]
        targets += [
            (found.start(), found.group(1)) for found in _HTML_LINK.finditer(text)
        ]
        targets += [
            (found.start(), found.group(1).partition("|")[0])
            for found in _WIKI_LINK.finditer(text)
        ]
        for position, target in sorted(targets):
            problem = _check_link(target, pages, anchors, key)
            if problem is not None:
                errors.append(f"{where}:{_line(text, position)}: {problem}")
        for found in _IMAGE.finditer(text):
            reference = (found.group(1) or found.group(2)).strip()
            own = _OWN_IMAGE.match(reference)
            if own is not None:
                reference = own.group(1)
            elif _EXTERNAL.match(reference):
                continue
            if reference in images:
                shown.add(reference)
            else:
                line = _line(text, found.start())
                errors.append(
                    f"{where}:{line}: image that is not in the folder, {reference}"
                )
    for image in sorted(images - shown):
        errors.append(f"{wiki_dir.name}/{image}: no page shows this image")
    return errors


def main() -> int:
    """Check the folder named on the command line; return the exit status."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wiki_dir", nargs="?", type=Path, default=Path("wiki"))
    args = parser.parse_args()

    errors = check(args.wiki_dir)
    for error in errors:
        print(error, file=sys.stderr)
    if errors:
        return 1
    n_pages = sum(1 for path in args.wiki_dir.iterdir() if path.suffix == ".md")
    n_images = sum(1 for _ in (args.wiki_dir / ASSET_DIR).glob("*.png"))
    print(f"checked {n_pages} pages and {n_images} images in {args.wiki_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
