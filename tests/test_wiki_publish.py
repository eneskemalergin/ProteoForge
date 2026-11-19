"""Tests for the script that publishes the wiki folder to the wiki repository."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest

REPOSITORY = Path(__file__).resolve().parents[1]
WIKI_PUBLISH = REPOSITORY / ".github" / "scripts" / "wiki_publish.sh"

pytestmark = pytest.mark.skipif(
    not WIKI_PUBLISH.is_file() or not shutil.which("git") or not shutil.which("bash"),
    reason="needs git, bash, and the publish script, which is not in the "
    "source distribution",
)

PAGES = {
    "Home.md": "# Home\n\n[next](Second)\n",
    "Second.md": "# Second\n",
    "_Sidebar.md": "- [Home](Home)\n- [Second](Second)\n",
    "_Footer.md": "[Home](Home)\n",
}


class _Wiki:
    """A wiki folder, and a bare repository that stands in for the GitHub wiki."""

    def __init__(self, root: Path) -> None:
        self.source = root / "wiki"
        self.remote = root / "server" / "owner" / "repo.wiki.git"
        self.runner_temp = root / "runner"
        # No user or system git configuration: no signing, no hooks, no aliases.
        self.env = {
            "PATH": os.environ["PATH"],
            "HOME": str(root),
            "GIT_CONFIG_GLOBAL": os.devnull,
            "GIT_CONFIG_SYSTEM": os.devnull,
            "GITHUB_SERVER_URL": (root / "server").as_uri(),
            "GITHUB_REPOSITORY": "owner/repo",
            "GITHUB_SHA": "0123abc",
            "WIKI_TOKEN": "not-a-real-token",
            "RUNNER_TEMP": str(self.runner_temp),
        }
        self.source.mkdir()
        self.runner_temp.mkdir()
        for name, content in PAGES.items():
            (self.source / name).write_text(content, encoding="utf-8")

    def git(self, *args: str, cwd: Path | None = None) -> str:
        done = subprocess.run(
            ["git", *args],
            cwd=cwd,
            env=self.env,
            check=True,
            capture_output=True,
            text=True,
        )
        return done.stdout

    def create_remote(self) -> None:
        """Make the wiki repository with a first page, as GitHub does on first save."""
        self.remote.parent.mkdir(parents=True)
        self.git(
            "init", "--quiet", "--bare", "--initial-branch=master", str(self.remote)
        )
        seed = self.remote.parent / "seed"
        self.git("clone", "--quiet", str(self.remote), str(seed))
        (seed / "Home.md").write_text("Welcome to the wiki.\n", encoding="utf-8")
        (seed / "Old-Page.md").write_text("# Old\n", encoding="utf-8")
        self.git("add", "--all", cwd=seed)
        identity = ("-c", "user.name=Seed", "-c", "user.email=seed@example.org")
        self.git(*identity, "commit", "--quiet", "-m", "first page", cwd=seed)
        self.git("push", "--quiet", "origin", "HEAD:master", cwd=seed)

    def publish(self) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["bash", str(WIKI_PUBLISH), str(self.source)],
            env=self.env,
            check=False,
            capture_output=True,
            text=True,
        )

    def published_files(self) -> list[str]:
        names = self.git("ls-tree", "-r", "--name-only", "master", cwd=self.remote)
        return names.splitlines()

    def published_text(self, name: str) -> str:
        return self.git("show", f"master:{name}", cwd=self.remote)

    def n_commits(self) -> int:
        return int(self.git("rev-list", "--count", "master", cwd=self.remote))


@pytest.fixture
def wiki(tmp_path: Path) -> _Wiki:
    return _Wiki(tmp_path)


def test_wiki_publish_makes_the_wiki_hold_the_folder_and_nothing_else(
    wiki: _Wiki,
) -> None:
    wiki.create_remote()
    (wiki.source / "assets").mkdir()
    (wiki.source / "assets" / "figure.png").write_bytes(b"\x89PNG\r\n\x1a\n")
    (wiki.source / "Second.md").write_text(
        "# Second\n\n![a figure](assets/figure.png)\n", encoding="utf-8"
    )

    done = wiki.publish()

    assert done.returncode == 0, done.stderr
    assert "published wiki commit" in done.stdout
    # Old-Page.md was on the wiki and is not in the folder, so it is gone.
    assert sorted(wiki.published_files()) == [
        "Home.md",
        "Second.md",
        "_Footer.md",
        "_Sidebar.md",
        "assets/figure.png",
    ]
    assert wiki.published_text("Home.md") == PAGES["Home.md"]
    assert wiki.n_commits() == 2
    log = wiki.git("log", "-1", "--format=%an|%s", "master", cwd=wiki.remote)
    assert log.strip() == "github-actions[bot]|Publish the wiki of 0123abc"
    # The folder itself is left as it was.
    assert sorted(path.name for path in wiki.source.iterdir()) == [
        "Home.md",
        "Second.md",
        "_Footer.md",
        "_Sidebar.md",
        "assets",
    ]


def test_wiki_publish_commits_nothing_when_the_wiki_is_up_to_date(wiki: _Wiki) -> None:
    wiki.create_remote()
    assert wiki.publish().returncode == 0

    again = wiki.publish()

    assert again.returncode == 0, again.stderr
    assert again.stdout.splitlines()[-1] == "the wiki is up to date"
    assert wiki.n_commits() == 2


def test_wiki_publish_stops_before_the_wiki_when_the_check_fails(wiki: _Wiki) -> None:
    wiki.create_remote()
    (wiki.source / "Home.md").write_text("[gone](Missing)\n", encoding="utf-8")

    done = wiki.publish()

    assert done.returncode == 1
    assert "link to a missing page, Missing" in done.stderr
    assert wiki.n_commits() == 1
    assert list(wiki.runner_temp.iterdir()) == []


def test_wiki_publish_names_the_fix_when_the_wiki_does_not_exist(wiki: _Wiki) -> None:
    done = wiki.publish()

    assert done.returncode == 1
    assert "enable the wiki of the repository and create its first page" in done.stderr


def test_wiki_publish_refuses_to_run_outside_a_runner(wiki: _Wiki) -> None:
    wiki.create_remote()
    del wiki.env["RUNNER_TEMP"]

    done = wiki.publish()

    assert done.returncode != 0
    assert "RUNNER_TEMP is required" in done.stderr
    assert wiki.n_commits() == 1
