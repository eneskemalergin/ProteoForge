#!/usr/bin/env bash
# Stop unless the pushed tag names a release, vX.Y.Z, and its commit is on main.
# Reads GITHUB_REF_NAME and GITHUB_SHA. Needs a checkout with full history.
set -euo pipefail

tag=${GITHUB_REF_NAME:?GITHUB_REF_NAME is not set}
commit=${GITHUB_SHA:?GITHUB_SHA is not set}

[[ "$tag" =~ ^v[0-9]+\.[0-9]+\.[0-9]+$ ]] || {
  echo "::error::A release tag has the form vX.Y.Z, got '$tag'."
  exit 1
}

git fetch --quiet --no-tags origin main
git merge-base --is-ancestor "$commit" FETCH_HEAD || {
  echo "::error::Tag $tag points at $commit, which is not on main."
  exit 1
}

echo "$tag is a release tag on main."
