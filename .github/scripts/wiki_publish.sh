#!/usr/bin/env bash
# Publish the wiki source folder as the GitHub wiki of this repository.
#
# A GitHub wiki is a git repository of its own. The folder becomes its whole
# content: a page that has left the folder leaves the wiki.
#
# Usage: wiki_publish.sh [WIKI_DIR]
# Needs GITHUB_REPOSITORY, GITHUB_SHA, WIKI_TOKEN, and RUNNER_TEMP.
set -euo pipefail

wiki_dir=${1:-wiki}
repository=${GITHUB_REPOSITORY:?GITHUB_REPOSITORY is required}
server_url=${GITHUB_SERVER_URL:-https://github.com}
source_sha=${GITHUB_SHA:?GITHUB_SHA is required}
wiki_token=${WIKI_TOKEN:?WIKI_TOKEN is required}
work_root=${RUNNER_TEMP:?RUNNER_TEMP is required}

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
python3 "$script_dir/wiki_check.py" "$wiki_dir"

# The runner empties RUNNER_TEMP when the job ends.
clone=$(mktemp -d "$work_root/proteoforge-wiki.XXXXXX")
wiki_url="${server_url%/}/${repository}.wiki.git"
auth_header=$(printf 'x-access-token:%s' "$wiki_token" | base64 | tr -d '\n')

git_remote() {
  git -c "http.extraheader=AUTHORIZATION: basic ${auth_header}" "$@"
}
# The folder is the work tree of the wiki's own history, so staging it records
# every added, changed, and removed page without copying or deleting a file.
git_wiki() {
  git --git-dir="$clone/.git" --work-tree="$wiki_dir" "$@"
}

if ! git_remote clone --quiet --no-checkout "$wiki_url" "$clone"; then
  echo "cannot clone $wiki_url: enable the wiki of the repository and create its first page" >&2
  exit 1
fi
if ! branch=$(git_wiki symbolic-ref --quiet --short HEAD); then
  echo "the wiki repository has no branch: create its first page on GitHub" >&2
  exit 1
fi

git_wiki add --all
changes=$(git_wiki status --porcelain)
if [[ -z "$changes" ]]; then
  echo "the wiki is up to date"
  exit 0
fi
echo "changes to publish:"
echo "$changes"

git_wiki \
  -c user.name='github-actions[bot]' \
  -c user.email='41898282+github-actions[bot]@users.noreply.github.com' \
  commit --quiet -m "Publish the wiki of ${source_sha}"

if ! git_remote --git-dir="$clone/.git" push --quiet origin "HEAD:refs/heads/${branch}"; then
  echo "the push was refused: the wiki may have changed meanwhile; run the workflow again" >&2
  exit 1
fi

published=$(git_wiki rev-parse HEAD)
remote=$(git_remote --git-dir="$clone/.git" ls-remote origin "refs/heads/${branch}" | cut -f 1)
if [[ "$remote" != "$published" ]]; then
  echo "the wiki does not show the published commit: local $published, remote ${remote:-none}" >&2
  exit 1
fi
echo "published wiki commit $published to $repository ($branch)"
