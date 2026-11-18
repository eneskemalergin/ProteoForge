#!/usr/bin/env bash
# Print the body of one version's section of a changelog.
# Usage: bash changelog_section.sh <changelog> <version>
# The section starts at the heading "## [X.Y.Z]" and ends before the next
# second-level heading. A missing, repeated or empty section is an error.
set -euo pipefail

changelog=${1:?missing changelog path}
version=${2:?missing version}

[[ "$version" =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]] || {
  echo "version must be X.Y.Z, got '$version'" >&2
  exit 1
}
[[ -f "$changelog" ]] || {
  echo "no such file: $changelog" >&2
  exit 1
}

heading="## [$version]"

count=$(awk -v heading="$heading" 'index($0, heading) == 1 { n++ } END { print n + 0 }' "$changelog")
if [[ "$count" -ne 1 ]]; then
  echo "expected one section '$heading' in $changelog, found $count" >&2
  exit 1
fi

body=$(awk -v heading="$heading" '
  index($0, heading) == 1 { found = 1; next }
  found && /^## / { exit }
  found { print }
' "$changelog")
# Drop the blank lines before the first line of text.
body=$(printf '%s\n' "$body" | sed -e '/[^[:space:]]/,$!d')

[[ -n "$body" ]] || {
  echo "the section '$heading' of $changelog is empty" >&2
  exit 1
}

printf '%s\n' "$body"
