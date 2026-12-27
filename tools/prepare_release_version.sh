#!/usr/bin/env bash
set -euo pipefail
if [[ "$RELEASE_EVENT" != "workflow_dispatch" && -n "$EXISTING_VERSION" ]]; then
  uv version "$EXISTING_VERSION" --no-sync
else
  uv version --bump "$RELEASE_BUMP" --no-sync
fi
version=$(uv version --short)
npm version "$version" --prefix npm --no-git-tag-version
jq --arg version "$version" \
  '.version = $version | .packages[0].version = $version' \
  server.json > server.json.tmp
mv server.json.tmp server.json
uv lock
{
  echo "RELEASE_VERSION=$version"
  echo "RELEASE_TAG=v$version"
} >> "$GITHUB_ENV"
