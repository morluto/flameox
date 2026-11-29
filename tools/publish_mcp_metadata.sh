#!/usr/bin/env bash
set -euo pipefail

version=$1
missing_version="version '${version}' was not found (status: 404)"
max_attempts=12
retry_delay=10

./mcp-publisher login github-oidc
for ((attempt = 1; attempt <= max_attempts; attempt++)); do
  status=0
  output=$(./mcp-publisher publish server.json 2>&1) || status=$?
  printf '%s\n' "$output"

  if (( status == 0 )); then
    exit 0
  fi
  case "$output" in
    *"$missing_version"*) ;;
    *) exit "$status" ;;
  esac

  if (( attempt < max_attempts )); then
    echo "MCP Registry has not observed PyPI $version. Retrying in $retry_delay seconds."
    sleep "$retry_delay"
  fi
done

echo "MCP Registry did not observe PyPI $version after $max_attempts attempts." >&2
exit 1
