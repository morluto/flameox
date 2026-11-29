#!/usr/bin/env bash
set -euo pipefail

operation=$1
branch=$2
ref="refs/heads/$branch"
git check-ref-format "$ref"

case "$operation" in
  observe)
    remote_head=$(git ls-remote --refs origin "$ref")
    printf '%s\n' "${remote_head%%$'\t'*}"
    ;;
  publish)
    exec git push "--force-with-lease=$ref:$3" origin "$ref:$ref"
    ;;
  *)
    echo "Expected observe or publish." >&2
    exit 2
    ;;
esac
