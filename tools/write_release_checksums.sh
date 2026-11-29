#!/usr/bin/env bash
set -euo pipefail

# Release downloads put Python and npm assets in one directory.
distribution=$1
download=$(mktemp -d)
trap 'rm -rf -- "$download"' EXIT

{
  (cd "$distribution/python" && sha256sum -- *)
  (cd "$distribution/npm" && sha256sum -- *.tgz)
} > "$download/SHA256SUMS"

cp "$distribution"/python/* "$distribution"/npm/*.tgz "$download/"
(cd "$download" && sha256sum --check --strict SHA256SUMS)
mv "$download/SHA256SUMS" "$distribution/SHA256SUMS"
