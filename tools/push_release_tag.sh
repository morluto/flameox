#!/usr/bin/env bash
set -euo pipefail

release_tag="${1:?Supply the verified release tag}"
tag_ref="refs/tags/$release_tag"

if git show-ref --verify --quiet "$tag_ref"; then
    if [[ "$(git cat-file -t "$tag_ref")" != tag ]] ||
       [[ "$(git rev-parse --verify "$tag_ref^{commit}")" != "$(git rev-parse HEAD)" ]]; then
        echo "Refusing to reuse release tag $release_tag. Expected an annotated tag at HEAD." >&2
        exit 1
    fi
else
    git tag -a -m "$release_tag" -- "$release_tag"
fi

git push origin "$tag_ref:$tag_ref"
