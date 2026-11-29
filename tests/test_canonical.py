from __future__ import annotations

from hypothesis import given
from hypothesis import strategies as st

from flameox.canonical import canonical_bytes, canonical_identity_bytes, digest_model


def test_identity_encoding_distinguishes_native_values_from_reserved_tags() -> None:
    wide = 2**63 + 42
    values: list[object] = [
        wide,
        str(wide),
        {"$flameox.integer": str(wide)},
        {"$flameox.object": [["$flameox.integer", str(wide)]]},
        {"nested": [wide]},
        {"nested": [{"$flameox.integer": str(wide)}]},
        {"nested": [{"$flameox.object": [["$flameox.integer", str(wide)]]}]},
    ]
    assert len({canonical_identity_bytes(value) for value in values}) == len(values)
    assert len({digest_model(value) for value in values}) == len(values)


def test_identity_encoding_retains_ordinary_canonical_bytes() -> None:
    value = {"numbers": [-(2**53) + 1, 2**53 - 1, 1.5], "nested": {"label": "native", "flag": True}}
    assert canonical_identity_bytes(value) == canonical_bytes(value)


@given(
    wide=st.one_of(
        st.integers(min_value=2**53, max_value=2**512),
        st.integers(min_value=-(2**512), max_value=-(2**53)),
    ),
    keys=st.lists(
        st.sampled_from(["item", "", "$flameox.integer", "$flameox.object", "data"]), max_size=8
    ),
)
def test_wide_identity_is_distinguishable_in_native_contexts(wide: int, keys: list[str]) -> None:
    alternatives: list[object] = [
        wide,
        str(wide),
        {"$flameox.integer": str(wide)},
        {"$flameox.object": [["$flameox.integer", str(wide)]]},
    ]
    for key in keys:
        alternatives = [{key: [value]} for value in alternatives]
    assert len(set(map(canonical_identity_bytes, alternatives))) == len(alternatives)
    assert len(set(map(digest_model, alternatives))) == len(alternatives)
