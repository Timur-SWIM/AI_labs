"""Tests for demo patterns, validation and safe CSV/JSON import."""
from __future__ import annotations

import json

import numpy as np
import pytest

from src.lab08_patterns import (
    PATTERN_SHAPES,
    pattern_diagnostics,
    pattern_grid_ascii,
    pattern_library_hash,
    make_pattern_set,
    parse_custom_patterns,
    parse_patterns_csv,
    parse_patterns_json,
    patterns_to_long_frame,
    patterns_to_wide_frame,
    toggle_pixel,
    validate_patterns,
)


def test_demo_sets_have_fixed_size_and_unique_shapes():
    for size in (4, 5, 7):
        for k in (1, 3, 7):
            names, patterns = make_pattern_set(k, size)
            assert patterns.shape == (k, size * size)
            assert len(names) == k
            assert set(np.unique(patterns)) == {-1, 1}
            assert len({tuple(row) for row in patterns}) == k, (size, k)


def test_diagnostics_warn_about_overload_not_crash():
    names, patterns = make_pattern_set(7, 7)
    diagnostics = pattern_diagnostics(patterns, names)
    assert diagnostics["N"] == 49 and diagnostics["K"] == 7
    assert diagnostics["unique_memories"] == 7
    assert any("ёмкости" in warning for warning in diagnostics["warnings"])
    small_names, small = make_pattern_set(1, 7)
    assert pattern_diagnostics(small, small_names)["unique_memories"] == 1


def test_duplicate_and_antipodal_diagnostics():
    matrix = np.array([[1, 1, -1, -1], [1, 1, -1, -1], [-1, -1, 1, 1]], dtype=np.int8)
    diagnostics = pattern_diagnostics(matrix, ["a", "b", "c"])
    assert diagnostics["duplicate_pairs"]
    assert diagnostics["antipodal_pairs"]
    assert diagnostics["unique_memories"] == 1


def test_hash_is_stable_and_name_independent():
    _, first = make_pattern_set(3, 7)
    _, second = make_pattern_set(3, 7)
    assert pattern_library_hash(first) == pattern_library_hash(second)
    assert pattern_library_hash(first) != pattern_library_hash(make_pattern_set(1, 7)[1])


def test_ascii_and_frames_roundtrip_shapes():
    names, patterns = make_pattern_set(1, 7)
    text = pattern_grid_ascii(patterns[0], 7)
    assert len(text.splitlines()) == 7
    assert set(text) <= {"#", ".", "\n"}
    wide = patterns_to_wide_frame(patterns, names)
    assert wide.shape == (1, 51)
    long = patterns_to_long_frame(patterns, names, 7)
    assert len(long) == 49
    assert set(long.columns) >= {"pattern", "pixel", "row", "col", "value"}


def test_json_roundtrip_and_validation():
    names, patterns = make_pattern_set(3, 5)
    payload = json.dumps({"names": names, "patterns": patterns.tolist()}).encode()
    names2, patterns2 = parse_patterns_json(payload)
    assert names2 == names
    assert np.array_equal(patterns2, patterns)
    with pytest.raises(ValueError):
        parse_patterns_json(b"not json")
    with pytest.raises(ValueError):
        parse_patterns_json(json.dumps({"patterns": [[1, 0, -1, 1]]}).encode())


def test_csv_wide_and_long_formats():
    names, patterns = make_pattern_set(3, 4)
    wide = patterns_to_wide_frame(patterns, names).to_csv(index=False).encode()
    names2, patterns2 = parse_patterns_csv(wide)
    assert names2 == names
    assert np.array_equal(patterns2, patterns)
    long = patterns_to_long_frame(patterns, names, 4).to_csv(index=False).encode()
    names3, patterns3 = parse_patterns_csv(long)
    assert names3 == names
    assert np.array_equal(patterns3, patterns)


def test_custom_upload_dispatch_and_toggle():
    _, patterns = make_pattern_set(1, 5)
    assert parse_custom_patterns("x.json", json.dumps(patterns.tolist()).encode())[1].shape == (1, 25)
    with pytest.raises(ValueError):
        parse_custom_patterns("x.xlsx", b"")
    flipped = toggle_pixel(patterns[0], 0)
    assert flipped[0] == -patterns[0][0]
    with pytest.raises(ValueError):
        toggle_pixel(patterns[0], 999)


def test_validate_rejects_mixed_sizes_and_bad_names():
    with pytest.raises(ValueError):
        validate_patterns([[1, -1], [1, -1, 1]])
    with pytest.raises(ValueError):
        validate_patterns([[1, -1, 1, -1]], names=["a", "b"])
    with pytest.raises(ValueError):
        validate_patterns([[1, -1, 1, -1]], names=[""])
