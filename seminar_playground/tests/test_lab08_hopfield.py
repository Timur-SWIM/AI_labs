"""Unit tests for the independent Lab 08 Hopfield core."""
from __future__ import annotations

import numpy as np
import pytest

from src.lab08_hopfield import (
    add_bit_flip_noise,
    as_patterns,
    as_state,
    classify_fixed_point,
    classify_outcome,
    correlation_summary,
    energy,
    energy_many,
    estimate_basins,
    estimate_recall,
    estimate_weight_robustness,
    hamming,
    is_canonical_weight_matrix,
    learn,
    make_order,
    pattern_correlations,
    perturb_weights,
    run_batch,
    run_sync,
    run_until_stable,
    single_update,
    sweep,
    sync_step,
    unique_memory_indices,
    weight_diagnostics,
)
from src.lab08_patterns import make_pattern_set


def small_patterns():
    return np.array([[1, 1, -1, -1], [1, -1, 1, -1]], dtype=np.int8)


def test_bipolar_validation_and_hamming():
    assert as_state([1, -1, 1]).tolist() == [1, -1, 1]
    with pytest.raises(ValueError):
        as_state([1, 0, -1])
    with pytest.raises(ValueError):
        as_patterns([[1, 0]])
    assert hamming([1, 1, -1, -1], [1, -1, 1, -1]) == 2
    assert hamming([1, -1], [-1, 1]) == 2
    with pytest.raises(ValueError):
        hamming([1, -1], [1, -1, 1])


def test_hebb_matrix_is_symmetric_with_zero_diagonal():
    patterns = small_patterns()
    weights = learn(patterns)
    assert weights.shape == (4, 4)
    assert np.allclose(weights, weights.T)
    assert np.allclose(np.diag(weights), 0.0)
    assert is_canonical_weight_matrix(weights)
    # Exact manual value: W_01 = (1*1 + 1*(-1)) / 4 = 0; W_03 = (1*(-1) + 1*(-1)) / 4 = -0.5
    assert weights[0, 3] == pytest.approx(-0.5)
    assert weights[0, 1] == pytest.approx(0.0)


def test_energy_exact_and_vectorised():
    weights = np.array([[0.0, 1.0], [1.0, 0.0]])
    assert energy([1, 1], weights) == pytest.approx(-1.0)
    assert energy([1, -1], weights) == pytest.approx(1.0)
    states = [[1, 1], [1, -1], [-1, 1], [-1, -1]]
    assert np.allclose(energy_many(states, weights), [-1.0, 1.0, 1.0, -1.0])
    with pytest.raises(ValueError):
        energy([1, 0], weights)


def test_tie_holds_previous_value():
    weights = np.zeros((3, 3))
    state = np.array([1, -1, 1], dtype=np.int8)
    updated, changed, field = single_update(state, weights, 1)
    assert field == 0.0
    assert changed is False
    assert np.array_equal(updated, state)


def test_sweep_uses_exactly_one_pass():
    weights = np.zeros((4, 4))
    state = np.array([1, 1, 1, 1], dtype=np.int8)
    updated, changed = sweep(state, weights, [3, 2, 1, 0])
    assert changed == 0
    assert np.array_equal(updated, state)
    with pytest.raises(ValueError):
        sweep(state, weights, [0, 0, 1, 2])


def test_energy_never_increases_on_canonical_async_updates():
    for size in (4, 5):
        _, patterns = make_pattern_set(3, size)
        weights = learn(patterns)
        for seed in (0, 1, 42, 12345):
            for policy in ("sequential", "random"):
                start = np.random.default_rng(seed).choice(np.array([-1, 1], dtype=np.int8), size=patterns.shape[1])
                result = run_until_stable(weights, start, patterns=patterns, policy=policy, seed=seed, record_states=True)
                diffs = np.diff(result.energy_trace)
                assert np.all(diffs <= 1e-9), (size, seed, policy, diffs)
                assert result.status in ("fixed", "limit")
                if result.status == "fixed":
                    assert result.energy_monotone is True


def test_random_order_is_reproducible_and_resumable():
    assert np.array_equal(make_order(7, "random", 42), make_order(7, "random", 42))
    assert not np.array_equal(make_order(7, "random", 42), make_order(7, "random", 43))
    assert np.array_equal(np.sort(make_order(7, "random", 42)), np.arange(7))


def test_synchronous_update_uses_old_state():
    weights = np.array([[0.0, 1.0], [1.0, 0.0]])
    new_state, changed = sync_step([1, -1], weights)
    assert changed == 2
    assert new_state.tolist() == [-1, 1]
    result = run_sync(weights, [1, -1], max_sweeps=10)
    assert result.status == "cycle"
    assert result.cycle_length == 2
    assert result.synchronous is True


def test_fixed_point_classes_are_not_confused():
    patterns = small_patterns()
    weights = learn(patterns)
    positive = classify_fixed_point(patterns[0], patterns)
    negative = classify_fixed_point(-patterns[0], patterns)
    spurious_state = np.array([1, 1, 1, 1], dtype=np.int8)
    spurious = classify_fixed_point(spurious_state, patterns)
    assert positive["kind"] == "positive" and positive["pattern_index"] == 0
    assert negative["kind"] == "negative" and negative["pattern_index"] == 0
    assert spurious["kind"] == "spurious" and spurious["distance"] >= 1
    assert spurious["nearest"] is not None
    result = run_until_stable(weights, -patterns[0], patterns=patterns)
    assert classify_outcome(result, patterns)["kind"] == "negative"


def test_antipodal_duplicates_are_reported_as_ambiguous():
    patterns = np.array([[1, 1, -1, -1], [-1, -1, 1, 1]], dtype=np.int8)
    classified = classify_fixed_point(patterns[0], patterns)
    assert classified["ambiguous"] is True
    assert "антипод" in classified["note"]
    assert unique_memory_indices(patterns) == [0]


def test_cycle_is_detected_and_not_called_fixed():
    weights = np.array([[0.0, -1.0], [1.0, 0.0]])
    result = run_until_stable(weights, [1, 1], policy="sequential", max_sweeps=20, record_states=True)
    assert result.status == "cycle"
    assert result.cycle_length == 4
    assert result.energy_monotone is None


def test_limit_is_reported_separately():
    patterns = small_patterns()
    weights = learn(patterns)
    result = run_until_stable(weights, patterns[0], max_updates=1, patterns=patterns)
    assert result.status == "limit"
    assert result.micro_updates == 1


def test_batch_matches_single_runs():
    patterns = small_patterns()
    weights = learn(patterns)
    starts = np.array([patterns[0], -patterns[1], [1, 1, 1, 1]], dtype=np.int8)
    batch = run_batch(weights, starts, max_sweeps=20)
    for index, start in enumerate(starts):
        single = run_until_stable(weights, start, patterns=patterns, max_sweeps=20)
        assert np.array_equal(batch["final_states"][index], single.final_state)
        assert batch["status"][index] == single.status


def test_noise_exact_k_and_seed_reproducibility():
    pattern = np.array([1, -1, 1, -1, 1, -1, 1, -1, 1], dtype=np.int8)
    first, flips = add_bit_flip_noise(pattern, 3, seed=7)
    second, flips2 = add_bit_flip_noise(pattern, 3, seed=7)
    assert np.array_equal(first, second)
    assert flips == flips2 and len(flips) == 3
    assert hamming(first, pattern) == 3
    with pytest.raises(ValueError):
        add_bit_flip_noise(pattern, 10, seed=1)


def test_correlations_are_normalised_and_detect_antipodes():
    _, patterns = make_pattern_set(3, 5)
    corr = pattern_correlations(patterns)
    assert np.allclose(np.diag(corr), 1.0)
    assert np.all(corr <= 1.0 + 1e-12) and np.all(corr >= -1.0 - 1e-12)
    summary = correlation_summary(np.array([[1, 1, -1, -1], [-1, -1, 1, 1]], dtype=np.int8))
    assert summary["antipodal"], "xi and -xi must be detected"
    assert summary["warnings"]


def test_weight_perturbation_enforces_only_requested_invariants():
    _, patterns = make_pattern_set(3, 5)
    weights = learn(patterns)
    symmetric = perturb_weights(weights, noise_level=0.1, seed=3, enforce_symmetry=True, enforce_zero_diagonal=True)
    diagnostics = weight_diagnostics(symmetric)
    assert diagnostics["symmetric"] and diagnostics["zero_diagonal"]
    plain = perturb_weights(weights, noise_level=0.1, seed=3, enforce_symmetry=False, enforce_zero_diagonal=False)
    plain_diag = weight_diagnostics(plain)
    assert not plain_diag["symmetric"]
    assert plain_diag["max_abs_diagonal"] > 0
    zero_only = perturb_weights(weights, noise_level=0.1, seed=3, enforce_symmetry=False, enforce_zero_diagonal=True)
    zero_diag = weight_diagnostics(zero_only)
    assert not zero_diag["symmetric"] and zero_diag["zero_diagonal"]
    sym_only = perturb_weights(weights, noise_level=0.1, seed=3, enforce_symmetry=True, enforce_zero_diagonal=False)
    sym_diag = weight_diagnostics(sym_only)
    assert sym_diag["symmetric"] and not sym_diag["zero_diagonal"]


def test_basins_counts_are_consistent():
    _, patterns = make_pattern_set(3, 4)
    weights = learn(patterns)
    result = estimate_basins(weights, patterns, trials=150, seed=5)
    assert result["trials"] == 150
    assert sum(result["counts"].values()) == 150
    assert sum(result["fractions"].values()) == pytest.approx(1.0)
    assert all(np.isfinite(list(result["fractions"].values())))
    assert result["state_space"] == 2**16
    assert result["sample_fraction"] < 1.0
    assert result["mean_sweeps"] > 0
    assert 0.0 <= result["fixed_share"] <= 1.0


def test_exhaustive_basins_small_and_refusal_large():
    _, patterns = make_pattern_set(1, 4)
    weights = learn(patterns)
    result = estimate_basins(weights, patterns, exhaustive=True)
    assert result["method"] == "exhaustive"
    assert result["trials"] == 2**16
    assert sum(result["counts"].values()) == 2**16
    _, large = make_pattern_set(1, 7)
    with pytest.raises(ValueError):
        estimate_basins(learn(large), large, exhaustive=True)


def test_recall_is_reproducible_and_bounded():
    _, patterns = make_pattern_set(3, 5)
    weights = learn(patterns)
    first = estimate_recall(weights, patterns, k_values=[0, 1, 2], trials=8, seed=11)
    second = estimate_recall(weights, patterns, k_values=[0, 1, 2], trials=8, seed=11)
    assert first["rows"] == second["rows"]
    assert first["guaranteed_k"] is None
    for row in first["rows"]:
        assert row["successes"] + row["negative"] + row["spurious"] + row["other_positive"] + row["cycle"] + row["limit"] == row["trials"]
    assert first["rows"][0]["rate"] == pytest.approx(1.0)


def test_weight_robustness_uses_identical_conditions_and_warns():
    _, patterns = make_pattern_set(3, 5)
    weights = learn(patterns)
    result = estimate_weight_robustness(
        weights, patterns, noise_levels=[0.0, 0.1], input_noise_k=3, trials=40, seed=4
    )
    ids = {row["condition"] for row in result["rows"]}
    assert {"baseline", "noise_symmetry_zero", "noise_zero", "noise_symmetry", "noise_only"} <= ids
    baseline = [row for row in result["rows"] if row["condition"] == "baseline"][0]
    assert baseline["symmetric"] and baseline["zero_diagonal"]
    assert any("не выполнены" in warning or "не гарантирует" in warning for warning in result["warnings"])
    for row in result["rows"]:
        assert 0 <= row["successes"] <= row["trials"]
        assert np.isfinite(row["rate"])
