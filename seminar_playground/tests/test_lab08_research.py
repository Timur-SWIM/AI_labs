"""Fast, reproducible tests for Lab 08 studies."""
from __future__ import annotations

import numpy as np
import pytest

from src.lab08_patterns import make_pattern_set
from src.lab08_research import (
    basin_study,
    build_memory,
    compare_load_study,
    correlation_study,
    dynamics_comparison,
    quick_limits,
    recall_study,
    robustness_study,
    run_dynamics,
    stable_patterns_report,
)


def test_build_memory_contract():
    names, patterns = make_pattern_set(3, 5)
    memory = build_memory(patterns, names)
    assert memory["N"] == 25 and memory["K"] == 3
    assert np.allclose(memory["W"], memory["W"].T)
    assert np.allclose(np.diag(memory["W"]), 0)
    assert len(memory["pattern_hash"]) == 64
    assert memory["unique_memories"] == 3


def test_run_dynamics_reports_real_metrics():
    memory = build_memory(*reversed(make_pattern_set(1, 5)))
    reference = memory["patterns"][0]
    noisy = reference.copy()
    noisy[[0, 1, 2]] *= -1
    run = run_dynamics(memory["W"], noisy, patterns=memory["patterns"], reference_index=0, seed=2)
    summary = run["summary"]
    assert summary["reference_index"] == 0
    assert summary["status"] in ("fixed", "limit", "cycle")
    assert len(summary["energy_trace"]) == summary["micro_updates"] + 1
    assert summary["hamming_final"] <= summary["hamming_start"]
    assert np.isfinite(summary["initial_energy"]) and np.isfinite(summary["final_energy"])


def test_basin_study_rows_and_seed_reproducibility():
    names, patterns = make_pattern_set(3, 4)
    first = basin_study(patterns, names, trials=80, seed=7)
    second = basin_study(patterns, names, trials=80, seed=7)
    assert first["result"]["counts"] == second["result"]["counts"]
    assert sum(first["result"]["counts"].values()) == 80
    assert sum(row["fraction"] for row in first["rows"]) == pytest.approx(1.0)
    assert {row["outcome"] for row in first["rows"]} == {"positive", "negative", "spurious", "cycle", "limit"}


def test_recall_study_and_transition_example():
    names, patterns = make_pattern_set(1, 5)
    study = recall_study(patterns, names, trials=6, k_values=[0, 1, 2, 3], seed=11)
    assert study["result"]["guaranteed_k"] is None
    assert [row["k"] for row in study["rows"]] == [0, 1, 2, 3]
    assert study["rows"][0]["rate"] == pytest.approx(1.0)
    assert study["result"]["max_k_any_success"] is not None
    for row in study["rows"]:
        assert row["successes"] <= row["trials"]


def test_correlation_study_contains_all_pairs():
    names, patterns = make_pattern_set(7, 5)
    study = correlation_study(patterns, names)
    assert len(study["rows"]) == 7 * 6 // 2
    assert all(-1.0 <= row["correlation"] <= 1.0 for row in study["rows"])


def test_robustness_study_conditions_and_warning():
    names, patterns = make_pattern_set(3, 5)
    study = robustness_study(patterns, names, noise_levels=[0.0, 0.15], input_noise_k=3, trials=40, seed=3)
    assert len(study["rows"]) >= 5
    assert any("не выполнены" in warning for warning in study["result"]["warnings"])
    assert all(row["trials"] == 40 for row in study["rows"])


def test_stable_patterns_are_checked_individually():
    names, patterns = make_pattern_set(7, 7)
    memory = build_memory(patterns, names)
    rows = stable_patterns_report(memory)
    assert len(rows) == 7
    assert any(row["stable"] for row in rows)
    assert any(not row["stable"] for row in rows), "K=7 is overloaded in the teaching set"


def test_compare_load_uses_identical_conditions():
    study = compare_load_study(
        size=4, k_values=(1, 3), trials=40, seed=9, input_noise_k=3,
        noise_levels=[0.0, 0.2], recall_k_values=[1, 2], include_robustness=True,
    )
    assert [row["K"] for row in study["rows"]] == [1, 3]
    assert all(row["N"] == 16 for row in study["rows"])
    assert all(row["seed"] == 9 for row in study["rows"])
    assert all(row["policy"] == "sequential" for row in study["rows"])
    assert all(row["mean_basin_sweeps"] is not None for row in study["rows"])
    assert all(0.0 <= row["fixed_share"] <= 1.0 for row in study["rows"])
    assert study["details"][0]["basins"]["trials"] == 40


def test_dynamics_comparison_covers_three_starts():
    study = dynamics_comparison(size=4, noise_k=2, seed=4)
    assert len(study["rows"]) == 3 * 4
    assert {row["start"] for row in study["rows"]} == {"позитив", "негатив", "случайный", "шум"}


def test_quick_limits_do_not_promise_exhaustive_search():
    assert quick_limits(4)["exhaustive_allowed"] is True
    assert quick_limits(7)["exhaustive_allowed"] is False
    assert quick_limits(7)["state_space"] == 2**49
