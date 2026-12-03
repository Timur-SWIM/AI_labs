"""Smoke tests for the headless pipeline (no full run_all execution)."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "seminar_playground"))

import numpy as np
from src.lab08_hopfield import learn, energy, run_until_stable
from src.lab08_patterns import make_pattern_set
from src.lab08_research import build_memory, basin_study


def test_core_is_reused_and_canonical():
    names, patterns = make_pattern_set(3, 5)
    memory = build_memory(patterns, names)
    assert memory["W"].shape == (25, 25)
    assert np.allclose(memory["W"], memory["W"].T)
    assert np.allclose(np.diag(memory["W"]), 0.0)
    result = run_until_stable(memory["W"], memory["patterns"][0], patterns=memory["patterns"])
    assert result.status == "fixed"
    assert np.isfinite(energy(memory["patterns"][0], memory["W"]))


def test_basin_study_is_fast_and_consistent():
    names, patterns = make_pattern_set(1, 4)
    result = basin_study(patterns, names, trials=40, seed=42)
    assert result["result"]["trials"] == 40
    assert sum(result["result"]["counts"].values()) == 40
