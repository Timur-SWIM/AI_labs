"""Reproducible Lab 08 studies built on top of the independent Hopfield core.

Every function is headless and Streamlit-free.  Results are plain dictionaries
of Python scalars so they can be stored in the experiment registry, exported to
CSV/JSON and rendered by the UI without hidden recomputation.
"""
from __future__ import annotations

from typing import Any, Callable, Sequence

import numpy as np

from .lab08_hopfield import (
    DEFAULT_MAX_SWEEPS,
    add_bit_flip_noise,
    correlation_summary,
    estimate_basins,
    estimate_recall,
    estimate_weight_robustness,
    hamming,
    learn,
    run_until_stable,
    unique_memory_indices,
    weight_diagnostics,
)
from .lab08_patterns import (
    make_pattern_set,
    pattern_diagnostics,
    pattern_library_hash,
    validate_patterns,
)

Progress = Callable[[float, str], None]

# Conservative limits for the interactive app and CI.  They are repeated in
# the UI and in LAB08_IMPLEMENTATION_NOTES.md so students know the budget.
MAX_BASIN_TRIALS_UI = 5000
DEFAULT_BASIN_TRIALS_UI = 500
MAX_RECALL_TRIALS_UI = 100
DEFAULT_RECALL_TRIALS_UI = 20
MAX_ROBUSTNESS_TRIALS_UI = 500
DEFAULT_ROBUSTNESS_TRIALS_UI = 100
MAX_COMPARE_K = (1, 3, 7)
QUICK_TRIALS = 20
DEFAULT_WEIGHT_NOISE_LEVELS = (0.0, 0.05, 0.1, 0.2)


def _report(progress: Progress | None, fraction: float, message: str) -> None:
    if progress is not None:
        progress(max(0.0, min(1.0, float(fraction))), message)


def build_memory(patterns: Any, names: Sequence[str] | None = None) -> dict:
    """Validate patterns, build Hebbian W and collect memory diagnostics."""
    clean_names, matrix = validate_patterns(patterns, names)
    weights = learn(matrix)
    diagnostics = pattern_diagnostics(matrix, clean_names)
    return {
        "names": clean_names,
        "patterns": matrix,
        "W": weights,
        "N": int(matrix.shape[1]),
        "K": int(matrix.shape[0]),
        "pattern_hash": pattern_library_hash(matrix),
        "diagnostics": diagnostics,
        "weight_diagnostics": weight_diagnostics(weights),
        "unique_memories": int(len(unique_memory_indices(matrix))),
    }


def memory_from_set(k: int, size: int = 7) -> dict:
    names, patterns = make_pattern_set(k, size)
    return build_memory(patterns, names)


def run_dynamics(
    W: Any,
    start: Any,
    *,
    patterns: Any,
    reference_index: int,
    policy: str = "sequential",
    seed: int = 42,
    max_sweeps: int = DEFAULT_MAX_SWEEPS,
) -> dict:
    """Run one trajectory and return a compact, exportable summary."""
    matrix = validate_patterns(patterns)[1]
    reference_index = int(reference_index)
    if not 0 <= reference_index < matrix.shape[0]:
        raise ValueError("reference_index is outside the pattern library")
    result = run_until_stable(
        W,
        start,
        patterns=matrix,
        target=matrix[reference_index],
        policy=policy,
        seed=seed,
        max_sweeps=max_sweeps,
        record_states=True,
    )
    return {
        "result": result,
        "summary": {
            "start_state": np.asarray(start, dtype=int).tolist(),
            "final_state": result.final_state.astype(int).tolist(),
            "reference_index": reference_index,
            "status": result.status,
            "micro_updates": int(result.micro_updates),
            "sweeps": int(result.sweeps),
            "initial_energy": float(result.initial_energy),
            "final_energy": float(result.final_energy),
            "delta_energy": float(result.final_energy - result.initial_energy),
            "hamming_start": int(hamming(np.asarray(start), matrix[reference_index])),
            "hamming_final": int(hamming(result.final_state, matrix[reference_index])),
            "classification": result.classification,
            "energy_monotone": result.energy_monotone,
            "cycle_length": result.cycle_length,
            "canonical": result.canonical,
            "seed": int(seed),
            "policy": policy,
            "energy_trace": [float(value) for value in result.energy_trace],
        },
    }


def basin_study(
    patterns: Any,
    names: Sequence[str] | None = None,
    *,
    trials: int = DEFAULT_BASIN_TRIALS_UI,
    seed: int = 42,
    policy: str = "sequential",
    max_sweeps: int = DEFAULT_MAX_SWEEPS,
    exhaustive: bool = False,
    progress: Progress | None = None,
) -> dict:
    """Basin estimate for one pattern set (Monte Carlo or exhaustive)."""
    memory = build_memory(patterns, names)
    _report(progress, 0.02, "Строим матрицу и проверяем условия")
    result = estimate_basins(
        memory["W"],
        memory["patterns"],
        trials=trials,
        seed=seed,
        policy=policy,
        max_sweeps=max_sweeps,
        exhaustive=exhaustive,
        progress=(lambda fraction, message: _report(progress, 0.05 + 0.95 * fraction, message))
        if progress is not None
        else None,
    )
    return {
        "kind": "basins",
        "N": memory["N"],
        "K": memory["K"],
        "names": memory["names"],
        "pattern_hash": memory["pattern_hash"],
        "seed": int(seed),
        "policy": policy,
        "result": result,
        "rows": basin_rows(result),
    }


def basin_rows(result: dict) -> list[dict]:
    """One row per outcome class, suitable for CSV/Orange."""
    rows = []
    for kind in ("positive", "negative", "spurious", "cycle", "limit"):
        rows.append({
            "K": result["K"],
            "N": result["N"],
            "method": result["method"],
            "trials": result["trials"],
            "seed": result["seed"],
            "outcome": kind,
            "count": result["counts"].get(kind, 0),
            "fraction": result["fractions"].get(kind, 0.0),
            "unique_attractors": result["unique_attractors"],
            "mean_sweeps": result.get("mean_sweeps"),
            "fixed_share": result.get("fixed_share"),
            "state_space": result["state_space"],
        })
    return rows


def attractor_rows(result: dict) -> list[dict]:
    rows = []
    for index, attractor in enumerate(result.get("attractors", [])):
        classification = attractor.get("classification") or {}
        rows.append({
            "K": result["K"],
            "N": result["N"],
            "trial": result["seed"],
            "attractor_id": index + 1,
            "count": attractor["count"],
            "fraction": attractor["fraction"],
            "kind": classification.get("kind", "spurious"),
            "pattern_index": classification.get("pattern_index"),
            "state": " ".join(str(int(value)) for value in attractor["state"]),
        })
    return rows


def recall_study(
    patterns: Any,
    names: Sequence[str] | None = None,
    *,
    trials: int = DEFAULT_RECALL_TRIALS_UI,
    seed: int = 42,
    k_values: Sequence[int] | None = None,
    policy: str = "sequential",
    max_sweeps: int = DEFAULT_MAX_SWEEPS,
    progress: Progress | None = None,
) -> dict:
    """Recall-vs-Hamming-noise study for one pattern set."""
    memory = build_memory(patterns, names)
    result = estimate_recall(
        memory["W"],
        memory["patterns"],
        k_values=k_values,
        trials=trials,
        seed=seed,
        policy=policy,
        max_sweeps=max_sweeps,
        progress=progress,
    )
    rows = []
    for row in result["rows"]:
        rows.append({
            "K": memory["K"],
            "N": memory["N"],
            "seed": int(seed),
            "k": row["k"],
            "percent_noise": row["percent_noise"],
            "trials": row["trials"],
            "successes": row["successes"],
            "rate": row["rate"],
            "negative": row["negative"],
            "spurious": row["spurious"],
            "other_positive": row["other_positive"],
            "cycle": row["cycle"],
            "limit": row["limit"],
        })
    return {
        "kind": "recall",
        "N": memory["N"],
        "K": memory["K"],
        "names": memory["names"],
        "pattern_hash": memory["pattern_hash"],
        "result": result,
        "rows": rows,
    }


def correlation_study(patterns: Any, names: Sequence[str] | None = None) -> dict:
    memory = build_memory(patterns, names)
    summary = correlation_summary(memory["patterns"], memory["names"])
    rows = []
    for pair in summary["pairs"]:
        rows.append({
            "K": memory["K"],
            "N": memory["N"],
            "pattern_i": pair["first"] + 1,
            "pattern_j": pair["second"] + 1,
            "name_i": pair["first_name"],
            "name_j": pair["second_name"],
            "correlation": pair["correlation"],
        })
    return {
        "kind": "correlations",
        "N": memory["N"],
        "K": memory["K"],
        "names": memory["names"],
        "pattern_hash": memory["pattern_hash"],
        "result": summary,
        "rows": rows,
    }


def robustness_study(
    patterns: Any,
    names: Sequence[str] | None = None,
    *,
    noise_levels: Sequence[float] = DEFAULT_WEIGHT_NOISE_LEVELS,
    input_noise_k: int = 5,
    trials: int = DEFAULT_ROBUSTNESS_TRIALS_UI,
    seed: int = 42,
    policy: str = "sequential",
    max_sweeps: int = DEFAULT_MAX_SWEEPS,
    progress: Progress | None = None,
) -> dict:
    memory = build_memory(patterns, names)
    result = estimate_weight_robustness(
        memory["W"],
        memory["patterns"],
        noise_levels=noise_levels,
        input_noise_k=input_noise_k,
        trials=trials,
        seed=seed,
        policy=policy,
        max_sweeps=max_sweeps,
        progress=progress,
    )
    rows = []
    for row in result["rows"]:
        rows.append({
            "K": memory["K"],
            "N": memory["N"],
            "seed": int(seed),
            "condition": row["condition"],
            "label": row["label"],
            "weight_noise_level": row["noise_level"],
            "input_noise_k": row["input_noise_k"],
            "trials": row["trials"],
            "successes": row["successes"],
            "rate": row["rate"],
            "symmetric": row["symmetric"],
            "zero_diagonal": row["zero_diagonal"],
            "canonical": row["canonical"],
            "asymmetry_frobenius": row["asymmetry_frobenius"],
            "max_abs_diagonal": row["max_abs_diagonal"],
        })
    return {
        "kind": "robustness",
        "N": memory["N"],
        "K": memory["K"],
        "names": memory["names"],
        "pattern_hash": memory["pattern_hash"],
        "result": result,
        "rows": rows,
    }


def stable_patterns_report(memory: dict) -> list[dict]:
    """Check each stored pattern individually; never assume it is stable."""
    rows = []
    for index, pattern in enumerate(memory["patterns"]):
        result = run_until_stable(
            memory["W"],
            pattern,
            patterns=memory["patterns"],
            target=pattern,
            policy="sequential",
            seed=42,
            max_sweeps=DEFAULT_MAX_SWEEPS,
            record_states=False,
        )
        classification = result.classification or {}
        rows.append({
            "index": index,
            "name": memory["names"][index],
            "stable": bool(result.status == "fixed" and np.array_equal(result.final_state, pattern)),
            "status": result.status,
            "kind": classification.get("kind"),
            "final_kind": classification.get("kind"),
            "sweeps": int(result.sweeps),
            "hamming": int(hamming(result.final_state, pattern)),
        })
    return rows


def compare_load_study(
    size: int = 7,
    *,
    k_values: Sequence[int] = MAX_COMPARE_K,
    trials: int = QUICK_TRIALS,
    seed: int = 42,
    input_noise_k: int | None = None,
    noise_levels: Sequence[float] = DEFAULT_WEIGHT_NOISE_LEVELS,
    recall_k_values: Sequence[int] | None = None,
    include_recall: bool = True,
    include_robustness: bool = True,
    policy: str = "sequential",
    max_sweeps: int = DEFAULT_MAX_SWEEPS,
    progress: Progress | None = None,
) -> dict:
    """Compare K=1,3,7 under identical N, policy, noise probes and seed.

    This is the explicit load-comparison table required by the journal.  The
    same ``seed``, the same image size and the same input probes are reused;
    conditions are written next to every metric.
    """
    k_list = [int(k) for k in k_values]
    rows: list[dict] = []
    details: list[dict] = []
    noise_k = int(input_noise_k) if input_noise_k is not None else max(1, int(round(0.1 * size * size)))
    units = len(k_list)
    for position, k in enumerate(k_list):
        base = position / max(1, units)
        span = 1.0 / max(1, units)
        _report(progress, base, f"K={k}: строим память")
        memory = memory_from_set(k, size)
        stable = stable_patterns_report(memory)
        stable_count = sum(1 for row in stable if row["stable"])
        correlations = correlation_summary(memory["patterns"], memory["names"])
        basins = estimate_basins(
            memory["W"], memory["patterns"], trials=trials, seed=seed, policy=policy,
            max_sweeps=max_sweeps,
            progress=(lambda fraction, message, b=base, s=span: _report(progress, b + 0.45 * s * fraction, message))
            if progress is not None else None,
        )
        recall_result = None
        recall_rate_at_k = None
        if include_recall:
            _report(progress, base + 0.5 * span, f"K={k}: восстановление при шуме")
            ks = list(recall_k_values) if recall_k_values is not None else [noise_k]
            recall_result = estimate_recall(
                memory["W"], memory["patterns"], k_values=ks, trials=max(5, trials // 2),
                seed=seed, policy=policy, max_sweeps=max_sweeps,
            )
            if recall_result["rows"]:
                recall_rate_at_k = float(recall_result["rows"][0]["rate"])
        robustness_result = None
        robustness_rate = None
        if include_robustness:
            _report(progress, base + 0.7 * span, f"K={k}: шум весов")
            robustness_result = estimate_weight_robustness(
                memory["W"], memory["patterns"], noise_levels=noise_levels,
                input_noise_k=noise_k, trials=max(20, trials // 5), seed=seed,
                policy=policy, max_sweeps=max_sweeps,
            )
            baseline = next(
                (row for row in robustness_result["rows"] if row["condition"] == "baseline"),
                None,
            )
            if baseline is not None:
                robustness_rate = float(baseline["rate"])
        max_corr = correlations["max_abs_pair"]["abs_correlation"] if correlations["max_abs_pair"] else 0.0
        rows.append({
            "K": k,
            "N": memory["N"],
            "unique_memories": memory["unique_memories"],
            "stable_patterns": stable_count,
            "stable_share": stable_count / k,
            "max_abs_correlation": max_corr,
            "basin_positive": basins["fractions"]["positive"],
            "basin_negative": basins["fractions"]["negative"],
            "basin_spurious": basins["fractions"]["spurious"],
            "basin_cycle": basins["fractions"]["cycle"],
            "basin_limit": basins["fractions"]["limit"],
            "unique_attractors": basins["unique_attractors"],
            "mean_basin_sweeps": basins.get("mean_sweeps"),
            "fixed_share": basins.get("fixed_share"),
            "recall_k": noise_k,
            "recall_rate_at_k": recall_rate_at_k,
            "robustness_rate_baseline": robustness_rate,
            "trials": int(trials),
            "seed": int(seed),
            "policy": policy,
        })
        details.append({
            "K": k,
            "memory": memory,
            "stable": stable,
            "correlations": correlations,
            "basins": basins,
            "recall": recall_result,
            "robustness": robustness_result,
        })
        _report(progress, base + span, f"K={k}: готово")
    return {
        "kind": "compare_load",
        "size": int(size),
        "N": int(size) * int(size),
        "k_values": k_list,
        "recall_k": noise_k,
        "seed": int(seed),
        "policy": policy,
        "trials": int(trials),
        "rows": rows,
        "details": details,
        "notes": [
            "Условия одинаковы: один размер N, одно правило обновления, один seed.",
            "K=1,3,7 — разные наборы эталонов; сравнение оценивает нагрузку на память.",
            "Доли бассейнов при Monte Carlo — эмпирические оценки выборки.",
        ],
    }


def dynamics_comparison(
    size: int = 7,
    *,
    noise_k: int = 5,
    seed: int = 42,
    policy: str = "sequential",
    max_sweeps: int = DEFAULT_MAX_SWEEPS,
) -> dict:
    """Run positive / negative / random starts for K=1,3,7 with one seed."""
    rows = []
    for k in MAX_COMPARE_K:
        memory = memory_from_set(k, size)
        reference = memory["patterns"][0]
        generator = np.random.default_rng(seed)
        random_start = generator.choice(np.asarray([-1, 1], dtype=np.int8), size=memory["N"])
        noisy, _ = add_bit_flip_noise(reference, noise_k, rng=generator)
        starts = [
            ("позитив", reference),
            ("негатив", -reference),
            ("случайный", random_start),
            ("шум", noisy),
        ]
        for label, start in starts:
            summary = run_dynamics(
                memory["W"], start, patterns=memory["patterns"], reference_index=0,
                policy=policy, seed=seed, max_sweeps=max_sweeps,
            )["summary"]
            rows.append({
                "K": k,
                "start": label,
                "status": summary["status"],
                "attractor": (summary["classification"] or {}).get("kind"),
                "sweeps": summary["sweeps"],
                "micro_updates": summary["micro_updates"],
                "initial_energy": summary["initial_energy"],
                "final_energy": summary["final_energy"],
                "hamming_start": summary["hamming_start"],
                "hamming_final": summary["hamming_final"],
                "seed": int(seed),
            })
    return {"kind": "dynamics_comparison", "size": int(size), "noise_k": int(noise_k), "rows": rows}


def quick_limits(size: int) -> dict:
    """Human-readable computational budget for the current grid."""
    n = int(size) * int(size)
    return {
        "N": n,
        "state_space": 2**n,
        "exhaustive_allowed": n <= 16,
        "max_basin_trials": MAX_BASIN_TRIALS_UI,
        "default_basin_trials": DEFAULT_BASIN_TRIALS_UI,
        "max_recall_trials": MAX_RECALL_TRIALS_UI,
        "default_recall_trials": DEFAULT_RECALL_TRIALS_UI,
        "max_sweeps": DEFAULT_MAX_SWEEPS,
    }
