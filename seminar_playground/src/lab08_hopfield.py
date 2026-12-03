"""Independent NumPy core for Lab 08: Hopfield associative memory.

The module is deliberately free of Streamlit imports so the same code can be
tested headlessly and reused by ``lab08/run_all.py``.

Conventions
-----------
* A state is a one-dimensional ``int8`` vector with values in ``{-1, +1}``.
  Zero is never a hidden state value.
* Patterns are stored as a ``(K, N)`` matrix of bipolar rows.
* The Hebbian weight matrix is ``W = (1/N) * sum_mu xi_mu xi_mu^T`` with a zero
  diagonal.  ``theta = 0`` and there is no bias.
* One *micro update* (опрос) changes at most one neuron.  One *sweep* (полный
  обход) performs exactly ``N`` micro updates.
* The energy is ``E(s) = -0.5 * s^T W s``.  For a symmetric W with a zero
  diagonal and asynchronous updates with tie-holding, E never increases.

Only NumPy is used here; no external service, account or network access.
"""
from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Iterable, Literal, Sequence

import numpy as np

MAX_NEURONS = 256
MAX_PATTERNS = 64
DEFAULT_MAX_SWEEPS = 100
HARD_MAX_SWEEPS = 1000
DEFAULT_TIE_TOLERANCE = 1e-12
DEFAULT_ENERGY_TOLERANCE = 1e-9
MAX_MONTE_CARLO_TRIALS = 5000
MAX_EXHAUSTIVE_STATES = 2**16

UpdatePolicy = Literal["sequential", "random"]
RunStatus = Literal["fixed", "cycle", "limit"]
OutcomeKind = Literal["positive", "negative", "spurious", "cycle", "limit"]


# ---------------------------------------------------------------------------
# Validation helpers
# ---------------------------------------------------------------------------
def _as_int(value: Any, name: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be an integer, not a boolean")
    try:
        result = int(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be an integer") from None
    if result != value and not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer")
    return result


def as_state(values: Any) -> np.ndarray:
    """Return a validated bipolar state vector as a fresh ``int8`` array."""
    array = np.asarray(values)
    if array.ndim != 1:
        raise ValueError("state must be a one-dimensional vector")
    n = int(array.size)
    if n < 2:
        raise ValueError("state must contain at least two neurons")
    if n > MAX_NEURONS:
        raise ValueError(f"state is too large: {n} > {MAX_NEURONS} neurons")
    if not np.all(np.isin(array, (-1, 1))):
        raise ValueError("state must contain only bipolar values -1 and +1")
    return array.astype(np.int8, copy=True)


def as_patterns(patterns: Any) -> np.ndarray:
    """Validate a ``(K, N)`` matrix of bipolar reference patterns."""
    array = np.asarray(patterns)
    if array.ndim != 2:
        raise ValueError("patterns must be a two-dimensional (K, N) matrix")
    k, n = array.shape
    if k < 1:
        raise ValueError("at least one pattern is required")
    if k > MAX_PATTERNS:
        raise ValueError(f"too many patterns: {k} > {MAX_PATTERNS}")
    if n < 2:
        raise ValueError("patterns must contain at least two pixels")
    if n > MAX_NEURONS:
        raise ValueError(f"patterns are too large: {n} > {MAX_NEURONS} pixels")
    if not np.all(np.isin(array, (-1, 1))):
        raise ValueError("patterns must contain only bipolar values -1 and +1")
    return array.astype(np.int8, copy=True)


def as_weight_matrix(W: Any) -> np.ndarray:
    """Validate a square weight matrix and return a float64 copy."""
    array = np.asarray(W, dtype=np.float64)
    if array.ndim != 2 or array.shape[0] != array.shape[1]:
        raise ValueError("W must be a square matrix")
    n = array.shape[0]
    if n < 2:
        raise ValueError("W must describe at least two neurons")
    if n > MAX_NEURONS:
        raise ValueError(f"W is too large: {n} > {MAX_NEURONS}")
    if not np.all(np.isfinite(array)):
        raise ValueError("W must contain finite values")
    return array.copy()


def as_state_matrix(states: Any) -> np.ndarray:
    """Validate a ``(M, N)`` matrix of bipolar states."""
    array = np.asarray(states)
    if array.ndim != 2:
        raise ValueError("states must be a two-dimensional (M, N) matrix")
    if array.shape[0] < 1:
        raise ValueError("at least one state is required")
    n = array.shape[1]
    if n < 2 or n > MAX_NEURONS:
        raise ValueError("state width is outside the supported range")
    if not np.all(np.isin(array, (-1, 1))):
        raise ValueError("states must contain only bipolar values -1 and +1")
    return array.astype(np.int8, copy=True)


def _jsonable(value: Any) -> Any:
    """Recursively convert NumPy scalars/arrays into JSON-safe Python values."""
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    return value


# ---------------------------------------------------------------------------
# Hebbian learning, energy, distances
# ---------------------------------------------------------------------------
def learn(patterns: Any) -> np.ndarray:
    """Build the Hebbian matrix ``W = (1/N) sum xi xi^T`` with ``diag(W)=0``."""
    xi = as_patterns(patterns)
    n = xi.shape[1]
    weights = (xi.T.astype(np.float64) @ xi.astype(np.float64)) / float(n)
    np.fill_diagonal(weights, 0.0)
    return weights


def energy(state: Any, W: Any) -> float:
    """Return ``E(s) = -0.5 * s^T W s`` for the current state."""
    s = as_state(state)
    weights = as_weight_matrix(W)
    if s.size != weights.shape[0]:
        raise ValueError("state and W dimensions do not match")
    return float(-0.5 * (s.astype(np.float64) @ weights @ s.astype(np.float64)))


def energy_many(states: Any, W: Any) -> np.ndarray:
    """Vectorised energy for a batch of states, shape ``(M,)``."""
    matrix = as_state_matrix(states).astype(np.float64)
    weights = as_weight_matrix(W)
    if matrix.shape[1] != weights.shape[0]:
        raise ValueError("states and W dimensions do not match")
    return -0.5 * np.einsum("ij,jk,ik->i", matrix, weights, matrix)


def hamming(first: Any, second: Any) -> int:
    """Number of differing bipolar positions (Hamming distance)."""
    a = as_state(first)
    b = as_state(second)
    if a.size != b.size:
        raise ValueError("states must have the same length")
    return int(np.count_nonzero(a != b))


def local_field(state: Any, W: Any, neuron: int) -> float:
    """Return ``h_i = sum_j W_ij s_j`` for one neuron."""
    s = as_state(state)
    weights = as_weight_matrix(W)
    index = _as_int(neuron, "neuron")
    if not 0 <= index < s.size:
        raise ValueError("neuron index is outside the state")
    if s.size != weights.shape[0]:
        raise ValueError("state and W dimensions do not match")
    return float(weights[index] @ s.astype(np.float64))


# ---------------------------------------------------------------------------
# Asynchronous dynamics
# ---------------------------------------------------------------------------
def make_order(n: int, policy: UpdatePolicy = "sequential", seed: int = 42) -> np.ndarray:
    """Return one fixed neuron order for a run.

    ``random`` draws a single permutation from the seed and reuses it for every
    sweep.  This keeps pauses/resumes reproducible and makes the micro-update
    phase (``update_index % N``) meaningful for cycle detection.
    """
    size = _as_int(n, "n")
    if size < 2 or size > MAX_NEURONS:
        raise ValueError("n is outside the supported range")
    if policy == "sequential":
        return np.arange(size, dtype=np.int64)
    if policy == "random":
        return np.random.default_rng(_as_int(seed, "seed")).permutation(size)
    raise ValueError("policy must be 'sequential' or 'random'")


def single_update(
    state: Any,
    W: Any,
    neuron: int,
    *,
    tie_tolerance: float = DEFAULT_TIE_TOLERANCE,
) -> tuple[np.ndarray, bool, float]:
    """Perform one asynchronous micro update of a single neuron.

    ``h_i = W_i . s``; the neuron becomes ``sign(h_i)``.  If ``h_i`` is zero
    (within ``tie_tolerance``) the old value is kept, which prevents artificial
    oscillations at exact ties on canonical networks.

    Returns ``(new_state, changed, h_i)``; the input state is not mutated.
    """
    s = as_state(state)
    weights = as_weight_matrix(W)
    index = _as_int(neuron, "neuron")
    if s.size != weights.shape[0]:
        raise ValueError("state and W dimensions do not match")
    if not 0 <= index < s.size:
        raise ValueError("neuron index is outside the state")
    field_value = float(weights[index] @ s.astype(np.float64))
    if abs(field_value) <= float(tie_tolerance):
        return s, False, field_value
    new_value = np.int8(1 if field_value > 0 else -1)
    changed = bool(new_value != s[index])
    s[index] = new_value
    return s, changed, field_value


def sweep(state: Any, W: Any, order: Any, *, tie_tolerance: float = DEFAULT_TIE_TOLERANCE) -> tuple[np.ndarray, int]:
    """Perform one full sequential sweep using a validated neuron order."""
    s = as_state(state)
    weights = as_weight_matrix(W)
    if s.size != weights.shape[0]:
        raise ValueError("state and W dimensions do not match")
    sequence = np.asarray(order, dtype=np.int64)
    if sequence.ndim != 1 or sequence.size != s.size or not np.array_equal(np.sort(sequence), np.arange(s.size)):
        raise ValueError("order must be a permutation of all neurons")
    changed = 0
    for neuron in sequence:
        s, did_change, _ = single_update(s, weights, int(neuron), tie_tolerance=tie_tolerance)
        changed += int(did_change)
    return s, changed


def is_canonical_weight_matrix(W: Any, *, tolerance: float = 1e-9) -> bool:
    """True when W is symmetric and has a numerically zero diagonal."""
    weights = as_weight_matrix(W)
    symmetric = np.allclose(weights, weights.T, atol=tolerance, rtol=0.0)
    zero_diagonal = np.allclose(np.diag(weights), 0.0, atol=tolerance, rtol=0.0)
    return bool(symmetric and zero_diagonal)


@dataclass
class RunResult:
    """Result of one dynamics run, including a compact replayable trace."""

    final_state: np.ndarray
    status: str
    micro_updates: int
    sweeps: int
    initial_energy: float
    final_energy: float
    energy_trace: list[float] = field(default_factory=list)
    hamming_trace: list[int] = field(default_factory=list)
    changed: list[int] = field(default_factory=list)
    states: list[np.ndarray] = field(default_factory=list)
    cycle_length: int | None = None
    cycle_start: int | None = None
    canonical: bool = True
    energy_monotone: bool | None = None
    classification: dict | None = None
    policy: str = "sequential"
    seed: int = 42
    synchronous: bool = False
    target_index: int | None = None
    tie_tolerance: float = DEFAULT_TIE_TOLERANCE

    def to_dict(self, *, include_states: bool = False) -> dict:
        payload = {
            "status": self.status,
            "micro_updates": int(self.micro_updates),
            "sweeps": int(self.sweeps),
            "initial_energy": float(self.initial_energy),
            "final_energy": float(self.final_energy),
            "energy_trace": list(map(float, self.energy_trace)),
            "hamming_trace": list(map(int, self.hamming_trace)),
            "changed": list(map(int, self.changed)),
            "cycle_length": self.cycle_length,
            "cycle_start": self.cycle_start,
            "canonical": bool(self.canonical),
            "energy_monotone": self.energy_monotone,
            "classification": _jsonable(self.classification),
            "policy": self.policy,
            "seed": int(self.seed),
            "synchronous": bool(self.synchronous),
            "target_index": self.target_index,
            "final_state": self.final_state.astype(int).tolist(),
        }
        if include_states:
            payload["states"] = [state.astype(int).tolist() for state in self.states]
        return payload


def _resolve_target(target: Any, patterns: Any | None, n: int) -> np.ndarray | None:
    if target is not None:
        resolved = as_state(target)
        if resolved.size != n:
            raise ValueError("target state length does not match W")
        return resolved
    if patterns is not None:
        matrix = as_patterns(patterns)
        if matrix.shape[1] != n:
            raise ValueError("patterns length does not match W")
        return matrix[0]
    return None


def run_until_stable(
    W: Any,
    state: Any,
    *,
    patterns: Any | None = None,
    target: Any | None = None,
    policy: UpdatePolicy = "sequential",
    seed: int = 42,
    max_sweeps: int = DEFAULT_MAX_SWEEPS,
    max_updates: int | None = None,
    record_states: bool = False,
    detect_cycles: bool | None = None,
    tie_tolerance: float = DEFAULT_TIE_TOLERANCE,
    energy_tolerance: float = DEFAULT_ENERGY_TOLERANCE,
) -> RunResult:
    """Run asynchronous dynamics until a fixed point, a cycle or the limit.

    A fixed point is declared only after a complete sweep changed nothing.
    Cycles are detected by a repeated state at the same micro-update phase.  On
    canonical networks (symmetric W, zero diagonal) cycle detection is skipped
    because asynchronous energy descent guarantees convergence.  For other
    matrices cycles are detected explicitly and reported as ``cycle``.
    """
    weights = as_weight_matrix(W)
    s = as_state(state)
    n = s.size
    if weights.shape[0] != n:
        raise ValueError("state and W dimensions do not match")
    sweeps_limit = max(1, min(_as_int(max_sweeps, "max_sweeps"), HARD_MAX_SWEEPS))
    updates_limit = sweeps_limit * n if max_updates is None else _as_int(max_updates, "max_updates")
    updates_limit = max(1, min(updates_limit, sweeps_limit * n))
    target_state = _resolve_target(target, patterns, n)
    canonical = is_canonical_weight_matrix(weights)
    if detect_cycles is None:
        detect_cycles = not canonical
    order = make_order(n, policy, seed)

    current = s.copy()
    initial_energy = energy(current, weights)
    traces = [initial_energy]
    hamming_trace = [hamming(current, target_state) if target_state is not None else -1]
    changed_log: list[int] = []
    states: list[np.ndarray] = [current.copy()] if record_states else []
    visited: dict[tuple[int, bytes], int] = {}
    if detect_cycles:
        visited[(0, current.tobytes())] = 0

    status: str = "limit"
    updates = 0
    changed_in_sweep = 0
    cycle_length: int | None = None
    cycle_start: int | None = None

    while updates < updates_limit:
        neuron = int(order[updates % n])
        current, changed, _field = single_update(current, weights, neuron, tie_tolerance=tie_tolerance)
        updates += 1
        if changed:
            changed_in_sweep += 1
        changed_log.append(neuron if changed else -1)
        traces.append(energy(current, weights))
        if target_state is not None:
            hamming_trace.append(hamming(current, target_state))
        if record_states:
            states.append(current.copy())

        if updates % n == 0 and changed_in_sweep == 0:
            status = "fixed"
            break
        if updates % n == 0:
            changed_in_sweep = 0
        if detect_cycles:
            phase = updates % n
            key = (phase, current.tobytes())
            previous = visited.get(key)
            if previous is not None:
                cycle_start = previous
                cycle_length = updates - previous
                status = "cycle"
                break
            visited[key] = updates

    sweeps = updates // n
    final_energy = traces[-1]
    monotone: bool | None = None
    if canonical:
        diffs = np.diff(np.asarray(traces, dtype=np.float64))
        monotone = bool(np.all(diffs <= float(energy_tolerance)))
    if patterns is not None or target_state is not None:
        if status == "fixed":
            classification = classify_fixed_point(current, patterns) if patterns is not None else None
        else:
            classification = {
                "kind": status,
                "pattern_index": None,
                "distance": None,
                "matches": [],
                "nearest": None,
                "note": "Состояние не является неподвижной точкой.",
            }
    else:
        classification = None
    if not record_states:
        states = [s, current.copy()]

    return RunResult(
        final_state=current,
        status=status,
        micro_updates=updates,
        sweeps=sweeps,
        initial_energy=initial_energy,
        final_energy=final_energy,
        energy_trace=traces,
        hamming_trace=hamming_trace,
        changed=changed_log,
        states=states,
        cycle_length=cycle_length,
        cycle_start=cycle_start,
        canonical=canonical,
        energy_monotone=monotone,
        classification=classification,
        policy=policy,
        seed=int(seed),
        synchronous=False,
        target_index=None,
        tie_tolerance=float(tie_tolerance),
    )


def run_batch(
    W: Any,
    states: Any,
    *,
    policy: UpdatePolicy = "sequential",
    seed: int = 42,
    max_sweeps: int = DEFAULT_MAX_SWEEPS,
    tie_tolerance: float = DEFAULT_TIE_TOLERANCE,
) -> dict:
    """Fast vectorised asynchronous convergence for many canonical states.

    Returns ``final_states``, per-row ``status`` (``fixed``/``limit``) and
    ``sweeps``.  This does not detect cycles; use :func:`run_until_stable` for
    non-canonical matrices where cycles are possible.
    """
    weights = as_weight_matrix(W)
    matrix = as_state_matrix(states)
    if matrix.shape[1] != weights.shape[0]:
        raise ValueError("states and W dimensions do not match")
    n = weights.shape[0]
    limit = max(1, min(_as_int(max_sweeps, "max_sweeps"), HARD_MAX_SWEEPS))
    order = make_order(n, policy, seed)
    current = matrix.astype(np.int8, copy=True)
    count = current.shape[0]
    last_change = np.full(count, -1, dtype=np.int64)
    broke_early = False

    for sweep_index in range(limit):
        changed_rows = np.zeros(count, dtype=bool)
        for neuron in order:
            old = current[:, neuron].astype(np.int16)
            field = current.astype(np.float64) @ weights[neuron]
            new = old.copy()
            mask = np.abs(field) > float(tie_tolerance)
            if np.any(mask):
                new[mask] = np.sign(field[mask]).astype(np.int16)
            diff = new != old
            if np.any(diff):
                current[diff, neuron] = new[diff].astype(np.int8)
                changed_rows |= diff
        last_change[changed_rows] = sweep_index
        if not np.any(changed_rows):
            broke_early = True
            break

    final_sweep = sweep_index
    if broke_early:
        fixed = np.ones(count, dtype=bool)
    else:
        fixed = last_change < (limit - 1)
    statuses = np.where(fixed, "fixed", "limit")
    sweeps = np.where(fixed, last_change + 1, limit)
    sweeps = np.maximum(sweeps, 1)
    return {
        "final_states": current,
        "status": statuses.tolist(),
        "sweeps": sweeps.astype(int).tolist(),
        "fixed": fixed,
        "max_sweeps": limit,
        "policy": policy,
        "seed": int(seed),
    }


# ---------------------------------------------------------------------------
# Synchronous comparison mode
# ---------------------------------------------------------------------------
def sync_step(state: Any, W: Any, *, tie_tolerance: float = DEFAULT_TIE_TOLERANCE) -> tuple[np.ndarray, int]:
    """Update all neurons from the *old* state in one synchronous tick."""
    s = as_state(state)
    weights = as_weight_matrix(W)
    if s.size != weights.shape[0]:
        raise ValueError("state and W dimensions do not match")
    fields = weights @ s.astype(np.float64)
    new = s.copy()
    mask = np.abs(fields) > float(tie_tolerance)
    new[mask] = np.sign(fields[mask]).astype(np.int8)
    changed = int(np.count_nonzero(new != s))
    return new, changed


def run_sync(
    W: Any,
    state: Any,
    *,
    patterns: Any | None = None,
    target: Any | None = None,
    max_sweeps: int = DEFAULT_MAX_SWEEPS,
    record_states: bool = True,
    tie_tolerance: float = DEFAULT_TIE_TOLERANCE,
) -> RunResult:
    """Synchronous dynamics for the explicit comparison demonstration.

    The energy is *not* guaranteed to be non-increasing here; the result
    reports that honestly and detects simple cycles.
    """
    weights = as_weight_matrix(W)
    s = as_state(state)
    n = s.size
    if weights.shape[0] != n:
        raise ValueError("state and W dimensions do not match")
    limit = max(1, min(_as_int(max_sweeps, "max_sweeps"), HARD_MAX_SWEEPS))
    target_state = _resolve_target(target, patterns, n)
    current = s.copy()
    traces = [energy(current, weights)]
    hamming_trace = [hamming(current, target_state) if target_state is not None else -1]
    states = [current.copy()] if record_states else []
    visited = {current.tobytes(): 0}
    status = "limit"
    cycles: int | None = None
    cycle_start: int | None = None
    ticks = 0
    for tick in range(1, limit + 1):
        current, changed = sync_step(current, weights, tie_tolerance=tie_tolerance)
        ticks = tick
        traces.append(energy(current, weights))
        if target_state is not None:
            hamming_trace.append(hamming(current, target_state))
        if record_states:
            states.append(current.copy())
        if changed == 0:
            status = "fixed"
            break
        key = current.tobytes()
        if key in visited:
            cycle_start = visited[key]
            cycles = tick - cycle_start
            status = "cycle"
            break
        visited[key] = tick
    classification = None
    if patterns is not None or target_state is not None:
        if status == "fixed" and patterns is not None:
            classification = classify_fixed_point(current, patterns)
        else:
            classification = {
                "kind": status,
                "pattern_index": None,
                "distance": None,
                "matches": [],
                "nearest": None,
                "note": "Синхронный режим не гарантирует сходимость.",
            }
    if not record_states:
        states = [s, current.copy()]
    return RunResult(
        final_state=current,
        status=status,
        micro_updates=ticks,
        sweeps=ticks,
        initial_energy=traces[0],
        final_energy=traces[-1],
        energy_trace=traces,
        hamming_trace=hamming_trace,
        changed=[],
        states=states,
        cycle_length=cycles,
        cycle_start=cycle_start,
        canonical=is_canonical_weight_matrix(weights),
        energy_monotone=None,
        classification=classification,
        policy="synchronous",
        seed=0,
        synchronous=True,
        tie_tolerance=float(tie_tolerance),
    )


# ---------------------------------------------------------------------------
# Classification of outcomes
# ---------------------------------------------------------------------------
def classify_fixed_point(state: Any, patterns: Any) -> dict:
    """Classify a fixed point as positive, negative or spurious.

    Exact matches against every stored pattern are reported.  Duplicate and
    antipodal patterns are marked as ambiguous because storing both ``xi`` and
    ``-xi`` does not create independent memories in the standard model.
    """
    s = as_state(state)
    xi = as_patterns(patterns)
    if s.size != xi.shape[1]:
        raise ValueError("state and patterns dimensions do not match")
    n = s.size
    positive = [index for index in range(xi.shape[0]) if np.array_equal(s, xi[index])]
    negative = [index for index in range(xi.shape[0]) if np.array_equal(s, -xi[index])]
    matches = [{"index": index, "orientation": "+"} for index in positive]
    matches += [{"index": index, "orientation": "-"} for index in negative]
    antipodal_duplicates = any(
        np.array_equal(xi[first], -xi[second])
        for first in range(xi.shape[0])
        for second in range(first + 1, xi.shape[0])
    )
    if positive:
        kind = "positive"
        index = positive[0]
        distance = 0
    elif negative:
        kind = "negative"
        index = negative[0]
        distance = 0
    else:
        kind = "spurious"
        index = None
        distance = min(
            min(hamming(s, xi[mu]), hamming(s, -xi[mu]))
            for mu in range(xi.shape[0])
        )
    nearest = None
    if kind == "spurious":
        best: tuple[int, str, int] | None = None
        for mu in range(xi.shape[0]):
            for orientation, target in (("+", xi[mu]), ("-", -xi[mu])):
                value = hamming(s, target)
                if best is None or value < best[2]:
                    best = (mu, orientation, value)
        if best is not None:
            nearest = {"index": best[0], "orientation": best[1], "distance": best[2]}
    ambiguous = bool(antipodal_duplicates or len(positive) > 1 or len(negative) > 1)
    note = ""
    if antipodal_duplicates:
        note = "В наборе есть антиподальные образы: xi и -xi не являются независимыми воспоминаниями."
    elif len(positive) > 1 or len(negative) > 1:
        note = "Один и тот же вектор совпал с несколькими эталонами (дубликаты)."
    return {
        "kind": kind,
        "pattern_index": index,
        "distance": int(distance),
        "matches": matches,
        "nearest": nearest,
        "ambiguous": ambiguous,
        "note": note,
        "unique_memories": len(unique_memory_indices(xi)),
    }


def classify_outcome(result: RunResult, patterns: Any) -> dict:
    """Classify a whole run, keeping cycle and limit separate from spurious."""
    if result.status == "fixed":
        return classify_fixed_point(result.final_state, patterns)
    if result.status == "cycle":
        return {
            "kind": "cycle",
            "pattern_index": None,
            "distance": None,
            "matches": [],
            "nearest": None,
            "cycle_length": result.cycle_length,
            "note": "Состояние циклически повторяется; это не неподвижный аттрактор.",
        }
    return {
        "kind": "limit",
        "pattern_index": None,
        "distance": None,
        "matches": [],
        "nearest": None,
        "note": "Достигнут лимит шагов; устойчивость не подтверждена.",
    }


def unique_memory_indices(patterns: Any) -> list[int]:
    """Indices of patterns that are unique up to the global sign flip."""
    xi = as_patterns(patterns)
    seen: set[tuple[int, ...]] = set()
    result: list[int] = []
    for index, pattern in enumerate(xi):
        key = tuple(int(value) for value in pattern)
        opposite = tuple(-value for value in key)
        if key in seen or opposite in seen:
            continue
        seen.add(key)
        result.append(index)
    return result


# ---------------------------------------------------------------------------
# Noise and correlations
# ---------------------------------------------------------------------------
def add_bit_flip_noise(
    pattern: Any,
    k: int,
    *,
    rng: np.random.Generator | None = None,
    seed: int | None = None,
) -> tuple[np.ndarray, list[int]]:
    """Flip exactly ``k`` distinct bits of a pattern (no replacement)."""
    base = as_state(pattern)
    flips = _as_int(k, "k")
    if flips < 0 or flips > base.size:
        raise ValueError(f"k must be between 0 and {base.size}")
    generator = rng if rng is not None else np.random.default_rng(seed)
    if flips:
        indices = np.sort(generator.choice(base.size, size=flips, replace=False))
    else:
        indices = np.asarray([], dtype=np.int64)
    noisy = base.copy()
    noisy[indices] *= -1
    return noisy, [int(index) for index in indices]


def pattern_correlations(patterns: Any) -> np.ndarray:
    """Return the ``(K, K)`` matrix of normalised dot products."""
    xi = as_patterns(patterns).astype(np.float64)
    n = xi.shape[1]
    return (xi @ xi.T) / float(n)


def correlation_summary(patterns: Any, names: Sequence[str] | None = None) -> dict:
    """Summarise pairwise correlations, duplicates and antipodal pairs."""
    xi = as_patterns(patterns)
    k = xi.shape[0]
    corr = pattern_correlations(xi)
    labels = list(names) if names is not None else [f"Образ {index + 1}" for index in range(k)]
    if len(labels) != k:
        raise ValueError("names length must match the number of patterns")
    pairs = []
    for first in range(k):
        for second in range(first + 1, k):
            pairs.append({
                "first": first,
                "second": second,
                "first_name": labels[first],
                "second_name": labels[second],
                "correlation": float(corr[first, second]),
                "abs_correlation": float(abs(corr[first, second])),
            })
    duplicates = [pair for pair in pairs if pair["correlation"] >= 1.0 - 1e-9]
    antipodal = [pair for pair in pairs if pair["correlation"] <= -1.0 + 1e-9]
    max_pair = max(pairs, key=lambda item: item["correlation"]) if pairs else None
    min_pair = min(pairs, key=lambda item: item["correlation"]) if pairs else None
    max_abs_pair = max(pairs, key=lambda item: item["abs_correlation"]) if pairs else None
    warnings: list[str] = []
    if duplicates:
        warnings.append("Есть совпадающие образы: они не добавляют новых независимых воспоминаний.")
    if antipodal:
        warnings.append("Есть пара xi и -xi: в стандартной сети это одно и то же воспоминание с точностью до знака.")
    if max_abs_pair and max_abs_pair["abs_correlation"] > 0.5 and not duplicates and not antipodal:
        warnings.append("Сильная корреляция эталонов может увеличить долю ложных аттракторов.")
    return {
        "matrix": corr.astype(float).tolist(),
        "names": labels,
        "pairs": pairs,
        "max_pair": max_pair,
        "min_pair": min_pair,
        "max_abs_pair": max_abs_pair,
        "duplicates": duplicates,
        "antipodal": antipodal,
        "warnings": warnings,
        "unique_memories": len(unique_memory_indices(xi)),
    }


# ---------------------------------------------------------------------------
# Weight perturbation and diagnostics
# ---------------------------------------------------------------------------
def weight_diagnostics(W: Any) -> dict:
    """Numerical invariants of a weight matrix."""
    weights = as_weight_matrix(W)
    asymmetry = weights - weights.T
    diagonal = np.diag(weights)
    symmetric = bool(np.allclose(weights, weights.T, atol=1e-9, rtol=0.0))
    zero_diagonal = bool(np.allclose(diagonal, 0.0, atol=1e-9, rtol=0.0))
    return {
        "n": int(weights.shape[0]),
        "symmetric": symmetric,
        "zero_diagonal": zero_diagonal,
        "canonical": bool(symmetric and zero_diagonal),
        "asymmetry_frobenius": float(np.linalg.norm(asymmetry)),
        "asymmetry_max": float(np.max(np.abs(asymmetry))),
        "max_abs_diagonal": float(np.max(np.abs(diagonal))),
        "rms": float(np.sqrt(np.mean(weights ** 2))),
        "energy_monotonicity_guaranteed": bool(symmetric and zero_diagonal),
    }


def perturb_weights(
    W: Any,
    *,
    noise_level: float = 0.0,
    seed: int = 42,
    distribution: Literal["normal", "uniform"] = "normal",
    enforce_symmetry: bool = True,
    enforce_zero_diagonal: bool = True,
) -> np.ndarray:
    """Perturb W by relative RMS noise and optionally restore invariants.

    ``noise_level`` is the standard deviation of the perturbation divided by
    the RMS of the base matrix (relative RMS amplitude).  The random draw is
    always generated in the same order, then symmetry and/or the zero diagonal
    are enforced *after* the noise, exactly as the journal variants require.
    """
    weights = as_weight_matrix(W)
    level = float(noise_level)
    if not math.isfinite(level) or level < 0:
        raise ValueError("noise_level must be a finite non-negative number")
    generator = np.random.default_rng(_as_int(seed, "seed"))
    rms = float(np.sqrt(np.mean(weights ** 2)))
    if rms == 0.0:
        rms = 1.0
    sigma = level * rms
    if distribution == "normal":
        noise = generator.normal(0.0, sigma, size=weights.shape) if sigma > 0 else np.zeros_like(weights)
    elif distribution == "uniform":
        bound = math.sqrt(3.0) * sigma
        noise = generator.uniform(-bound, bound, size=weights.shape) if bound > 0 else np.zeros_like(weights)
    else:
        raise ValueError("distribution must be 'normal' or 'uniform'")
    perturbed = weights + noise
    if enforce_symmetry:
        perturbed = 0.5 * (perturbed + perturbed.T)
    if enforce_zero_diagonal:
        np.fill_diagonal(perturbed, 0.0)
    return perturbed.astype(np.float64, copy=True)


# ---------------------------------------------------------------------------
# Monte Carlo / exhaustive basin estimates
# ---------------------------------------------------------------------------
def _classify_batch(final_states: np.ndarray, statuses: Sequence[str], patterns: np.ndarray) -> list[dict]:
    results = []
    for state, status in zip(final_states, statuses):
        if status == "fixed":
            results.append(classify_fixed_point(state, patterns))
        elif status == "cycle":
            results.append({"kind": "cycle", "pattern_index": None, "distance": None,
                            "matches": [], "nearest": None, "note": "Цикл."})
        else:
            results.append({"kind": "limit", "pattern_index": None, "distance": None,
                            "matches": [], "nearest": None, "note": "Лимит шагов."})
    return results


def _chunks(total: int, size: int) -> Iterable[tuple[int, int]]:
    for start in range(0, total, size):
        yield start, min(total, start + size)


def estimate_basins(
    W: Any,
    patterns: Any,
    *,
    trials: int = 500,
    seed: int = 42,
    policy: UpdatePolicy = "sequential",
    max_sweeps: int = DEFAULT_MAX_SWEEPS,
    exhaustive: bool = False,
    max_exhaustive_states: int = MAX_EXHAUSTIVE_STATES,
    progress: Any | None = None,
) -> dict:
    """Estimate the share of initial states reaching each outcome class.

    With ``exhaustive=True`` the whole state space is enumerated, but only for
    ``2**N <= max_exhaustive_states`` (default ``2**16``).  For larger N the
    result is a Monte Carlo estimate: sample starts, absolute counts and
    empirical fractions, never a claim about the exact basin volume.
    """
    weights = as_weight_matrix(W)
    xi = as_patterns(patterns)
    n = weights.shape[0]
    if xi.shape[1] != n:
        raise ValueError("patterns and W dimensions do not match")
    if exhaustive:
        total = 2**n
        if total > int(max_exhaustive_states):
            raise ValueError(
                f"exhaustive enumeration for N={n} needs {total} states, "
                f"above the limit {max_exhaustive_states}; use Monte Carlo"
            )
        if n > 20:
            raise ValueError("exhaustive enumeration is intentionally limited to N <= 20")
        indices = np.arange(total, dtype=np.uint64)
        bits = ((indices[:, None] >> np.arange(n, dtype=np.uint64)) & 1).astype(np.int8)
        starts = np.where(bits == 1, np.int8(1), np.int8(-1))
        method = "exhaustive"
        run_count = total
        sample_fraction = 1.0
    else:
        run_count = _as_int(trials, "trials")
        if run_count < 1 or run_count > MAX_MONTE_CARLO_TRIALS:
            raise ValueError(f"trials must be in 1..{MAX_MONTE_CARLO_TRIALS}")
        generator = np.random.default_rng(_as_int(seed, "seed"))
        starts = generator.choice(np.asarray([-1, 1], dtype=np.int8), size=(run_count, n))
        method = "monte_carlo"
        sample_fraction = min(1.0, float(run_count) / float(2**n))
    canonical = is_canonical_weight_matrix(weights)
    counts: Counter[str] = Counter({"positive": 0, "negative": 0, "spurious": 0, "cycle": 0, "limit": 0})
    per_pattern = [
        {"index": index, "positive": 0, "negative": 0}
        for index in range(xi.shape[0])
    ]
    attractor_counts: dict[bytes, dict] = {}
    chunk_size = 4096 if exhaustive else min(500, run_count)
    processed = 0
    sweeps_total = 0

    for start, stop in _chunks(run_count, chunk_size):
        chunk = starts[start:stop]
        if canonical:
            batch = run_batch(weights, chunk, policy=policy, seed=seed, max_sweeps=max_sweeps)
            finals = batch["final_states"]
            statuses = batch["status"]
            sweeps_total += int(sum(batch["sweeps"]))
        else:
            finals_list = []
            statuses_list = []
            for row in chunk:
                result = run_until_stable(
                    weights, row, patterns=xi, policy=policy, seed=seed,
                    max_sweeps=max_sweeps, record_states=False, detect_cycles=True,
                )
                finals_list.append(result.final_state)
                statuses_list.append(result.status)
                sweeps_total += int(result.sweeps)
            finals = np.asarray(finals_list, dtype=np.int8)
            statuses = statuses_list
        classifications = _classify_batch(finals, statuses, xi)
        for state, classification in zip(finals, classifications):
            kind = classification.get("kind", "spurious")
            if kind not in counts:
                kind = "spurious"
            counts[kind] += 1
            if kind in ("positive", "negative"):
                index = classification.get("pattern_index")
                if index is not None and index < len(per_pattern):
                    per_pattern[index][kind] += 1
            key = state.tobytes()
            entry = attractor_counts.get(key)
            if entry is None:
                entry = {
                    "state": state.astype(int).tolist(),
                    "count": 0,
                    "classification": classification,
                }
                attractor_counts[key] = entry
            entry["count"] += 1
        processed += len(chunk)
        if progress is not None:
            progress(processed / run_count, f"Обработано {processed} из {run_count} стартов")

    attractors = sorted(attractor_counts.values(), key=lambda item: item["count"], reverse=True)
    for entry in attractors:
        entry["fraction"] = entry["count"] / run_count
    totals = {key: int(counts[key]) for key in ("positive", "negative", "spurious", "cycle", "limit")}
    fractions = {key: totals[key] / run_count for key in totals}
    mean_sweeps = sweeps_total / float(run_count)
    fixed_share = (totals["positive"] + totals["negative"] + totals["spurious"]) / float(run_count)
    warnings: list[str] = []
    if method == "monte_carlo":
        warnings.append(
            "Monte Carlo: доли — эмпирические оценки на выборке, а не точная мощность бассейна."
        )
    if not canonical:
        warnings.append(
            "W неканоническая: монотонность энергии и сходимость не гарантированы; "
            "цикл и лимит учитываются отдельно."
        )
    if len(unique_memory_indices(xi)) < xi.shape[0]:
        warnings.append("Среди эталонов есть дубликаты или антиподы; независимых воспоминаний меньше K.")
    return _jsonable({
        "method": method,
        "N": n,
        "K": int(xi.shape[0]),
        "trials": run_count,
        "seed": int(seed),
        "policy": policy,
        "max_sweeps": int(max_sweeps),
        "counts": totals,
        "fractions": fractions,
        "per_pattern": per_pattern,
        "attractors": attractors,
        "unique_attractors": len(attractors),
        "mean_sweeps": mean_sweeps,
        "fixed_share": fixed_share,
        "state_space": 2**n,
        "sample_fraction": sample_fraction,
        "canonical": canonical,
        "warnings": warnings,
    })


def estimate_recall(
    W: Any,
    patterns: Any,
    *,
    k_values: Sequence[int] | None = None,
    trials: int = 50,
    seed: int = 42,
    policy: UpdatePolicy = "sequential",
    max_sweeps: int = DEFAULT_MAX_SWEEPS,
    progress: Any | None = None,
) -> dict:
    """Estimate recall success for every Hamming-noise level ``k``.

    For each ``k`` and each reference pattern, ``trials`` independent random
    ``k``-bit flips are generated.  ``success`` means the final fixed point is
    exactly the positive reference.  The returned ``max_k_*`` values are
    statistical descriptions of this run, not a guaranteed noise radius:
    a guarantee would require exhaustive enumeration of all flips.
    """
    weights = as_weight_matrix(W)
    xi = as_patterns(patterns)
    n = weights.shape[0]
    k_count = xi.shape[0]
    if xi.shape[1] != n:
        raise ValueError("patterns and W dimensions do not match")
    trials_per_pattern = _as_int(trials, "trials")
    if trials_per_pattern < 1 or trials_per_pattern > 500:
        raise ValueError("trials per pattern must be in 1..500")
    levels = list(range(n + 1)) if k_values is None else sorted({_as_int(k, "k") for k in k_values})
    if not levels or levels[0] < 0 or levels[-1] > n:
        raise ValueError(f"k_values must be within 0..{n}")
    generator = np.random.default_rng(_as_int(seed, "seed"))
    rows: list[dict] = []
    per_pattern_rows: list[dict] = []
    total_runs = len(levels) * k_count * trials_per_pattern
    completed = 0
    successes_by_k: dict[int, int] = {}
    transition_example: dict | None = None

    for k in levels:
        starts: list[np.ndarray] = []
        owners: list[int] = []
        flips_by_run: list[list[int]] = []
        for pattern_index in range(k_count):
            for _ in range(trials_per_pattern):
                noisy, flipped = add_bit_flip_noise(xi[pattern_index], k, rng=generator)
                starts.append(noisy)
                owners.append(pattern_index)
                flips_by_run.append(flipped)
        batch = run_batch(weights, np.asarray(starts), policy=policy, seed=seed, max_sweeps=max_sweeps)
        finals = batch["final_states"]
        statuses = batch["status"]
        classifications = _classify_batch(finals, statuses, xi)
        successes = 0
        counts = Counter({"positive": 0, "negative": 0, "spurious": 0,
                          "other_positive": 0, "cycle": 0, "limit": 0})
        per_pattern_success = [0] * k_count
        first_failure: dict | None = None
        for run_index, (owner, final, status, classification) in enumerate(
            zip(owners, finals, statuses, classifications)
        ):
            kind = classification.get("kind", "spurious")
            if status == "fixed" and np.array_equal(final, xi[owner]):
                successes += 1
                per_pattern_success[owner] += 1
                counts["positive"] += 1
            else:
                if status == "fixed":
                    if kind == "negative":
                        counts["negative"] += 1
                    elif kind == "positive":
                        counts["other_positive"] += 1
                    else:
                        counts["spurious"] += 1
                else:
                    counts[status] += 1
                if first_failure is None:
                    first_failure = {
                        "pattern_index": int(owner),
                        "k": int(k),
                        "noisy_state": starts[run_index].astype(int).tolist(),
                        "final_state": final.astype(int).tolist(),
                        "classification": classification,
                        "flipped": flips_by_run[run_index],
                    }
        total = len(starts)
        successes_by_k[k] = successes
        rows.append(_jsonable({
            "k": int(k),
            "percent_noise": 100.0 * k / n,
            "trials": total,
            "successes": successes,
            "rate": successes / total,
            "other_positive": counts["other_positive"],
            "negative": counts["negative"],
            "spurious": counts["spurious"],
            "cycle": counts["cycle"],
            "limit": counts["limit"],
            "per_pattern_success": per_pattern_success,
        }))
        per_pattern_rows.append(_jsonable({
            "k": int(k),
            "successes": per_pattern_success,
            "trials_per_pattern": trials_per_pattern,
            "rates": [value / trials_per_pattern for value in per_pattern_success],
        }))
        if first_failure is not None and transition_example is None and k > 0:
            previous_successes = successes_by_k.get(k - 1, 0)
            if previous_successes > successes:
                transition_example = _jsonable({
                    **first_failure,
                    "previous_successes": previous_successes,
                    "this_successes": successes,
                    "note": "При переходе от k-1 к k успешных восстановлений стало меньше.",
                })
        completed += total
        if progress is not None:
            progress(completed / total_runs, f"k={k}: {successes} из {total} успешных")

    def _max_k(predicate) -> int | None:
        values = [row["k"] for row in rows if predicate(row)]
        return max(values) if values else None

    max_any = _max_k(lambda row: row["successes"] > 0)
    max_all = _max_k(lambda row: row["successes"] == row["trials"])
    max_95 = _max_k(lambda row: row["rate"] >= 0.95)
    max_50 = _max_k(lambda row: row["rate"] >= 0.50)
    warnings = [
        "Успех — точное совпадение конечного состояния с положительным эталоном.",
        "Гарантированного радиуса шума нет: это статистическая оценка при заданном seed и числе проб.",
    ]
    if not is_canonical_weight_matrix(weights):
        warnings.append("W неканоническая: сходимость и монотонность энергии не гарантированы.")
    return _jsonable({
        "N": n,
        "K": k_count,
        "trials_per_pattern": trials_per_pattern,
        "seed": int(seed),
        "policy": policy,
        "k_values": levels,
        "rows": rows,
        "per_pattern": per_pattern_rows,
        "max_k_any_success": max_any,
        "max_k_all_success": max_all,
        "max_k_rate_95": max_95,
        "max_k_rate_50": max_50,
        "guaranteed_k": None,
        "transition_example": transition_example,
        "warnings": warnings,
    })


# ---------------------------------------------------------------------------
# Weight-noise robustness variants
# ---------------------------------------------------------------------------
WEIGHT_CONDITIONS: tuple[dict, ...] = (
    {
        "id": "baseline",
        "label": "Базовая W без шума",
        "enforce_symmetry": True,
        "enforce_zero_diagonal": True,
        "add_noise": False,
    },
    {
        "id": "noise_symmetry_zero",
        "label": "Шум + симметрия + нули диагонали",
        "enforce_symmetry": True,
        "enforce_zero_diagonal": True,
        "add_noise": True,
    },
    {
        "id": "noise_zero",
        "label": "Шум + нули диагонали (без симметрии)",
        "enforce_symmetry": False,
        "enforce_zero_diagonal": True,
        "add_noise": True,
    },
    {
        "id": "noise_symmetry",
        "label": "Шум + симметрия (без нулевой диагонали)",
        "enforce_symmetry": True,
        "enforce_zero_diagonal": False,
        "add_noise": True,
    },
    {
        "id": "noise_only",
        "label": "Шум (без гарантий симметрии и диагонали)",
        "enforce_symmetry": False,
        "enforce_zero_diagonal": False,
        "add_noise": True,
    },
)


def estimate_weight_robustness(
    W: Any,
    patterns: Any,
    *,
    noise_levels: Sequence[float] = (0.0, 0.05, 0.1, 0.2),
    input_noise_k: int = 5,
    trials: int = 100,
    seed: int = 42,
    policy: UpdatePolicy = "sequential",
    max_sweeps: int = DEFAULT_MAX_SWEEPS,
    progress: Any | None = None,
) -> dict:
    """Compare four journal weight variants on identical noisy inputs.

    All conditions receive exactly the same set of input states (the same
    patterns and the same flip indices) so differences are attributable to the
    weight conditions.  Symmetry/zero-diagonal enforcement happens after the
    perturbation and is reported numerically.
    """
    weights = as_weight_matrix(W)
    xi = as_patterns(patterns)
    n = weights.shape[0]
    if xi.shape[1] != n:
        raise ValueError("patterns and W dimensions do not match")
    run_trials = _as_int(trials, "trials")
    if run_trials < 1 or run_trials > 2000:
        raise ValueError("trials must be in 1..2000")
    input_k = _as_int(input_noise_k, "input_noise_k")
    if not 0 <= input_k <= n:
        raise ValueError(f"input_noise_k must be in 0..{n}")
    levels = sorted({float(level) for level in noise_levels})
    if not levels or levels[0] < 0 or not all(math.isfinite(level) for level in levels):
        raise ValueError("noise_levels must be finite non-negative values")
    generator = np.random.default_rng(_as_int(seed, "seed"))
    inputs: list[np.ndarray] = []
    owners: list[int] = []
    for index in range(run_trials):
        owner = index % xi.shape[0]
        noisy, _ = add_bit_flip_noise(xi[owner], input_k, rng=generator)
        inputs.append(noisy)
        owners.append(owner)
    inputs_matrix = np.asarray(inputs)
    owners_array = np.asarray(owners)

    rows: list[dict] = []
    matrices: list[dict] = []
    representative_level = max(levels)
    total_runs = len(levels) * len(WEIGHT_CONDITIONS) * run_trials
    completed = 0
    warnings: list[str] = [
        "Шум W — относительная среднеквадратичная амплитуда нормального распределения.",
        "Условия симметрии и нулевой диагонали применяются после возмущения.",
    ]
    for level in levels:
        for condition in WEIGHT_CONDITIONS:
            if not condition["add_noise"] and level != levels[0]:
                continue
            candidate = perturb_weights(
                weights,
                noise_level=level,
                seed=seed,
                distribution="normal",
                enforce_symmetry=condition["enforce_symmetry"],
                enforce_zero_diagonal=condition["enforce_zero_diagonal"],
            )
            batch = run_batch(candidate, inputs_matrix, policy=policy, seed=seed, max_sweeps=max_sweeps)
            finals = batch["final_states"]
            successes = int(np.sum([np.array_equal(final, xi[owner]) for final, owner in zip(finals, owners_array)]))
            diagnostics = weight_diagnostics(candidate)
            rows.append(_jsonable({
                "condition": condition["id"],
                "label": condition["label"],
                "noise_level": level,
                "input_noise_k": input_k,
                "trials": run_trials,
                "successes": successes,
                "rate": successes / run_trials,
                "symmetric": diagnostics["symmetric"],
                "zero_diagonal": diagnostics["zero_diagonal"],
                "canonical": diagnostics["canonical"],
                "asymmetry_frobenius": diagnostics["asymmetry_frobenius"],
                "max_abs_diagonal": diagnostics["max_abs_diagonal"],
                "energy_monotonicity_guaranteed": diagnostics["energy_monotonicity_guaranteed"],
            }))
            if level == representative_level:
                matrices.append({
                    "condition": condition["id"],
                    "label": condition["label"],
                    "noise_level": level,
                    "W": candidate.astype(float).tolist(),
                    "delta_W": (candidate - weights).astype(float).tolist(),
                    "diagnostics": diagnostics,
                })
            completed += run_trials
            if progress is not None:
                progress(completed / total_runs, f"{condition['label']} · шум W {level:.2f}")
    for matrix in matrices:
        if not matrix["diagnostics"]["canonical"]:
            warnings.append(
                f"В режиме «{matrix['label']}» условия теоремы не выполнены: "
                "энергия может не убывать, возможны циклы."
            )
            break
    return _jsonable({
        "N": n,
        "K": int(xi.shape[0]),
        "noise_levels": levels,
        "input_noise_k": input_k,
        "trials": run_trials,
        "seed": int(seed),
        "policy": policy,
        "rows": rows,
        "matrices": matrices,
        "conditions": [dict(item) for item in WEIGHT_CONDITIONS],
        "warnings": warnings,
    })


def estimate_basins_for_sets(
    W: Any,
    patterns: Any,
    *,
    trials: int = 300,
    seed: int = 42,
    **kwargs: Any,
) -> dict:
    """Convenience alias kept for callers that group studies by K."""
    return estimate_basins(W, patterns, trials=trials, seed=seed, **kwargs)
