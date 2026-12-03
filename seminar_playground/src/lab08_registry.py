"""Immutable experiment registry for Lab 08.

The registry lives in ``st.session_state`` but knows nothing about Streamlit.
Records are frozen JSON-safe snapshots: changing the current editor, K, noise
level or grid size can never mutate an earlier result.  History survives
navigation; only an explicit confirmed action may clear it.

Import is deliberately strict: JSON only, no pickle, bounded sizes and
validated bipolar states.  Schemas are versioned so old files can be rejected
with a clear message instead of being misinterpreted.
"""
from __future__ import annotations

import hashlib
import json
import math
from datetime import datetime, timezone
from typing import Any, Iterable, Sequence

import numpy as np

from .lab08_hopfield import MAX_NEURONS, MAX_PATTERNS, as_patterns
from .lab08_patterns import pattern_library_hash, validate_patterns

SCHEMA_VERSION = 1
REGISTRY_KEY = "lab08_registry"
MAX_RECORDS = 500
MAX_IMPORT_BYTES = 8 * 1024 * 1024
MAX_TRACE_POINTS = 200_000
MAX_TABLE_ROWS = 20_000
CLEAR_CONFIRMATION = "ОЧИСТИТЬ"

EXPECTED_KINDS = {
    "dynamics",
    "basins",
    "recall",
    "robustness",
    "correlations",
    "compare_load",
    "dynamics_comparison",
    "task",
}
KIND_LABELS = {
    "dynamics": "Динамика",
    "basins": "Бассейны",
    "recall": "Восстановление",
    "robustness": "Шум весов",
    "correlations": "Корреляции",
    "compare_load": "Сравнение K",
    "dynamics_comparison": "Сравнение стартов",
    "task": "Мини-задание",
}
UPDATE_POLICIES = {"sequential", "random", "synchronous", "manual"}


def utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def new_registry() -> dict:
    return {"schema_version": SCHEMA_VERSION, "next_id": 1, "records": []}


def ensure_registry(value: Any) -> dict:
    """Return a valid registry object, replacing a malformed one safely."""
    if not isinstance(value, dict) or value.get("schema_version") != SCHEMA_VERSION:
        return new_registry()
    records = value.get("records")
    if not isinstance(records, list):
        return new_registry()
    try:
        next_id = int(value.get("next_id", 1))
    except (TypeError, ValueError):
        next_id = 1
    return {"schema_version": SCHEMA_VERSION, "next_id": max(1, next_id), "records": records}


def _canonical(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _deep_freeze(value: Any) -> Any:
    """Round-trip through JSON so snapshots cannot alias mutable objects."""
    return json.loads(_canonical(_jsonable(value)))


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        number = float(value)
        if not math.isfinite(number):
            raise ValueError("snapshot contains a non-finite number")
        return number
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("snapshot contains a non-finite number")
    return value


def content_digest(record: dict) -> str:
    payload = {key: value for key, value in record.items() if key not in ("experiment_id", "created_at", "content_digest", "name")}
    return hashlib.sha256(_canonical(_jsonable(payload)).encode("utf-8")).hexdigest()


def group_key(patterns: Any, names: Sequence[str] | None = None) -> str:
    _, matrix = validate_patterns(patterns, names)
    digest = pattern_library_hash(matrix)
    return f"N{matrix.shape[1]}-K{matrix.shape[0]}-{digest[:8]}"


def _validate_record(record: Any, *, index: int) -> dict:
    if not isinstance(record, dict):
        raise ValueError(f"record #{index} must be an object")
    kind = str(record.get("kind", ""))
    if kind not in EXPECTED_KINDS:
        raise ValueError(f"record #{index}: unknown kind {kind!r}")
    try:
        n = int(record.get("N"))
        k = int(record.get("K"))
    except (TypeError, ValueError):
        raise ValueError(f"record #{index}: N and K must be integers") from None
    if kind == "task":
        if not 0 <= n <= MAX_NEURONS or not 0 <= k <= MAX_PATTERNS:
            raise ValueError(f"record #{index}: task N/K outside supported range")
    else:
        if not 2 <= n <= MAX_NEURONS:
            raise ValueError(f"record #{index}: N={n} outside 2..{MAX_NEURONS}")
        if not 1 <= k <= MAX_PATTERNS:
            raise ValueError(f"record #{index}: K={k} outside 1..{MAX_PATTERNS}")
    patterns = record.get("patterns")
    aggregate_kinds = {"compare_load", "dynamics_comparison"}
    if kind != "task" and kind not in aggregate_kinds:
        if patterns is not None:
            matrix = as_patterns(patterns)
            if matrix.shape != (k, n):
                raise ValueError(f"record #{index}: patterns shape does not match K×N")
        elif record.get("pattern_library_hash") in (None, ""):
            raise ValueError(f"record #{index}: patterns or pattern_library_hash required")
    elif kind in aggregate_kinds and patterns is not None:
        matrix = as_patterns(patterns)
        if matrix.shape != (k, n):
            raise ValueError(f"record #{index}: patterns shape does not match K×N")
    policy = str(record.get("update_policy", "sequential"))
    if policy not in UPDATE_POLICIES:
        raise ValueError(f"record #{index}: unsupported update_policy {policy!r}")
    seed = record.get("seed", 0)
    if not isinstance(seed, int) or isinstance(seed, bool) or not 0 <= seed <= 2**32 - 1:
        raise ValueError(f"record #{index}: seed must be an integer in 0..2^32-1")
    for field_name in ("start_state", "end_state", "reference_state"):
        state = record.get(field_name)
        if state is None:
            continue
        vector = np.asarray(state)
        if vector.shape != (n,):
            raise ValueError(f"record #{index}: {field_name} must have length N")
        if not np.all(np.isin(vector, (-1, 1))):
            raise ValueError(f"record #{index}: {field_name} must be bipolar")
    trace = record.get("energy_trace") or []
    if not isinstance(trace, list) or len(trace) > MAX_TRACE_POINTS:
        raise ValueError(f"record #{index}: invalid energy_trace")
    for value in trace:
        if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(float(value)):
            raise ValueError(f"record #{index}: energy_trace contains a non-finite value")
    tables = record.get("tables") or {}
    if not isinstance(tables, dict):
        raise ValueError(f"record #{index}: tables must be an object")
    for table in tables.values():
        if not isinstance(table, list) or len(table) > MAX_TABLE_ROWS:
            raise ValueError(f"record #{index}: invalid table")
    if not isinstance(record.get("metrics", {}), dict):
        raise ValueError(f"record #{index}: metrics must be an object")
    record = _deep_freeze(record)
    record["schema_version"] = SCHEMA_VERSION
    record["kind"] = kind
    record["N"] = n
    record["K"] = k
    record["update_policy"] = policy
    record["seed"] = seed
    record.setdefault("name", f"Запись {index + 1}")
    record.setdefault("notes", "")
    record.setdefault("status", "recorded")
    record.setdefault("metrics", {})
    record.setdefault("warnings", [])
    record.setdefault("created_at", utc_now())
    return record


def freeze_record(record: dict) -> dict:
    return _validate_record(record, index=0)


def add_record(registry: dict, record: dict) -> dict:
    """Append an immutable snapshot and return a new registry object."""
    store = ensure_registry(registry)
    if len(store["records"]) >= MAX_RECORDS:
        raise ValueError(f"registry is full ({MAX_RECORDS} records); export and clear it")
    payload = _validate_record(record, index=len(store["records"]))
    number = int(store.get("next_id", 1))
    payload["experiment_id"] = f"L8-{number:04d}"
    payload["created_at"] = payload.get("created_at") or utc_now()
    if payload.get("patterns") is not None:
        payload.setdefault("group_key", group_key(payload["patterns"], payload.get("pattern_names")))
    else:
        payload.setdefault("group_key", f"N{payload.get('N', 0)}-K{payload.get('K', 0)}-{payload['kind']}")
    payload["content_digest"] = content_digest(payload)
    store = {
        "schema_version": SCHEMA_VERSION,
        "next_id": number + 1,
        "records": list(store["records"]) + [payload],
    }
    return store


def add_many(registry: dict, records: Iterable[dict]) -> dict:
    store = ensure_registry(registry)
    for record in records:
        store = add_record(store, record)
    return store


def delete_history(registry: dict, *, confirmed: bool) -> dict:
    """Clear history only after an explicit confirmation."""
    if not confirmed:
        raise ValueError("history deletion requires explicit confirmation")
    return new_registry()


def filter_records(
    records: Sequence[dict],
    *,
    k: int | None = None,
    kind: str | None = None,
    seed: int | None = None,
    n: int | None = None,
    group: str | None = None,
) -> list[dict]:
    result = []
    for record in records:
        if k is not None and int(record.get("K", -1)) != int(k):
            continue
        if kind is not None and record.get("kind") != kind:
            continue
        if seed is not None and int(record.get("seed", -1)) != int(seed):
            continue
        if n is not None and int(record.get("N", -1)) != int(n):
            continue
        if group is not None and record.get("group_key") != group:
            continue
        result.append(record)
    return result


def registry_rows(records: Sequence[dict]) -> list[dict]:
    rows = []
    for record in records:
        metrics = record.get("metrics") or {}
        classification = record.get("classification") or {}
        rows.append({
            "ID": record.get("experiment_id", "—"),
            "Название": record.get("name", "—"),
            "Тип": KIND_LABELS.get(record.get("kind", ""), record.get("kind", "—")),
            "N": record.get("N"),
            "K": record.get("K"),
            "Seed": record.get("seed"),
            "Шум k": record.get("noise_k", "—"),
            "Статус": record.get("status", "—"),
            "Итог": classification.get("kind", metrics.get("outcome", "—")),
            "Группа": record.get("group_key", "—"),
            "Создано": record.get("created_at", "—"),
        })
    return rows


def record_summary(record: dict) -> dict:
    return {
        "experiment_id": record.get("experiment_id"),
        "name": record.get("name"),
        "kind": record.get("kind"),
        "N": record.get("N"),
        "K": record.get("K"),
        "seed": record.get("seed"),
        "status": record.get("status"),
        "classification": record.get("classification"),
        "metrics": record.get("metrics"),
        "warnings": record.get("warnings", []),
    }


def export_registry(registry: dict) -> bytes:
    store = ensure_registry(registry)
    payload = {
        "schema_version": SCHEMA_VERSION,
        "encoding": "utf-8",
        "exported_at": utc_now(),
        "records": store["records"],
    }
    raw = json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False).encode("utf-8")
    if len(raw) > MAX_IMPORT_BYTES:
        raise ValueError("registry export is too large; export fewer records or a ZIP")
    return raw


def import_registry(payload: bytes | str, *, existing: dict | None = None) -> dict:
    """Validate and merge a JSON history file; reject unsafe or malformed data."""
    if isinstance(payload, str):
        raw = payload.encode("utf-8")
    elif isinstance(payload, (bytes, bytearray)):
        raw = bytes(payload)
    else:
        raise ValueError("history import expects bytes")
    if len(raw) > MAX_IMPORT_BYTES:
        raise ValueError(f"history file is larger than {MAX_IMPORT_BYTES // (1024 * 1024)} MB")
    try:
        data = json.loads(raw.decode("utf-8-sig"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"history is not valid UTF-8 JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError("history must be a JSON object")
    try:
        schema = int(data.get("schema_version", -1))
    except (TypeError, ValueError):
        schema = -1
    if schema != SCHEMA_VERSION:
        raise ValueError(f"unsupported history schema; expected {SCHEMA_VERSION}")
    records = data.get("records")
    if not isinstance(records, list):
        raise ValueError("history must contain a 'records' list")
    if len(records) > MAX_RECORDS:
        raise ValueError(f"history contains more than {MAX_RECORDS} records")
    store = ensure_registry(existing) if existing is not None else new_registry()
    existing_ids = {record.get("experiment_id") for record in store["records"]}
    existing_digests = {record.get("content_digest") for record in store["records"]}
    for index, record in enumerate(records):
        clean = _validate_record(record, index=index)
        digest = clean.get("content_digest") or content_digest(clean)
        if digest in existing_digests:
            continue
        old_id = str(clean.get("experiment_id") or "")
        if old_id and old_id not in existing_ids:
            experiment_id = old_id
            number = _id_number(old_id)
            if number is not None:
                store["next_id"] = max(int(store.get("next_id", 1)), number + 1)
        else:
            experiment_id = f"L8-{int(store.get('next_id', 1)):04d}"
            store["next_id"] = int(store.get("next_id", 1)) + 1
        clean["experiment_id"] = experiment_id
        clean["created_at"] = clean.get("created_at") or utc_now()
        clean["content_digest"] = digest
        existing_ids.add(experiment_id)
        existing_digests.add(digest)
        store["records"].append(clean)
    return store


def _id_number(value: str) -> int | None:
    try:
        prefix, number = value.rsplit("-", 1)
        if prefix != "L8":
            return None
        return int(number)
    except (ValueError, AttributeError):
        return None


def clear_record(registry: dict, experiment_id: str) -> dict:
    """Remove one record explicitly (used only by a confirmed UI action)."""
    store = ensure_registry(registry)
    remaining = [record for record in store["records"] if record.get("experiment_id") != experiment_id]
    return {"schema_version": SCHEMA_VERSION, "next_id": store.get("next_id", 1), "records": remaining}


# ---------------------------------------------------------------------------
# Record builders used by the UI
# ---------------------------------------------------------------------------
def dynamics_record(
    *,
    memory: dict,
    name: str,
    summary: dict,
    start_state: Any,
    noise_k: int,
    notes: str = "",
    task_id: str | None = None,
    warnings: Sequence[str] | None = None,
    extra: dict | None = None,
) -> dict:
    classification = summary.get("classification") or {}
    metrics = {
        "initial_energy": summary.get("initial_energy"),
        "final_energy": summary.get("final_energy"),
        "delta_energy": summary.get("delta_energy"),
        "hamming_start": summary.get("hamming_start"),
        "hamming_final": summary.get("hamming_final"),
        "sweeps": summary.get("sweeps"),
        "micro_updates": summary.get("micro_updates"),
        "outcome": classification.get("kind"),
        "cycle_length": summary.get("cycle_length"),
        "energy_monotone": summary.get("energy_monotone"),
    }
    record = {
        "kind": "dynamics",
        "name": name,
        "N": memory["N"],
        "K": memory["K"],
        "patterns": memory["patterns"].astype(int).tolist(),
        "pattern_names": memory["names"],
        "pattern_library_hash": memory["pattern_hash"],
        "W_config": {
            "rule": "hebb",
            "normalization": "1/N",
            "zero_diagonal": True,
            "symmetric": True,
            "threshold": 0.0,
            "bias": False,
        },
        "update_policy": summary.get("policy", "sequential"),
        "seed": int(summary.get("seed", 42)),
        "start_state": np.asarray(start_state, dtype=int).tolist(),
        "end_state": summary.get("final_state"),
        "reference_state": memory["patterns"][int(summary.get("reference_index", 0))].astype(int).tolist(),
        "reference_index": int(summary.get("reference_index", 0)),
        "noise_k": int(noise_k),
        "steps": int(summary.get("micro_updates", 0)),
        "sweeps": int(summary.get("sweeps", 0)),
        "energy_trace": [float(value) for value in summary.get("energy_trace", [])],
        "status": summary.get("status", "limit"),
        "classification": classification,
        "metrics": metrics,
        "notes": notes,
        "warnings": list(warnings or []),
        "task_id": task_id,
    }
    if extra:
        record.update(extra)
    return freeze_record(record)


def study_record(
    *,
    memory: dict | None,
    kind: str,
    name: str,
    result: dict,
    notes: str = "",
    warnings: Sequence[str] | None = None,
    extra: dict | None = None,
    task_id: str | None = None,
) -> dict:
    if kind not in EXPECTED_KINDS:
        raise ValueError(f"unknown study kind: {kind}")
    rows = result.get("rows", [])
    metrics = {
        "outcome": kind,
        "rows": len(rows),
        "summary": result.get("summary", {}),
    }
    if kind == "basins":
        metrics.update(result.get("counts", {}))
        metrics.update({f"fraction_{key}": value for key, value in result.get("fractions", {}).items()})
        metrics["unique_attractors"] = result.get("unique_attractors")
    elif kind == "compare_load":
        metrics["k_values"] = result.get("k_values")
    record = {
        "kind": kind,
        "name": name,
        "N": result.get("N", memory["N"] if memory else 0),
        "K": result.get("K", memory["K"] if memory else 1),
        "patterns": memory["patterns"].astype(int).tolist() if memory else None,
        "pattern_names": memory["names"] if memory else [],
        "pattern_library_hash": memory["pattern_hash"] if memory else result.get("pattern_hash"),
        "W_config": {
            "rule": "hebb",
            "normalization": "1/N",
            "zero_diagonal": True,
            "symmetric": True,
            "threshold": 0.0,
        },
        "update_policy": result.get("policy", "sequential"),
        "seed": result.get("seed", 42),
        "noise_k": result.get("input_noise_k", result.get("recall_k")),
        "steps": 0,
        "status": "recorded",
        "metrics": metrics,
        "tables": {"rows": rows},
        "notes": notes,
        "warnings": list(warnings or []) + list(result.get("warnings", [])),
        "task_id": task_id,
    }
    if extra:
        record.update(extra)
    return freeze_record(record)


def task_record(
    *,
    task_id: str,
    name: str,
    hypothesis: str,
    action: str,
    observation: str,
    conclusion: str,
    checklist: dict,
    memory: dict | None = None,
    extra: dict | None = None,
) -> dict:
    record = {
        "kind": "task",
        "name": name,
        "task_id": task_id,
        "N": memory["N"] if memory else 0,
        "K": memory["K"] if memory else 0,
        "patterns": memory["patterns"].astype(int).tolist() if memory else None,
        "pattern_names": memory["names"] if memory else [],
        "pattern_library_hash": memory["pattern_hash"] if memory else "",
        "update_policy": "manual",
        "seed": 42,
        "status": "completed" if all(checklist.values()) else "in_progress",
        "metrics": {
            "checklist": dict(checklist),
            "hypothesis": hypothesis,
            "action": action,
            "observation": observation,
            "conclusion": conclusion,
        },
        "notes": conclusion,
        "warnings": [],
    }
    if extra:
        record.update(extra)
    return freeze_record(record)
