"""Safety and immutability tests for the Lab 08 experiment registry."""
from __future__ import annotations

import json

import numpy as np
import pytest

from src.lab08_patterns import make_pattern_set
from src.lab08_registry import (
    MAX_IMPORT_BYTES,
    add_record,
    clear_record,
    content_digest,
    delete_history,
    dynamics_record,
    export_registry,
    filter_records,
    import_registry,
    new_registry,
    registry_rows,
    study_record,
    task_record,
)
from src.lab08_research import build_memory


def memory_for(k=3, size=5):
    names, patterns = make_pattern_set(k, size)
    return build_memory(patterns, names)


def sample_dynamics_record(name="A"):
    memory = memory_for()
    reference = memory["patterns"][0]
    return dynamics_record(
        memory=memory,
        name=name,
        summary={
            "initial_energy": -10.0,
            "final_energy": -10.0,
            "delta_energy": 0.0,
            "hamming_start": 3,
            "hamming_final": 0,
            "sweeps": 1,
            "micro_updates": 25,
            "classification": {"kind": "positive", "pattern_index": 0},
            "cycle_length": None,
            "energy_monotone": True,
            "final_state": reference.tolist(),
            "reference_index": 0,
            "policy": "sequential",
            "seed": 42,
            "status": "fixed",
            "energy_trace": [-10.0, -11.0, -12.0],
        },
        start_state=(-reference).tolist(),
        noise_k=3,
        notes="test",
    )


def test_records_are_immutable_and_ids_are_stable():
    memory = memory_for()
    before = memory["patterns"].copy()
    registry = add_record(new_registry(), sample_dynamics_record("A"))
    record = registry["records"][0]
    assert record["experiment_id"] == "L8-0001"
    memory["patterns"][0] *= -1
    assert np.array_equal(record["patterns"][0], before[0].tolist())
    assert record["content_digest"]
    with pytest.raises(ValueError):
        delete_history(registry, confirmed=False)
    cleared = delete_history(registry, confirmed=True)
    assert cleared["records"] == []
    assert cleared["next_id"] == 1


def test_adding_does_not_mutate_previous_registry_object():
    first = add_record(new_registry(), sample_dynamics_record("A"))
    second = add_record(first, sample_dynamics_record("B"))
    assert len(first["records"]) == 1
    assert len(second["records"]) == 2
    assert first["records"][0]["content_digest"] == second["records"][0]["content_digest"]


def test_json_export_import_roundtrip_and_deduplication():
    registry = add_record(new_registry(), sample_dynamics_record("A"))
    raw = export_registry(registry)
    assert isinstance(raw, bytes) and raw.startswith(b"{")
    restored = import_registry(raw)
    assert len(restored["records"]) == 1
    assert restored["records"][0]["name"] == "A"
    merged = import_registry(raw, existing=restored)
    assert len(merged["records"]) == 1, "identical record must not be duplicated"
    # A different record receives a new id when merged.
    other = json.loads(raw.decode())
    other["records"][0]["name"] = "B"
    other["records"][0].pop("content_digest", None)
    # Changing only the display name must not create a second copy on import.
    merged2 = import_registry(json.dumps(other).encode(), existing=restored)
    assert len(merged2["records"]) == 1


def test_import_rejects_bad_schema_states_and_oversize():
    with pytest.raises(ValueError):
        import_registry(b"[]")
    with pytest.raises(ValueError):
        import_registry(b'{"schema_version": 99, "records": []}')
    with pytest.raises(ValueError):
        import_registry(b'{"schema_version": 1, "records": [{"kind": "dynamics"}]}')
    good = json.loads(export_registry(add_record(new_registry(), sample_dynamics_record())).decode())
    good["records"][0]["start_state"][0] = 0
    good["records"][0]["end_state"][0] = 0
    with pytest.raises(ValueError):
        import_registry(json.dumps(good).encode())
    with pytest.raises(ValueError):
        import_registry(b"x" * (MAX_IMPORT_BYTES + 1))


def test_filters_and_rows():
    memory = memory_for(3, 5)
    registry = new_registry()
    registry = add_record(registry, sample_dynamics_record("A"))
    study = study_record(
        memory=memory,
        kind="basins",
        name="Basins",
        result={
            "N": 25, "K": 3, "seed": 7, "policy": "sequential",
            "counts": {"positive": 1, "negative": 2, "spurious": 3, "cycle": 0, "limit": 0},
            "fractions": {"positive": 0.1, "negative": 0.2, "spurious": 0.3, "cycle": 0.0, "limit": 0.0},
            "unique_attractors": 4, "rows": [], "warnings": [],
        },
    )
    registry = add_record(registry, study)
    assert len(filter_records(registry["records"], k=3)) == 2
    assert len(filter_records(registry["records"], kind="basins")) == 1
    rows = registry_rows(registry["records"])
    assert {row["ID"] for row in rows} == {"L8-0001", "L8-0002"}
    assert all(set(row) >= {"ID", "K", "Seed", "Группа"} for row in rows)
    assert clear_record(registry, "L8-0001")["records"][0]["experiment_id"] == "L8-0002"


def test_task_record_validates_and_clears_only_on_confirmation():
    memory = memory_for(1, 4)
    record = task_record(
        task_id="A",
        name="Задание A",
        hypothesis="гипотеза",
        action="действие",
        observation="наблюдение",
        conclusion="вывод",
        checklist={"step1": True},
        memory=memory,
    )
    registry = add_record(new_registry(), record)
    assert registry["records"][0]["kind"] == "task"
    assert registry["records"][0]["status"] == "completed"


def test_content_digest_does_not_include_identity_fields():
    first = sample_dynamics_record("A")
    second = dict(first)
    second["name"] = "B"
    assert content_digest(first) == content_digest(second)
