"""Streamlit AppTest coverage for the Lab 08 section and navigation isolation."""
from __future__ import annotations

import io
import zipfile
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parents[1] / "app.py"
LAB8 = "ЛР8 · Ассоциативная память"


def _app():
    app = AppTest.from_file(str(APP), default_timeout=120).run()
    app.sidebar.radio[0].set_value(LAB8).run()
    return app


def _button(app, key):
    return next(button for button in app.button if button.key == key)


def _click(app, key):
    _button(app, key).click().run()
    assert not app.exception, list(app.exception)


def _radio(app, label, value):
    next(radio for radio in app.radio if radio.label == label).set_value(value).run()
    assert not app.exception, list(app.exception)


def _prepare_memory(app, *, size=4, k=1):
    _radio(app, "Размер сетки", size)
    _radio(app, "Сколько образов", k)
    _click(app, "lab08_build_memory")


def _to_screen_b(app):
    _click(app, "lab08_nav_next")


def test_home_and_lab08_are_isolated():
    app = AppTest.from_file(str(APP), default_timeout=120).run()
    assert any("Начать ЛР8" == button.label for button in app.button)
    app.sidebar.radio[0].set_value(LAB8).run()
    assert [title.value for title in app.title][0] == "ЛР8 · Ассоциативная память"
    assert any(text.value.startswith("1/3") for text in app.subheader)
    assert not any(text.value.startswith("2/3") for text in app.subheader)
    assert not any(text.value.startswith("3/3") for text in app.subheader)


def test_math_flow_and_metrics_are_real():
    app = _app()
    _prepare_memory(app, size=4, k=1)
    # Three real pixel clicks in the editor; each invalidates memory.
    for index in (0, 1, 2):
        _click(app, f"lab08_cell_{index}")
    _click(app, "lab08_build_memory")
    _to_screen_b(app)
    assert any(metric.label == "Энергия E" for metric in app.metric)
    _click(app, "lab08_sweep")
    _click(app, "lab08_run")
    assert not app.exception
    dynamics = app.session_state["lab08_dynamics"]
    assert dynamics["micro_updates"] > 0
    assert dynamics["sweeps"] >= 1
    assert len(dynamics["energies"]) == dynamics["micro_updates"] + 1
    assert dynamics["status"] in ("fixed", "cycle", "limit")
    assert any(metric.label == "Хемминг к эталону" for metric in app.metric)


def test_saved_experiments_survive_new_experiment_and_k_change():
    app = _app()
    _prepare_memory(app, size=4, k=1)
    _to_screen_b(app)
    _click(app, "lab08_run")
    _click(app, "lab08_save_experiment")
    records = app.session_state["lab08_registry"]["records"]
    assert len(records) == 1
    first_metrics = dict(records[0]["metrics"])
    _click(app, "lab08_new_experiment")
    _click(app, "lab08_nav_back")
    _radio(app, "Сколько образов", 3)
    _click(app, "lab08_build_memory")
    _to_screen_b(app)
    _click(app, "lab08_run")
    _click(app, "lab08_save_experiment")
    records = app.session_state["lab08_registry"]["records"]
    assert len(records) == 2
    assert records[0]["metrics"] == first_metrics
    assert {record["K"] for record in records} == {1, 3}


def test_editor_change_does_not_mutate_saved_snapshot():
    app = _app()
    _prepare_memory(app, size=4, k=1)
    _to_screen_b(app)
    _click(app, "lab08_run")
    _click(app, "lab08_save_experiment")
    saved = dict(app.session_state["lab08_registry"]["records"][0])
    saved_patterns = [list(row) for row in saved["patterns"]]
    _click(app, "lab08_nav_back")
    _click(app, "lab08_cell_0")
    _click(app, "lab08_build_memory")
    records = app.session_state["lab08_registry"]["records"]
    assert records[0]["patterns"] == saved_patterns
    assert records[0]["content_digest"] == saved["content_digest"]
    assert records[0]["pattern_library_hash"] == saved["pattern_library_hash"]


def test_k7_basins_are_monte_carlo_and_never_enumerate_2_49():
    app = _app()
    _prepare_memory(app, size=7, k=7)
    _to_screen_b(app)
    _click(app, "lab08_nav_next")
    assert any(text.value.startswith("3/3") for text in app.subheader)
    _radio(app, "Исследование", "Бассейны аттракторов")
    next(input_ for input_ in app.number_input if input_.label == "Проб").set_value(20).run()
    _click(app, "lab08_basin_run")
    assert not app.exception
    result = app.session_state["lab08_study"]["basins"]["result"]
    assert result["method"] == "monte_carlo"
    assert result["state_space"] == 2**49
    assert result["trials"] == 20
    assert not any("exhaustive" in str(text.value).lower() for text in app.markdown[-10:])


def test_zip_contains_documented_files_and_is_valid():
    app = _app()
    _prepare_memory(app, size=4, k=1)
    _to_screen_b(app)
    _click(app, "lab08_run")
    _click(app, "lab08_save_experiment")
    _click(app, "lab08_nav_next")
    _click(app, "lab08_build_zip")
    assert not app.exception
    payload = app.session_state["lab08_zip"]
    assert len(payload) > 1000
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        names = set(archive.namelist())
    for required in (
        "patterns.csv", "trajectories.csv", "basins.csv", "attractors.csv",
        "recall_vs_noise.csv", "robustness.csv", "correlations.csv",
        "experiments.json", "manifest.json", "README_ORANGE.md", "report.md",
    ):
        assert required in names
    assert any(name.startswith("plots/") for name in names)
    assert any(button.label == "Скачать ZIP" for button in app.get("download_button"))


def test_navigation_lab8_to_lab6_to_lab7_and_back_has_no_exceptions():
    app = _app()
    _prepare_memory(app, size=4, k=1)
    app.sidebar.radio[0].set_value("ЛР6 · Как обучается сеть").run()
    assert not app.exception
    app.sidebar.radio[0].set_value("ЛР7 · Как выбрать модель").run()
    assert not app.exception
    app.sidebar.radio[0].set_value(LAB8).run()
    assert not app.exception
    assert any(text.value.startswith("1/3") for text in app.subheader)
    assert "lab08_registry" in app.session_state


def test_noncanonical_warning_and_cycle_handling_in_task_d():
    app = _app()
    _prepare_memory(app, size=4, k=1)
    _to_screen_b(app)
    _click(app, "lab08_nav_next")
    _radio(app, "Исследование", "Робастность")
    next(b for b in app.button if b.key == "lab08_broken_run").click().run()
    assert not app.exception
    broken = app.session_state["lab08_broken_result"]
    assert broken["status"] in ("fixed", "cycle", "limit")
    captions = " ".join(caption.value for caption in app.caption)
    assert "не обещается" in captions or "не гарантируется" in captions
