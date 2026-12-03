"""Единственный рендерер раздела ЛР8: три изолированных экрана.

Никакой скрытой имитации: все сетки, энергии, траектории и таблицы строятся из
текущего состояния сессии.  Реестр экспериментов живёт отдельно от рабочего
прогона и не очищается при смене K, шума, размера сетки или навигации.
"""
from __future__ import annotations

import textwrap
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st

from .lab08_exports import (
    build_journal_markdown,
    build_report_markdown,
    build_zip,
)
from .lab08_hopfield import (
    DEFAULT_MAX_SWEEPS,
    add_bit_flip_noise,
    classify_fixed_point,
    energy,
    hamming,
    perturb_weights,
    run_sync,
    single_update,
    weight_diagnostics,
)
from .lab08_patterns import (
    GRID_SIZES,
    MAX_CUSTOM_PATTERNS,
    clear_pattern,
    invert_pattern,
    make_pattern_set,
    parse_custom_patterns,
    pattern_diagnostics,
    pattern_library_hash,
)
from .lab08_registry import (
    CLEAR_CONFIRMATION,
    KIND_LABELS,
    add_record,
    delete_history,
    dynamics_record,
    ensure_registry,
    export_registry,
    import_registry,
    registry_rows,
    study_record,
    task_record,
)
from .lab08_research import (
    DEFAULT_BASIN_TRIALS_UI,
    DEFAULT_RECALL_TRIALS_UI,
    DEFAULT_ROBUSTNESS_TRIALS_UI,
    DEFAULT_WEIGHT_NOISE_LEVELS,
    MAX_BASIN_TRIALS_UI,
    MAX_RECALL_TRIALS_UI,
    MAX_ROBUSTNESS_TRIALS_UI,
    basin_study,
    build_memory,
    compare_load_study,
    dynamics_comparison,
    recall_study,
    robustness_study,
)
from . import lab08_visuals as visuals

STEP_TITLES = ("Образы и сеть", "Восстановление и эксперименты", "Исследование свойств и отчёт")
STATUS_LABELS = {
    "running": "идёт процесс",
    "fixed": "неподвижная точка",
    "cycle": "цикл",
    "limit": "лимит шагов",
}
SOURCE_LABELS = {
    "positive": "позитив",
    "negative": "негатив",
    "random": "случайный образ",
    "noise": "шумовой вариант",
    "manual": "вручную",
}


# ---------------------------------------------------------------------------
# Session helpers
# ---------------------------------------------------------------------------
def _flash(message: str) -> None:
    st.session_state["lab08_flash"] = message


def _show_flash() -> None:
    message = st.session_state.pop("lab08_flash", None)
    if message:
        st.success(message)


def _registry() -> dict:
    store = ensure_registry(st.session_state.get("lab08_registry"))
    st.session_state["lab08_registry"] = store
    return store


def _store_registry(store: dict) -> None:
    st.session_state["lab08_registry"] = store


RUN_WIDGET_KEYS = (
    "lab08_noise_k", "lab08_noise_percent", "lab08_noise_seed", "lab08_noise_mode",
    "lab08_reference", "lab08_source", "lab08_frame", "lab08_autoplay",
    "lab08_manual_neuron", "lab08_neuron_number", "lab08_experiment_name",
    "lab08_experiment_notes", "lab08_compare_noise", "lab08_compare_trials",
    "lab08_compare_seed", "lab08_dyn_noise", "lab08_dyn_seed", "lab08_basin_trials",
    "lab08_basin_seed", "lab08_basin_exhaustive", "lab08_recall_trials",
    "lab08_recall_seed", "lab08_recall_one_k", "lab08_recall_range",
    "lab08_robust_trials", "lab08_robust_input_k", "lab08_robust_seed",
    "lab08_robust_levels", "lab08_broken_level", "lab08_broken_symmetry",
    "lab08_broken_diagonal", "lab08_load_trials", "lab08_load_seed",
    "lab08_load_input_k", "lab08_study_section",
)


def _reset_run_widgets() -> None:
    """Forget run-specific widget values after N or the memory changed."""
    for key in RUN_WIDGET_KEYS:
        st.session_state.pop(key, None)


def _invalidate_memory() -> None:
    """Current editor changed: the working network is stale, history is not."""
    for key in ("lab08_memory", "lab08_dynamics", "lab08_study", "lab08_compare", "lab08_sync"):
        st.session_state.pop(key, None)


def _load_demo(size: int, k: int) -> None:
    names, patterns = make_pattern_set(int(k), int(size))
    st.session_state["lab08_patterns"] = [pattern.copy() for pattern in patterns]
    st.session_state["lab08_names"] = list(names)
    st.session_state["lab08_working_size"] = int(size)
    st.session_state["lab08_working_k"] = int(k)
    st.session_state["lab08_edit_index"] = 0
    st.session_state["lab08_custom"] = False
    _reset_run_widgets()
    for index in range(MAX_CUSTOM_PATTERNS):
        st.session_state.pop(f"lab08_name_{index}", None)
    _invalidate_memory()


def _on_setup_change() -> None:
    size = int(st.session_state.get("lab08_size", 7))
    k = int(st.session_state.get("lab08_k", 3))
    _load_demo(size, k)


def _init_state() -> None:
    if "lab08_step" not in st.session_state:
        st.session_state["lab08_step"] = 1
    size = int(st.session_state.get("lab08_size", 7))
    k = int(st.session_state.get("lab08_k", 3))
    if "lab08_patterns" not in st.session_state or not st.session_state.get("lab08_patterns"):
        _load_demo(size, k)
    elif (
        int(st.session_state.get("lab08_working_size", -1)) != size
        or int(st.session_state.get("lab08_working_k", -1)) != k
    ):
        _load_demo(size, k)
    _registry()
    st.session_state.setdefault("lab08_tasks", {})


def _working_patterns() -> np.ndarray:
    patterns = st.session_state.get("lab08_patterns") or []
    return np.asarray(patterns, dtype=np.int8)


def _working_names() -> list[str]:
    names = st.session_state.get("lab08_names") or []
    k = len(st.session_state.get("lab08_patterns") or [])
    if len(names) != k:
        return [f"Образ {index + 1}" for index in range(k)]
    return list(names)


def _current_memory() -> dict | None:
    memory = st.session_state.get("lab08_memory")
    if not memory:
        return None
    try:
        patterns = _working_patterns()
        if patterns.ndim != 2:
            return None
        if patterns.shape != (int(memory["K"]), int(memory["N"])):
            return None
        if pattern_library_hash(patterns) != memory.get("pattern_hash"):
            return None
    except (ValueError, KeyError, TypeError):
        return None
    return memory


def _memory_status(memory: dict | None) -> str:
    if memory is None:
        return "Память ещё не сформирована или образы изменены после формирования."
    return (
        f"Память актуальна: N={memory['N']}, K={memory['K']}, "
        f"fingerprint {memory['pattern_hash'][:12]}…"
    )


# ---------------------------------------------------------------------------
# Clickable grids (real Streamlit buttons, not a text NumPy editor)
# ---------------------------------------------------------------------------
def _clickable_pattern_grid(values: np.ndarray, size: int) -> None:
    for row in range(size):
        columns = st.columns(size)
        for column in range(size):
            index = row * size + column
            label = "🟦" if int(values[index]) > 0 else "⬜"
            with columns[column]:
                st.button(
                    label,
                    key=f"lab08_cell_{index}",
                    on_click=_toggle_pattern_pixel,
                    args=(index,),
                    help=f"Пиксель {index + 1}: {int(values[index]):+d}. Нажмите, чтобы перевернуть.",
                    use_container_width=True,
                )


def _toggle_pattern_pixel(index: int) -> None:
    arrays = st.session_state.get("lab08_patterns") or []
    edit = int(st.session_state.get("lab08_edit_index", 0))
    if not (0 <= edit < len(arrays)):
        return
    arrays[edit][int(index)] = -arrays[edit][int(index)]
    st.session_state["lab08_patterns"] = arrays
    st.session_state["lab08_custom"] = True
    _invalidate_memory()


def _clickable_start_grid(values: np.ndarray, size: int) -> None:
    for row in range(size):
        columns = st.columns(size)
        for column in range(size):
            index = row * size + column
            label = "🟦" if int(values[index]) > 0 else "⬜"
            with columns[column]:
                st.button(
                    label,
                    key=f"lab08_start_cell_{index}",
                    on_click=_toggle_start_pixel,
                    args=(index,),
                    help=f"Входной пиксель {index + 1}: {int(values[index]):+d}",
                    use_container_width=True,
                )


def _toggle_start_pixel(index: int) -> None:
    dynamics = st.session_state.get("lab08_dynamics")
    memory = _current_memory()
    if not dynamics or memory is None:
        return
    dynamics["initial_state"][int(index)] = -dynamics["initial_state"][int(index)]
    dynamics["source"] = "manual"
    dynamics["source_label"] = "вручную"
    _reset_to_input(dynamics, memory)


# ---------------------------------------------------------------------------
# Dynamics helpers
# ---------------------------------------------------------------------------
def _new_dynamics(
    memory: dict,
    *,
    reference_index: int,
    source: str = "noise",
    noise_k: int = 5,
    seed: int = 42,
    start_state: Any | None = None,
) -> dict:
    patterns = memory["patterns"]
    reference = patterns[int(reference_index)]
    if start_state is not None:
        state = np.asarray(start_state, dtype=np.int8).copy()
    elif source == "positive":
        state = reference.copy()
    elif source == "negative":
        state = -reference
    elif source == "random":
        state = np.random.default_rng(int(seed)).choice(np.asarray([-1, 1], dtype=np.int8), size=memory["N"])
    elif source == "manual":
        state = reference.copy()
    else:
        state, _ = add_bit_flip_noise(reference, int(noise_k), seed=int(seed))
        source = "noise"
    dynamics = {
        "reference_index": int(reference_index),
        "reference_state": reference.copy(),
        "initial_state": state.copy(),
        "current_state": state.copy(),
        "trace": [state.copy()],
        "energies": [energy(state, memory["W"])],
        "hamming": [hamming(state, reference)],
        "changed": [-1],
        "micro_updates": 0,
        "sweeps": 0,
        "changes_in_sweep": 0,
        "status": "running",
        "cycle_length": None,
        "seen": {(0, state.tobytes()): 0},
        "policy": "sequential",
        "seed": int(seed),
        "noise_k": int(noise_k),
        "source": source,
        "source_label": SOURCE_LABELS.get(source, source),
        "memory_hash": memory["pattern_hash"],
    }
    return dynamics


def _reset_to_input(dynamics: dict, memory: dict) -> None:
    state = dynamics["initial_state"].copy()
    dynamics["current_state"] = state
    dynamics["trace"] = [state.copy()]
    dynamics["energies"] = [energy(state, memory["W"])]
    dynamics["hamming"] = [hamming(state, dynamics["reference_state"])]
    dynamics["changed"] = [-1]
    dynamics["micro_updates"] = 0
    dynamics["sweeps"] = 0
    dynamics["changes_in_sweep"] = 0
    dynamics["status"] = "running"
    dynamics["cycle_length"] = None
    dynamics["seen"] = {(0, state.tobytes()): 0}


def _ensure_dynamics(memory: dict) -> dict:
    dynamics = st.session_state.get("lab08_dynamics")
    if not dynamics or dynamics.get("memory_hash") != memory["pattern_hash"]:
        dynamics = _new_dynamics(memory, reference_index=0, source="noise", noise_k=5, seed=42)
        st.session_state["lab08_dynamics"] = dynamics
    return dynamics


def _append_state(dynamics: dict, memory: dict, state: np.ndarray, changed: bool, neuron: int) -> None:
    dynamics["current_state"] = state
    dynamics["trace"].append(state.copy())
    dynamics["energies"].append(energy(state, memory["W"]))
    dynamics["hamming"].append(hamming(state, dynamics["reference_state"]))
    dynamics["changed"].append(int(neuron) if changed else -1)


def _apply_micro(dynamics: dict, memory: dict, neuron: int | None = None) -> None:
    if dynamics["status"] != "running":
        return
    n = int(memory["N"])
    if neuron is None:
        from .lab08_hopfield import make_order

        order = make_order(n, dynamics["policy"], dynamics["seed"])
        neuron = int(order[int(dynamics["micro_updates"]) % n])
    new_state, changed, _field = single_update(dynamics["current_state"], memory["W"], int(neuron))
    dynamics["micro_updates"] += 1
    if changed:
        dynamics["changes_in_sweep"] += 1
    _append_state(dynamics, memory, new_state, changed, int(neuron))
    phase = dynamics["micro_updates"] % n
    sweep_changes = dynamics["changes_in_sweep"]
    if phase == 0:
        dynamics["sweeps"] += 1
        if sweep_changes == 0:
            dynamics["status"] = "fixed"
        dynamics["changes_in_sweep"] = 0
    if dynamics["status"] == "running" and sweep_changes > 0:
        key = (phase, new_state.tobytes())
        first = dynamics["seen"].get(key)
        if first is not None:
            dynamics["status"] = "cycle"
            dynamics["cycle_length"] = int(dynamics["micro_updates"] - first)
        else:
            dynamics["seen"][key] = int(dynamics["micro_updates"])
    if dynamics["status"] == "running" and dynamics["sweeps"] >= DEFAULT_MAX_SWEEPS:
        dynamics["status"] = "limit"


def _apply_sweep(dynamics: dict, memory: dict) -> None:
    for _ in range(int(memory["N"])):
        if dynamics["status"] != "running":
            break
        _apply_micro(dynamics, memory)


def _run_to_stable(dynamics: dict, memory: dict) -> None:
    guard = 0
    while dynamics["status"] == "running" and dynamics["sweeps"] < DEFAULT_MAX_SWEEPS and guard < DEFAULT_MAX_SWEEPS:
        _apply_sweep(dynamics, memory)
        guard += 1
    if dynamics["status"] == "running":
        dynamics["status"] = "limit"


def _classification(dynamics: dict, memory: dict) -> dict:
    if dynamics["status"] == "fixed":
        return classify_fixed_point(dynamics["current_state"], memory["patterns"])
    if dynamics["status"] == "cycle":
        return {"kind": "cycle", "cycle_length": dynamics.get("cycle_length"),
                "note": "Состояние повторяется; это цикл, а не неподвижный аттрактор."}
    if dynamics["status"] == "limit":
        return {"kind": "limit", "note": "Достигнут лимит обходов; устойчивость не подтверждена."}
    return {"kind": "running", "note": "Процесс ещё идёт."}


def _outcome_text(classification: dict, memory: dict) -> str:
    kind = classification.get("kind")
    names = memory.get("names") or []
    index = classification.get("pattern_index")
    if kind == "positive" and index is not None and index < len(names):
        return f"Совпал с **позитивом** эталона «{names[index]}»."
    if kind == "negative" and index is not None and index < len(names):
        return f"Совпал с **негативом** эталона «{names[index]}»."
    if kind == "spurious":
        nearest = classification.get("nearest") or {}
        distance = nearest.get("distance")
        return (
            "Иной неподвижный аттрактор — **ложная память**. "
            + (f"Ближайший эталон отличается на {distance} пикселей." if distance is not None else "")
        )
    if kind == "cycle":
        length = classification.get("cycle_length")
        return f"**Цикл** длины {length}; это не устойчивый аттрактор."
    if kind == "limit":
        return "**Лимит шагов**: сеть не пришла к неподвижной точке за отведённое время."
    return "Процесс ещё идёт: запустите обходы или восстановление до устойчивости."


# ---------------------------------------------------------------------------
# Screen A
# ---------------------------------------------------------------------------
def _screen_a() -> None:
    st.subheader("1/3 · Образы и сеть")
    st.caption(
        "Сеть Хопфилда хранит образы в матрице связей и пытается восстановить полный образ "
        "по искажённому. Сначала выберите эталоны и сформируйте память по правилу Хебба."
    )
    st.info("Сейчас сделайте: выберите готовый набор или нарисуйте образы, затем нажмите «Сформировать память».")

    columns = st.columns([1, 1, 1])
    with columns[0]:
        st.radio(
            "Размер сетки",
            GRID_SIZES,
            index=GRID_SIZES.index(int(st.session_state.get("lab08_size", 7))) if int(st.session_state.get("lab08_size", 7)) in GRID_SIZES else 2,
            format_func=lambda value: f"{value}×{value} · N={value * value}",
            horizontal=True,
            key="lab08_size",
            on_change=_on_setup_change,
        )
    with columns[1]:
        st.radio(
            "Сколько образов",
            [1, 3, 7],
            index=[1, 3, 7].index(int(st.session_state.get("lab08_k", 3))) if int(st.session_state.get("lab08_k", 3)) in (1, 3, 7) else 1,
            format_func=lambda value: f"K={value}",
            horizontal=True,
            key="lab08_k",
            on_change=_on_setup_change,
        )
    with columns[2]:
        size = int(st.session_state.get("lab08_size", 7))
        k = int(st.session_state.get("lab08_k", 3))
        st.metric("Сеть", f"N={size * size}", f"K={k}")
        st.caption("Размер фиксирован для всего исследования.")

    names = _working_names()
    patterns = _working_patterns()
    st.markdown("#### Эталоны")
    st.caption("Синий ≈ +1, светлый ≈ −1. Наведите курсор на клетку, чтобы увидеть точное значение.")
    chunks = [patterns[index:index + 4] for index in range(0, len(patterns), 4)] if len(patterns) else []
    for chunk_index, chunk in enumerate(chunks):
        grid_columns = st.columns(len(chunk))
        for offset, (column, pattern) in enumerate(zip(grid_columns, chunk)):
            absolute = chunk_index * 4 + offset
            with column:
                st.plotly_chart(
                    visuals.grid_figure(pattern, size, title=names[absolute], show_values=size <= 7),
                    use_container_width=True,
                )

    with st.expander("Редактор образов: клики, очистка, инверсия, клонирование", expanded=False):
        edit_columns = st.columns([1, 2])
        with edit_columns[0]:
            edit_index = st.selectbox(
                "Какой образ редактируем",
                list(range(len(patterns))),
                format_func=lambda index: names[index] if index < len(names) else f"Образ {index + 1}",
                key="lab08_edit_index",
            )
            st.text_input(
                "Название образа",
                value=names[edit_index] if edit_index < len(names) else "",
                key=f"lab08_name_{edit_index}",
            )
        with edit_columns[1]:
            _clickable_pattern_grid(patterns[edit_index], size)
        action_columns = st.columns(4)
        with action_columns[0]:
            if st.button("Очистить", key="lab08_clear_pattern"):
                st.session_state["lab08_patterns"][edit_index] = clear_pattern(size * size, -1)
                st.session_state["lab08_custom"] = True
                _invalidate_memory()
                st.rerun()
        with action_columns[1]:
            if st.button("Инвертировать", key="lab08_invert_pattern"):
                st.session_state["lab08_patterns"][edit_index] = invert_pattern(patterns[edit_index])
                st.session_state["lab08_custom"] = True
                _invalidate_memory()
                st.rerun()
        with action_columns[2]:
            if st.button("Клонировать эталон", key="lab08_clone_pattern"):
                st.session_state["lab08_patterns"][edit_index] = patterns[0].copy()
                st.session_state["lab08_custom"] = True
                _invalidate_memory()
                st.rerun()
        with action_columns[3]:
            if st.button("Сбросить к демо-набору", key="lab08_reset_demo"):
                _load_demo(size, k)
                st.rerun()
        st.caption("Каждый клик по клетке переворачивает один пиксель; память после этого нужно сформировать заново.")
        uploaded = st.file_uploader(
            "Загрузить свои образы (CSV/TSV/TXT/JSON, до 1 МБ, K=1/3/7, тот же N)",
            type=["csv", "tsv", "txt", "json"],
            key="lab08_upload_patterns",
        )
        if uploaded is not None and st.button("Применить загруженные образы", key="lab08_apply_upload"):
            try:
                uploaded_names, uploaded_patterns = parse_custom_patterns(uploaded.name, uploaded.getvalue())
                if uploaded_patterns.shape != (k, size * size):
                    raise ValueError(
                        f"Ожидалось K={k}, N={size * size}; получено K={uploaded_patterns.shape[0]}, "
                        f"N={uploaded_patterns.shape[1]}"
                    )
            except ValueError as exc:
                st.error(f"Файл не принят: {exc}")
            else:
                st.session_state["lab08_patterns"] = [row.copy() for row in uploaded_patterns]
                st.session_state["lab08_names"] = uploaded_names
                st.session_state["lab08_custom"] = True
                _invalidate_memory()
                st.rerun()

    # Sync edited names back into session state (patterns themselves are edited
    # by button callbacks).
    names = []
    for index in range(len(st.session_state["lab08_patterns"])):
        names.append(st.session_state.get(f"lab08_name_{index}", f"Образ {index + 1}"))
    st.session_state["lab08_names"] = names
    existing_memory = st.session_state.get("lab08_memory")
    if existing_memory and len(existing_memory.get("names", [])) == len(names):
        existing_memory["names"] = names

    try:
        diagnostics = pattern_diagnostics(_working_patterns(), names)
    except ValueError as exc:
        st.error(f"Образы некорректны: {exc}")
        diagnostics = None
    if diagnostics:
        if diagnostics["warnings"]:
            for warning in diagnostics["warnings"]:
                st.warning(warning)
        summary_columns = st.columns(4)
        summary_columns[0].metric("N", diagnostics["N"])
        summary_columns[1].metric("K", diagnostics["K"])
        summary_columns[2].metric("Уникальных воспоминаний", diagnostics["unique_memories"])
        max_pair = diagnostics.get("max_abs_pair")
        summary_columns[3].metric(
            "Макс. |corr|",
            f"{max_pair['correlation']:+.2f}" if max_pair else "—",
        )
        with st.expander("Корреляции и проверка пар"):
            st.plotly_chart(
                visuals.correlation_heatmap(diagnostics["correlations"], diagnostics["names"]),
                use_container_width=True,
            )
            st.caption(
                "Хранение ξ и −ξ не создаёт независимых воспоминаний в стандартной сети. "
                "Дубликаты также не добавляют новой информации, хотя формально увеличивают K."
            )
            st.dataframe(pd.DataFrame(diagnostics["duplicate_pairs"] + diagnostics["antipodal_pairs"]),
                         hide_index=True, use_container_width=True)

    memory = _current_memory()
    st.markdown("#### Матрица связей")
    st.caption("W = (1/N) Σ ξξᵀ, затем diag(W)=0. Это правило Хебба, а не backpropagation.")
    if st.button("Сформировать память", type="primary", key="lab08_build_memory"):
        try:
            new_memory = build_memory(_working_patterns(), _working_names())
        except ValueError as exc:
            st.error(f"Не удалось построить память: {exc}")
        else:
            st.session_state["lab08_memory"] = new_memory
            st.session_state.pop("lab08_dynamics", None)
            st.session_state.pop("lab08_study", None)
            _reset_run_widgets()
            _flash("Память сформирована по правилу Хебба. Можно переходить к восстановлению.")
            st.rerun()
    memory = _current_memory()
    st.caption(_memory_status(memory))
    if memory:
        metric_columns = st.columns(4)
        metric_columns[0].metric("N", memory["N"])
        metric_columns[1].metric("K", memory["K"])
        metric_columns[2].metric("Симметрия W", "да" if memory["weight_diagnostics"]["symmetric"] else "нет")
        metric_columns[3].metric("Макс. |diag|", f"{memory['weight_diagnostics']['max_abs_diagonal']:.2e}")
        with st.expander("Показать W и технические параметры"):
            st.plotly_chart(visuals.weight_heatmap(memory["W"]), use_container_width=True)
            st.json({
                "N": memory["N"],
                "K": memory["K"],
                "pattern_hash": memory["pattern_hash"],
                "heb_rule": "W = (1/N) * sum_mu xi_mu xi_mu^T; diag(W)=0",
                "theta": 0.0,
                "bias": False,
                "weight_diagnostics": memory["weight_diagnostics"],
                "unique_memories": memory["unique_memories"],
            })
            st.caption("Порог θ=0, bias отсутствует. При наличии варианта преподавателя загрузите его через CSV/JSON.")


# ---------------------------------------------------------------------------
# Screen B
# ---------------------------------------------------------------------------
def _screen_b() -> None:
    st.subheader("2/3 · Восстановление и эксперименты")
    memory = _current_memory()
    if memory is None:
        st.warning("Сначала сформируйте память на этапе 1. История сохранённых экспериментов не потеряна.")
        if st.button("Вернуться к образам", key="lab08_b_to_a"):
            st.session_state["lab08_step"] = 1
            st.rerun()
        return
    dynamics = _ensure_dynamics(memory)
    if int(dynamics.get("reference_index", 0)) >= memory["K"]:
        dynamics = _new_dynamics(memory, reference_index=0, source="noise", noise_k=5, seed=42)
        st.session_state["lab08_dynamics"] = dynamics

    st.info("Сейчас сделайте: измените 5 клеток, затем запустите восстановление и объясните изменение энергии.")

    left, right = st.columns([1, 2])
    with left:
        reference_index = st.selectbox(
            "Эталон",
            list(range(memory["K"])),
            index=int(dynamics["reference_index"]),
            format_func=lambda index: memory["names"][index],
            key="lab08_reference",
        )
        if int(reference_index) != int(dynamics["reference_index"]):
            st.session_state["lab08_dynamics"] = _new_dynamics(
                memory, reference_index=int(reference_index), source="noise",
                noise_k=int(dynamics.get("noise_k", 5)), seed=int(dynamics.get("seed", 42)),
            )
            st.rerun()
        source_options = ["noise", "positive", "negative", "random", "manual"]
        source = st.radio(
            "Источник стартового состояния",
            source_options,
            index=source_options.index(dynamics.get("source", "noise")) if dynamics.get("source") in source_options else 0,
            format_func=lambda value: {
                "noise": "Шумовой вариант",
                "positive": "Позитив",
                "negative": "Негатив",
                "random": "Случайный образ",
                "manual": "Вручную (клики по клеткам)",
            }[value],
            key="lab08_source",
        )
        noise_mode = st.radio("Задать шум", ["k бит", "процент"], horizontal=True, key="lab08_noise_mode")
        if noise_mode == "k бит":
            noise_k = int(st.number_input(
                "Сколько бит перевернуть, k",
                0, int(memory["N"]), int(min(dynamics.get("noise_k", 5), memory["N"])),
                key="lab08_noise_k",
            ))
            actual_k = noise_k
        else:
            percent = float(st.slider(
                "Процент перевёрнутых бит",
                0.0, 100.0, float(round(100 * min(dynamics.get("noise_k", 5), memory["N"]) / memory["N"], 1)),
                step=1.0, key="lab08_noise_percent",
            ))
            actual_k = int(round(percent * memory["N"] / 100.0))
        seed = int(st.number_input("Seed генератора", 0, 999999, int(dynamics.get("seed", 42)), key="lab08_noise_seed"))
        st.caption(f"Фактически: k={actual_k} из {memory['N']} ({100.0 * actual_k / memory['N']:.1f}%). Seed={seed}.")
        if st.button("Сгенерировать вход", key="lab08_generate_start"):
            st.session_state["lab08_dynamics"] = _new_dynamics(
                memory, reference_index=int(reference_index), source=source,
                noise_k=actual_k, seed=seed,
            )
            st.rerun()
        st.caption(f"Текущий вход: {dynamics.get('source_label', '—')}.")

    with right:
        st.markdown("#### Три состояния")
        display_vertical = st.toggle("Вертикальная раскладка сеток", value=False, key="lab08_vertical")
        reference_state = dynamics["reference_state"]
        initial_state = dynamics["initial_state"]
        current_state = dynamics["current_state"]
        noise_indices = np.where(initial_state != reference_state)[0].tolist()
        current_diff = np.where(current_state != reference_state)[0].tolist()
        states = [
            (reference_state, "Эталон"),
            (initial_state, f"Вход с шумом · k={hamming(initial_state, reference_state)}"),
            (current_state, "Текущее состояние"),
        ]
        if display_vertical:
            for state, title in states:
                st.plotly_chart(visuals.grid_figure(state, memory["N"] and int(round(memory["N"] ** 0.5)),
                                                   title=title, show_values=memory["N"] <= 49), use_container_width=True)
        else:
            columns = st.columns(3)
            for column, (state, title) in zip(columns, states):
                with column:
                    highlights = noise_indices if "шум" in title else (current_diff if "Текущее" in title else [])
                    st.plotly_chart(
                        visuals.grid_figure(
                            state, int(round(memory["N"] ** 0.5)), title=title,
                            outline=highlights, outline_color=visuals.OUTLINE_CHANGED,
                            show_values=memory["N"] <= 49,
                        ),
                        use_container_width=True,
                    )
        if source == "manual":
            with st.expander("Редактировать входной образ кликами", expanded=True):
                st.caption("Каждый клик меняет один пиксель входа и сбрасывает текущий прогон к новому входу.")
                _clickable_start_grid(dynamics["initial_state"], int(round(memory["N"] ** 0.5)))

    st.markdown("#### Динамика")
    status = dynamics["status"]
    final = status != "running"
    control_columns = st.columns(4)
    with control_columns[0]:
        if st.button("Один опрос нейрона", disabled=final, key="lab08_micro"):
            _apply_micro(dynamics, memory)
    with control_columns[1]:
        if st.button("Один полный проход N нейронов", disabled=final, key="lab08_sweep"):
            _apply_sweep(dynamics, memory)
    with control_columns[2]:
        if st.button("Восстановить до устойчивости", disabled=final, key="lab08_run"):
            _run_to_stable(dynamics, memory)
    with control_columns[3]:
        if st.button("Сбросить к входу", key="lab08_reset_run"):
            _reset_to_input(dynamics, memory)
    with st.expander("Ручной выбор нейрона и безопасное автовоспроизведение"):
        manual = st.toggle("Выбрать нейрон вручную", value=False, key="lab08_manual_neuron")
        manual_neuron = None
        if manual:
            manual_neuron = int(st.number_input("Номер нейрона", 1, int(memory["N"]), 1, key="lab08_neuron_number")) - 1
            if st.button("Опросить выбранный нейрон", disabled=final, key="lab08_micro_manual"):
                _apply_micro(dynamics, memory, neuron=manual_neuron)
        autoplay = st.toggle("Автовоспроизведение по одному обходу", value=False, key="lab08_autoplay")
        if autoplay and not final:
            _apply_sweep(dynamics, memory)
            if dynamics["status"] == "running":
                st.rerun()

    status = dynamics["status"]
    classification = _classification(dynamics, memory)
    current_energy = dynamics["energies"][-1]
    previous_energy = dynamics["energies"][-2] if len(dynamics["energies"]) > 1 else current_energy
    metric_columns = st.columns(6)
    metric_columns[0].metric("Энергия E", f"{current_energy:.4f}")
    metric_columns[1].metric("ΔE (последний опрос)", f"{current_energy - previous_energy:+.4f}")
    metric_columns[2].metric("Опросы", dynamics["micro_updates"])
    metric_columns[3].metric("Обходы", dynamics["sweeps"])
    metric_columns[4].metric("Хемминг к эталону", dynamics["hamming"][-1])
    metric_columns[5].metric("Статус", STATUS_LABELS.get(status, status))
    st.markdown(f"**Итог:** {_outcome_text(classification, memory)}")
    if dynamics["energies"]:
        diffs = np.diff(np.asarray(dynamics["energies"], dtype=float))
        if np.all(diffs <= 1e-9):
            st.caption("Для симметричной W с нулевой диагональю энергия не возрастает при асинхронных обновлениях.")
        else:
            st.warning("В текущей траектории энергия возрастала. Для стандартной async-модели это невозможно; проверьте матрицу W.")

    chart_columns = st.columns([2, 1])
    with chart_columns[0]:
        st.plotly_chart(
            visuals.energy_figure(dynamics["energies"], current_index=len(dynamics["energies"]) - 1),
            use_container_width=True,
        )
    with chart_columns[1]:
        st.plotly_chart(visuals.frame_strip_figure(dynamics["trace"], int(round(memory["N"] ** 0.5))),
                        use_container_width=True)
    max_frame = len(dynamics["trace"]) - 1
    stored_frame = int(st.session_state.get("lab08_frame", max_frame))
    if stored_frame > max_frame:
        st.session_state["lab08_frame"] = max_frame
    if max_frame > 0:
        frame = st.slider("Кадр состояния", 0, max_frame, min(stored_frame, max_frame), key="lab08_frame")
    else:
        frame = 0
        st.caption("Пока записан только входной кадр. Сделайте опрос — появится лента кадров.")
    frame_energy = dynamics["energies"][frame]
    frame_hamming = dynamics["hamming"][frame]
    selected_columns = st.columns([1, 2])
    with selected_columns[0]:
        st.plotly_chart(
            visuals.grid_figure(dynamics["trace"][frame], int(round(memory["N"] ** 0.5)),
                                title=f"Кадр {frame}", show_values=memory["N"] <= 49),
            use_container_width=True,
        )
    with selected_columns[1]:
        st.caption(f"Кадр {frame}: E={frame_energy:.4f}, Хемминг к эталону={frame_hamming}.")
        st.caption("Ползунок переключает записанные кадры. Текущее состояние остаётся последним кадром.")

    with st.expander("Синхронный режим (сравнительная демонстрация)"):
        st.caption("Все нейроны используют одно и то же старое состояние. Энергия не обязана убывать; возможны циклы.")
        if st.button("Запустить синхронный прогон от входа", key="lab08_sync_run"):
            result = run_sync(
                memory["W"], dynamics["initial_state"], patterns=memory["patterns"],
                target=dynamics["reference_state"], max_sweeps=30, record_states=False,
            )
            st.session_state["lab08_sync"] = result.to_dict()
        sync_result = st.session_state.get("lab08_sync")
        if sync_result:
            st.write(
                f"Статус: **{STATUS_LABELS.get(sync_result['status'], sync_result['status'])}**; "
                f"тактов: {sync_result['sweeps']}; длина цикла: {sync_result.get('cycle_length') or '—'}."
            )
            st.plotly_chart(visuals.energy_figure(sync_result["energy_trace"]), use_container_width=True)

    st.markdown("#### Сохранить текущий эксперимент")
    save_columns = st.columns([2, 2, 1])
    with save_columns[0]:
        experiment_name = st.text_input(
            "Название", value=f"Эксперимент {len(_registry()['records']) + 1}", key="lab08_experiment_name"
        )
    with save_columns[1]:
        experiment_notes = st.text_input("Заметка (необязательно)", key="lab08_experiment_notes")
    with save_columns[2]:
        st.write("")
        st.write("")
        if st.button("Сохранить эксперимент", type="primary", key="lab08_save_experiment"):
            summary = {
                "initial_energy": dynamics["energies"][0],
                "final_energy": dynamics["energies"][-1],
                "delta_energy": dynamics["energies"][-1] - dynamics["energies"][0],
                "hamming_start": dynamics["hamming"][0],
                "hamming_final": dynamics["hamming"][-1],
                "sweeps": dynamics["sweeps"],
                "micro_updates": dynamics["micro_updates"],
                "classification": classification,
                "cycle_length": dynamics.get("cycle_length"),
                "energy_monotone": bool(np.all(np.diff(np.asarray(dynamics["energies"], dtype=float)) <= 1e-9)),
                "final_state": dynamics["current_state"].astype(int).tolist(),
                "reference_index": dynamics["reference_index"],
                "policy": dynamics["policy"],
                "seed": dynamics["seed"],
                "status": dynamics["status"],
                "energy_trace": [float(value) for value in dynamics["energies"]],
            }
            try:
                record = dynamics_record(
                    memory=memory, name=experiment_name.strip() or "Эксперимент",
                    summary=summary, start_state=dynamics["initial_state"],
                    noise_k=dynamics["noise_k"], notes=experiment_notes,
                    extra={
                        "hamming_trace": [int(value) for value in dynamics["hamming"]],
                        "changed_neurons": [int(value) for value in dynamics["changed"]],
                    },
                )
                _store_registry(add_record(_registry(), record))
            except ValueError as exc:
                st.error(f"Сохранение отклонено: {exc}")
            else:
                _flash("Эксперимент сохранён. Смена K, шума или экрана его не удалит.")
                st.rerun()

    _history_panel()
    _compare_load_panel(memory)

    st.markdown("#### Новый эксперимент")
    st.caption("Сбрасывает только текущий рабочий прогон. Эталоны и история сохранений остаются.")
    if st.button("Новый эксперимент (очистить текущий прогон)", key="lab08_new_experiment"):
        st.session_state.pop("lab08_dynamics", None)
        st.session_state.pop("lab08_sync", None)
        st.session_state.pop("lab08_frame", None)
        st.rerun()


# ---------------------------------------------------------------------------
# History panel (shared by screens B and C)
# ---------------------------------------------------------------------------
def _history_panel() -> None:
    registry = _registry()
    records = registry["records"]
    st.markdown("#### Сохранённые эксперименты")
    st.caption("История живёт в текущей сессии; для переноса скачайте JSON или ZIP на экране 3/3.")
    if not records:
        st.info("Сохранённых экспериментов пока нет. Сохраните первый прогон — он появится здесь.")
        return
    filters = st.columns(3)
    with filters[0]:
        k_filter = st.multiselect("Фильтр K", [1, 3, 7], default=[], key="lab08_filter_k")
    with filters[1]:
        kind_filter = st.multiselect(
            "Тип эксперимента", list(KIND_LABELS), format_func=KIND_LABELS.get, default=[],
            key="lab08_filter_kind",
        )
    with filters[2]:
        seed_filter = st.number_input("Фильтр seed (0 = все)", 0, 999999, 0, key="lab08_filter_seed")
    filtered = records
    if k_filter:
        filtered = [record for record in filtered if int(record.get("K", -1)) in k_filter]
    if kind_filter:
        filtered = [record for record in filtered if record.get("kind") in kind_filter]
    if int(seed_filter) != 0:
        filtered = [record for record in filtered if int(record.get("seed", -1)) == int(seed_filter)]
    frame = pd.DataFrame(registry_rows(filtered))
    st.dataframe(frame, hide_index=True, use_container_width=True)
    groups = {record.get("group_key") for record in filtered}
    if len(groups) > 1:
        st.warning(
            "В выборке несколько групп N/K/fingerprint. Их нельзя автоматически считать одинаковыми условиями; "
            "сравнивайте только записи одной группы."
        )
    compare_ids = st.multiselect(
        "Сравнить выбранные записи", [record.get("experiment_id") for record in filtered],
        default=[record.get("experiment_id") for record in filtered[:2]], key="lab08_compare_ids",
    )
    if len(compare_ids) >= 2:
        rows = []
        for record in filtered:
            if record.get("experiment_id") in compare_ids:
                metrics = record.get("metrics") or {}
                rows.append({
                    "ID": record.get("experiment_id"),
                    "Название": record.get("name"),
                    "K": record.get("K"),
                    "N": record.get("N"),
                    "Итог": (record.get("classification") or {}).get("kind", metrics.get("outcome")),
                    "E нач.": metrics.get("initial_energy", metrics.get("summary", {}).get("initial_energy")),
                    "E кон.": metrics.get("final_energy"),
                    "Хемминг": metrics.get("hamming_final"),
                    "Статус": record.get("status"),
                })
        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    with st.expander("История: импорт, экспорт, явная очистка"):
        st.download_button(
            "Скачать историю JSON", export_registry(registry), "lab08_history.json",
            "application/json", key="lab08_history_download",
        )
        uploaded = st.file_uploader(
            "Импортировать историю JSON (до 8 МБ, только проверенный JSON)", type=["json"],
            key="lab08_history_upload",
        )
        if uploaded is not None and st.button("Импортировать историю", key="lab08_history_import"):
            try:
                merged = import_registry(uploaded.getvalue(), existing=registry)
            except ValueError as exc:
                st.error(f"Импорт отклонён: {exc}")
            else:
                _store_registry(merged)
                _flash("История импортирована; дубликаты не добавлены.")
                st.rerun()
        st.divider()
        confirmed = st.checkbox(
            f"Подтверждаю очистку всей истории (введите «{CLEAR_CONFIRMATION}» ниже)",
            key="lab08_clear_confirm",
        )
        typed = st.text_input("Слово подтверждения", key="lab08_clear_word")
        if st.button("Очистить историю", key="lab08_clear_history", disabled=not confirmed or typed != CLEAR_CONFIRMATION):
            _store_registry(delete_history(registry, confirmed=True))
            _flash("История очищена по явному подтверждению.")
            st.rerun()


# ---------------------------------------------------------------------------
# K=1/3/7 comparison on screen B
# ---------------------------------------------------------------------------
def _compare_load_panel(memory: dict) -> None:
    with st.expander("Сравнение 1, 3 и 7 образов при одинаковых условиях"):
        st.caption(
            "Один размер N, одно правило обновления, одинаковые seed и входной шум. "
            "Числа появятся только после запуска."
        )
        columns = st.columns(3)
        with columns[0]:
            trials = int(st.number_input("Проб на K", 20, 500, 60, key="lab08_compare_trials"))
        with columns[1]:
            seed = int(st.number_input("Seed сравнения", 0, 999999, 42, key="lab08_compare_seed"))
        with columns[2]:
            noise_k = int(st.number_input("Шум входа k", 1, int(memory["N"]), min(5, int(memory["N"])), key="lab08_compare_noise"))
        if st.button("Запустить сравнение K=1,3,7", key="lab08_compare_run"):
            progress = st.progress(0.0, text="Готовим сравнение")
            try:
                result = compare_load_study(
                    size=int(st.session_state["lab08_size"]),
                    trials=trials, seed=seed, input_noise_k=noise_k,
                    include_robustness=False,
                    progress=lambda value, message: progress.progress(value, text=message),
                )
            except ValueError as exc:
                st.error(f"Сравнение не выполнено: {exc}")
            else:
                st.session_state["lab08_compare"] = result
                progress.progress(1.0, text="Сравнение готово")
        result = st.session_state.get("lab08_compare")
        if result:
            st.dataframe(pd.DataFrame(result["rows"]), hide_index=True, use_container_width=True)
            st.plotly_chart(visuals.load_comparison_figure(result["rows"]), use_container_width=True)
            if st.button("Сохранить сравнение в историю", key="lab08_compare_save"):
                try:
                    record = study_record(
                        memory=None, kind="compare_load",
                        name=f"Сравнение K=1,3,7 · N={result['N']}",
                        result=result,
                        notes="Одинаковые размер, правило и seed; trials указаны в таблице.",
                    )
                    _store_registry(add_record(_registry(), record))
                except ValueError as exc:
                    st.error(f"Сохранение отклонено: {exc}")
                else:
                    _flash("Сравнение сохранено в истории.")
                    st.rerun()


# ---------------------------------------------------------------------------
# Screen C
# ---------------------------------------------------------------------------
TASK_DEFS = {
    "A": {
        "name": "Задание A · Восстанови рисунок",
        "prompt": "Сохраните один образ, переверните 3/5/8 пикселей; до запуска спрогнозируйте результат, "
                  "затем выполните восстановление пошагово и объясните изменение энергии.",
        "checks": ["Сформулирована гипотеза до запуска", "Перевёрнуто 3/5/8 пикселей",
                   "Выполнены шаги и записана энергия", "Объяснён итог и ΔE"],
    },
    "B": {
        "name": "Задание B · Куда придёт сеть?",
        "prompt": "Стартуйте из позитива, негатива и случайного состояния. Сравните аттрактор, число шагов "
                  "и начальную/конечную энергию. Найдите ложную память, если она возникает.",
        "checks": ["Три старта выполнены", "Сравнены аттракторы и шаги",
                   "Проверена ложная память", "Сделан вывод"],
    },
    "C": {
        "name": "Задание C · Сколько образов можно запомнить?",
        "prompt": "Сравните K=1,3,7 при одинаковой сетке и одинаковом шуме. Сохраните три эксперимента "
                  "и обсудите корреляции и перегрузку памяти.",
        "checks": ["K=1", "K=3", "K=7", "Указаны trials и seed", "Обсуждены корреляции и перегрузка"],
    },
    "D": {
        "name": "Задание D · Сломай матрицу весов",
        "prompt": "Нарушьте симметричность или нулевую диагональ и исследуйте тот же зашумлённый вход. "
                  "Приведите численные метрики и не переносите вывод одного запуска на любые сети.",
        "checks": ["Выбран вариант возмущения", "Проверены симметрия/диагональ",
                   "Запущен тот же вход", "Есть численные метрики и ограничения"],
    },
}


def _study_memory(memory: dict, k: int) -> dict:
    if int(memory["K"]) == int(k):
        return memory
    size = int(round(memory["N"] ** 0.5))
    if size * size != memory["N"]:
        raise ValueError("для другого K нужен квадратный размер сетки")
    names, patterns = make_pattern_set(int(k), size)
    return build_memory(patterns, names)


def _study_k_selector(memory: dict, key: str) -> int:
    options = [1, 3, 7]
    default = int(memory["K"]) if int(memory["K"]) in options else 3
    return int(st.selectbox("K — число эталонов", options, index=options.index(default), key=key))


def _screen_c() -> None:
    st.subheader("3/3 · Исследование свойств и отчёт")
    memory = _current_memory()
    if memory is None:
        st.warning("Для исследований нужна актуальная память. Сформируйте её на этапе 1.")
        if st.button("Вернуться к образам", key="lab08_c_to_a"):
            st.session_state["lab08_step"] = 1
            st.rerun()
        return
    st.info("Сейчас сделайте: запустите одну серию, сохраните её в общий журнал и сравните с другими K.")

    section = st.radio(
        "Исследование",
        ["Динамика", "Бассейны аттракторов", "Ассоциативная память", "Робастность"],
        horizontal=True,
        key="lab08_study_section",
    )
    if section == "Динамика":
        _study_dynamics(memory)
    elif section == "Бассейны аттракторов":
        _study_basins(memory)
    elif section == "Ассоциативная память":
        _study_recall(memory)
    else:
        _study_robustness(memory)

    _compare_load_study_panel(memory)
    _export_panel(memory)
    _help_panel(memory)
    _answers_panel()
    _tasks_panel(memory)
    _teacher_panel()


def _study_dynamics(memory: dict) -> None:
    st.markdown("#### Динамика: позитив, негатив и случайный старт")
    st.caption("Для каждого K запускаются три старта и шумовой вариант с одним seed. «Такт» ниже — один опрос нейрона.")
    columns = st.columns(3)
    with columns[0]:
        k = _study_k_selector(memory, "lab08_dyn_k")
    with columns[1]:
        noise_k = int(st.number_input("Шум входа k", 1, int(memory["N"]), min(5, int(memory["N"])), key="lab08_dyn_noise"))
    with columns[2]:
        seed = int(st.number_input("Seed", 0, 999999, 42, key="lab08_dyn_seed"))
    if st.button("Запустить динамику", key="lab08_dyn_run"):
        with st.spinner("Считаем траектории"):
            result = dynamics_comparison(size=int(round(memory["N"] ** 0.5)), noise_k=noise_k, seed=seed)
        st.session_state.setdefault("lab08_study", {})["dynamics"] = result
    result = (st.session_state.get("lab08_study") or {}).get("dynamics")
    if result:
        st.dataframe(pd.DataFrame(result["rows"]), hide_index=True, use_container_width=True)
        st.plotly_chart(visuals.dynamics_comparison_figure(result["rows"]), use_container_width=True)
        if st.button("Сохранить исследование динамики", key="lab08_dyn_save"):
            try:
                record = study_record(
                    memory=None, kind="dynamics_comparison",
                    name=f"Динамика K=1,3,7 · seed {seed}",
                    result={**result, "N": memory["N"], "K": 7, "seed": seed, "policy": "sequential",
                            "rows": result["rows"]},
                    notes="Позитив/негатив/случайный/шум для K=1,3,7.",
                )
                _store_registry(add_record(_registry(), record))
            except ValueError as exc:
                st.error(f"Сохранение отклонено: {exc}")
            else:
                _flash("Исследование динамики сохранено.")
                st.rerun()


def _study_basins(memory: dict) -> None:
    st.markdown("#### Бассейны аттракторов")
    st.caption(
        "Monte Carlo даёт эмпирические доли на выборке. Полный перебор 2^N включается только при N≤16 "
        "и явно помечается как exhaustive."
    )
    columns = st.columns(4)
    with columns[0]:
        k = _study_k_selector(memory, "lab08_basin_k")
    with columns[1]:
        trials = int(st.number_input("Проб", 20, MAX_BASIN_TRIALS_UI, DEFAULT_BASIN_TRIALS_UI, key="lab08_basin_trials"))
    with columns[2]:
        seed = int(st.number_input("Seed", 0, 999999, 42, key="lab08_basin_seed"))
    with columns[3]:
        exhaustive = False
        if memory["N"] <= 16:
            exhaustive = st.checkbox("Полный перебор 2^N (N≤16)", value=False, key="lab08_basin_exhaustive")
        else:
            st.caption(f"2^{memory['N']} не перебирается: N>16.")
    study_memory = _study_memory(memory, k)
    if st.button("Запустить бассейны", key="lab08_basin_run"):
        progress = st.progress(0.0, text="Оцениваем бассейны")
        try:
            result = basin_study(
                study_memory["patterns"], study_memory["names"],
                trials=trials, seed=seed, exhaustive=exhaustive,
                progress=lambda value, message: progress.progress(value, text=message),
            )
        except ValueError as exc:
            st.error(f"Исследование не выполнено: {exc}")
        else:
            st.session_state.setdefault("lab08_study", {})["basins"] = result
            progress.progress(1.0, text="Готово")
    result = (st.session_state.get("lab08_study") or {}).get("basins")
    if result:
        inner = result["result"]
        st.caption(
            f"Метод: **{inner['method']}**, проб: {inner['trials']}, seed: {inner['seed']}, "
            f"уникальных аттракторов: {inner['unique_attractors']}, "
            f"среднее число обходов: {inner.get('mean_sweeps', 0):.2f}, "
            f"доля фиксированных исходов: {inner.get('fixed_share', 0):.1%}."
        )
        st.dataframe(pd.DataFrame(result["rows"]), hide_index=True, use_container_width=True)
        st.plotly_chart(visuals.basin_bar_figure(inner["fractions"]), use_container_width=True)
        if inner["warnings"]:
            for warning in inner["warnings"]:
                st.caption("• " + warning)
        if st.button("Сохранить бассейны в журнал", key="lab08_basin_save"):
            try:
                record = study_record(
                    memory=study_memory, kind="basins",
                    name=f"Бассейны K={inner['K']} · seed {inner['seed']}",
                    result={**inner, "rows": result["rows"]},
                    notes=f"Метод {inner['method']}, trials={inner['trials']}.",
                    extra={"tables": {"rows": result["rows"], "attractors": inner["attractors"]}},
                )
                _store_registry(add_record(_registry(), record))
            except ValueError as exc:
                st.error(f"Сохранение отклонено: {exc}")
            else:
                _flash("Бассейны сохранены в общий журнал.")
                st.rerun()


def _study_recall(memory: dict) -> None:
    st.markdown("#### Ассоциативная память: восстановление при шуме")
    st.caption(
        "Для каждого k генерируются независимые перестановки k бит для каждого эталона. "
        "Это статистическая оценка, а не гарантированный радиус."
    )
    columns = st.columns(4)
    with columns[0]:
        k = _study_k_selector(memory, "lab08_recall_k")
    with columns[1]:
        trials = int(st.number_input("Проб на эталон", 5, MAX_RECALL_TRIALS_UI, DEFAULT_RECALL_TRIALS_UI, key="lab08_recall_trials"))
    with columns[2]:
        seed = int(st.number_input("Seed", 0, 999999, 42, key="lab08_recall_seed"))
    with columns[3]:
        mode = st.radio("Диапазон k", ["все 0..N", "один k"], horizontal=True, key="lab08_recall_range")
    k_values = None
    if mode == "один k":
        one_k = int(st.number_input("k", 0, int(memory["N"]), min(5, int(memory["N"])), key="lab08_recall_one_k"))
        k_values = [one_k]
    study_memory = _study_memory(memory, k)
    if st.button("Запустить восстановление", key="lab08_recall_run"):
        progress = st.progress(0.0, text="Считаем восстановление")
        try:
            result = recall_study(
                study_memory["patterns"], study_memory["names"],
                trials=trials, seed=seed, k_values=k_values,
                progress=lambda value, message: progress.progress(value, text=message),
            )
        except ValueError as exc:
            st.error(f"Исследование не выполнено: {exc}")
        else:
            st.session_state.setdefault("lab08_study", {})["recall"] = result
            progress.progress(1.0, text="Готово")
    result = (st.session_state.get("lab08_study") or {}).get("recall")
    if result:
        inner = result["result"]
        st.caption(
            f"Проб на эталон: {inner['trials_per_pattern']}, seed: {inner['seed']}. "
            f"max k с успехом: {inner['max_k_any_success']}; max k с rate≥0.95: "
            f"{inner['max_k_rate_95'] if inner['max_k_rate_95'] is not None else '—'}. "
            "Гарантированного k нет: это оценка."
        )
        st.dataframe(pd.DataFrame(result["rows"]), hide_index=True, use_container_width=True)
        st.plotly_chart(visuals.recall_figure(result["rows"]), use_container_width=True)
        example = inner.get("transition_example")
        if example:
            st.caption(
                f"Пример: при k={example['k']} для эталона #{example['pattern_index'] + 1} "
                f"успехов стало {example['this_successes']} вместо {example['previous_successes']}."
            )
        if st.button("Сохранить восстановление в журнал", key="lab08_recall_save"):
            try:
                record = study_record(
                    memory=study_memory, kind="recall",
                    name=f"Восстановление K={inner['K']} · seed {inner['seed']}",
                    result={**inner, "rows": result["rows"]},
                    notes=f"trials per pattern={inner['trials_per_pattern']}.",
                )
                _store_registry(add_record(_registry(), record))
            except ValueError as exc:
                st.error(f"Сохранение отклонено: {exc}")
            else:
                _flash("Восстановление сохранено в общий журнал.")
                st.rerun()


def _study_robustness(memory: dict) -> None:
    st.markdown("#### Робастность: шум весов и условия симметрии/диагонали")
    st.caption(
        "Четыре варианта таблицы журнала и baseline. Условия применяются после возмущения, "
        "входные искажения одинаковы для всех вариантов."
    )
    columns = st.columns(4)
    with columns[0]:
        k = _study_k_selector(memory, "lab08_robust_k")
    with columns[1]:
        trials = int(st.number_input("Проб", 20, MAX_ROBUSTNESS_TRIALS_UI, DEFAULT_ROBUSTNESS_TRIALS_UI, key="lab08_robust_trials"))
    with columns[2]:
        input_k = int(st.number_input("Шум входа k", 0, int(memory["N"]), min(5, int(memory["N"])), key="lab08_robust_input_k"))
    with columns[3]:
        seed = int(st.number_input("Seed", 0, 999999, 42, key="lab08_robust_seed"))
    levels = st.multiselect(
        "Уровни относительного шума W", [0.0, 0.05, 0.1, 0.2, 0.4],
        default=list(DEFAULT_WEIGHT_NOISE_LEVELS), key="lab08_robust_levels",
    )
    study_memory = _study_memory(memory, k)
    if st.button("Запустить робастность", key="lab08_robust_run"):
        progress = st.progress(0.0, text="Считаем варианты W")
        try:
            result = robustness_study(
                study_memory["patterns"], study_memory["names"],
                noise_levels=levels or [0.0], input_noise_k=input_k,
                trials=trials, seed=seed,
                progress=lambda value, message: progress.progress(value, text=message),
            )
        except ValueError as exc:
            st.error(f"Исследование не выполнено: {exc}")
        else:
            st.session_state.setdefault("lab08_study", {})["robustness"] = result
            progress.progress(1.0, text="Готово")
    result = (st.session_state.get("lab08_study") or {}).get("robustness")
    if result:
        inner = result["result"]
        st.dataframe(pd.DataFrame(result["rows"]), hide_index=True, use_container_width=True)
        st.plotly_chart(visuals.robustness_figure(result["rows"]), use_container_width=True)
        if inner.get("warnings"):
            for warning in inner["warnings"]:
                st.warning(warning)
        matrix_columns = st.columns(2)
        for column, matrix in zip(matrix_columns, inner.get("matrices", [])[:2]):
            with column:
                st.plotly_chart(
                    visuals.weight_heatmap(matrix["W"], title=f"W · {matrix['label']}"),
                    use_container_width=True,
                )
                st.caption(
                    f"Симметрия: {matrix['diagnostics']['symmetric']}; "
                    f"max |diag|: {matrix['diagnostics']['max_abs_diagonal']:.2e}; "
                    f"||W−Wᵀ||: {matrix['diagnostics']['asymmetry_frobenius']:.3f}."
                )
        if inner.get("matrices"):
            representative = inner["matrices"][-1]
            st.plotly_chart(
                visuals.delta_weight_heatmap(
                    representative["delta_W"],
                    title=f"ΔW = W′−W · {representative['label']}",
                ),
                use_container_width=True,
            )
            st.caption("ΔW показан для одного представительного уровня шума; это не «обучение», а возмущение готовой W.")
        if st.button("Сохранить робастность в журнал", key="lab08_robust_save"):
            try:
                record = study_record(
                    memory=study_memory, kind="robustness",
                    name=f"Робастность K={inner['K']} · seed {inner['seed']}",
                    result={**inner, "rows": result["rows"]},
                    notes="Одинаковые входные искажения для всех условий W.",
                )
                _store_registry(add_record(_registry(), record))
            except ValueError as exc:
                st.error(f"Сохранение отклонено: {exc}")
            else:
                _flash("Робастность сохранена в общий журнал.")
                st.rerun()

    with st.expander("Задание D: один прогон с намеренно нарушенной W"):
        st.caption("Здесь не обещается монотонность энергии: при несимметричной W или ненулевой диагонали теорема неприменима.")
        broken_columns = st.columns(3)
        with broken_columns[0]:
            level = float(st.number_input("Относительный шум W", 0.0, 1.0, 0.2, step=0.05, key="lab08_broken_level"))
        with broken_columns[1]:
            symmetry = st.checkbox("Сохранить симметрию", value=False, key="lab08_broken_symmetry")
        with broken_columns[2]:
            zero_diagonal = st.checkbox("Обнулить диагональ", value=False, key="lab08_broken_diagonal")
        if st.button("Проверить один старт", key="lab08_broken_run"):
            from .lab08_hopfield import run_until_stable

            candidate = perturb_weights(
                study_memory["W"], noise_level=level, seed=seed,
                enforce_symmetry=symmetry, enforce_zero_diagonal=zero_diagonal,
            )
            diagnostics = weight_diagnostics(candidate)
            start, _ = add_bit_flip_noise(study_memory["patterns"][0], input_k, seed=seed)
            run_result = run_until_stable(
                candidate, start, patterns=study_memory["patterns"], target=study_memory["patterns"][0],
                max_sweeps=100, record_states=False, detect_cycles=True,
            )
            classification = run_result.classification or {}
            st.session_state["lab08_broken_result"] = {
                "status": run_result.status,
                "classification": classification,
                "diagnostics": diagnostics,
                "energy_trace": run_result.energy_trace,
                "sweeps": run_result.sweeps,
                "hamming_final": hamming(run_result.final_state, study_memory["patterns"][0]),
            }
        broken = st.session_state.get("lab08_broken_result")
        if broken:
            st.write(
                f"Статус: **{STATUS_LABELS.get(broken['status'], broken['status'])}**; "
                f"итог: {broken['classification'].get('kind', '—')}; "
                f"обходов: {broken['sweeps']}; Хемминг: {broken['hamming_final']}."
            )
            st.json(broken["diagnostics"])
            st.plotly_chart(visuals.energy_figure(broken["energy_trace"]), use_container_width=True)
            st.caption(
                "Численный результат относится к этой матрице, этому seed и этому входу. "
                "Нельзя переносить его на все сети Хопфилда."
            )


def _compare_load_study_panel(memory: dict) -> None:
    with st.expander("Сравнение K=1,3,7: одна таблица условий", expanded=False):
        st.caption(
            "Одинаковые N, правило обновления, входной шум и seed. Доли бассейнов — оценки; "
            "рядом с метриками указаны trials и seed."
        )
        columns = st.columns(3)
        with columns[0]:
            trials = int(st.number_input("Проб на K", 20, 500, 60, key="lab08_load_trials"))
        with columns[1]:
            seed = int(st.number_input("Seed", 0, 999999, 42, key="lab08_load_seed"))
        with columns[2]:
            input_k = int(st.number_input("Шум входа k", 1, int(memory["N"]), min(5, int(memory["N"])), key="lab08_load_input_k"))
        if st.button("Запустить сравнение K=1,3,7", key="lab08_load_run"):
            progress = st.progress(0.0, text="Сравниваем K=1,3,7")
            try:
                result = compare_load_study(
                    size=int(round(memory["N"] ** 0.5)), trials=trials, seed=seed,
                    input_noise_k=input_k, include_robustness=False,
                    progress=lambda value, message: progress.progress(value, text=message),
                )
            except ValueError as exc:
                st.error(f"Сравнение не выполнено: {exc}")
            else:
                st.session_state["lab08_study_compare"] = result
                progress.progress(1.0, text="Готово")
        result = st.session_state.get("lab08_study_compare")
        if result:
            st.dataframe(pd.DataFrame(result["rows"]), hide_index=True, use_container_width=True)
            st.plotly_chart(visuals.load_comparison_figure(result["rows"]), use_container_width=True)
            if st.button("Сохранить сравнение K в историю", key="lab08_load_save"):
                try:
                    record = study_record(
                        memory=None, kind="compare_load",
                        name=f"Сравнение K=1,3,7 · N={result['N']}",
                        result=result,
                        notes="Одинаковые N, политика, шум входа и seed.",
                        extra={"N": result["N"], "K": 7},
                    )
                    _store_registry(add_record(_registry(), record))
                except ValueError as exc:
                    st.error(f"Сохранение отклонено: {exc}")
                else:
                    _flash("Сравнение K сохранено в истории.")
                    st.rerun()


# ---------------------------------------------------------------------------
# Export, answers, help, tasks
# ---------------------------------------------------------------------------
def _export_panel(memory: dict) -> None:
    registry = _registry()
    st.markdown("#### Отчёт и экспорт для Orange")
    st.caption(
        "ZIP содержит CSV без списков NumPy в ячейке, JSON истории, manifest, README_ORANGE.md, "
        "report.md и PNG-графики. Orange визуализирует готовые CSV; он не обучает сеть Хопфилда."
    )
    notes = st.text_area("Заметки для отчёта (необязательно)", key="lab08_report_notes", height=90)
    export_columns = st.columns(3)
    with export_columns[0]:
        if st.button("Подготовить ZIP", type="primary", key="lab08_build_zip"):
            try:
                payload = build_zip(registry, student_notes=notes)
            except (ValueError, OSError) as exc:
                st.error(f"ZIP не собран: {exc}")
            else:
                st.session_state["lab08_zip"] = payload
                _flash("ZIP готов: CSV, JSON, README и отчёт.")
                st.rerun()
    with export_columns[1]:
        if st.button("Подготовить report.md", key="lab08_build_report"):
            try:
                report = build_report_markdown(registry, notes=notes)
            except ValueError as exc:
                st.error(str(exc))
            else:
                st.session_state["lab08_report"] = report
                _flash("Отчёт Markdown готов.")
                st.rerun()
    with export_columns[2]:
        if st.button("Подготовить tables.md для журнала", key="lab08_build_journal"):
            st.session_state["lab08_journal"] = build_journal_markdown(registry)
            _flash("Таблицы журнала готовы.")
            st.rerun()
    download_columns = st.columns(3)
    if st.session_state.get("lab08_zip"):
        download_columns[0].download_button(
            "Скачать ZIP", st.session_state["lab08_zip"], "lab08_results.zip",
            "application/zip", key="lab08_zip_download",
        )
    if st.session_state.get("lab08_report"):
        download_columns[1].download_button(
            "Скачать report.md", st.session_state["lab08_report"].encode("utf-8"),
            "lab08_report.md", "text/markdown", key="lab08_report_download",
        )
    if st.session_state.get("lab08_journal"):
        download_columns[2].download_button(
            "Скачать таблицы журнала", st.session_state["lab08_journal"].encode("utf-8"),
            "lab08_journal.md", "text/markdown", key="lab08_journal_download",
        )
    download_columns[0].download_button(
        "Скачать историю JSON", export_registry(registry), "lab08_history.json",
        "application/json", key="lab08_export_history_json",
    )
    with st.expander("Предпросмотр report.md"):
        st.markdown(build_report_markdown(registry, notes=notes))
    with st.expander("Таблицы в форме журнала (1.1–3.2)"):
        st.markdown(build_journal_markdown(registry))
    with st.expander("Что вписывать в журнал ЛР8"):
        st.markdown(
            textwrap.dedent(
                """
                - 1.1–1.4: динамика, бассейны, восстановление и робастность для K=1.
                - 2.1–2.4: то же для K=3; добавьте max/min корреляцию и долю ложной памяти.
                - 3.1–3.2: бассейны и робастность для K=7; при перегрузке честно отметьте
                  неустойчивые эталоны и ложные аттракторы.
                - В каждой строке указывайте trials и seed; для N=49 не пишите «полный перебор».
                - Выводы формулируйте по фактическим таблицам, а не по ожиданиям.
                """
            )
        )


def _answers_panel() -> None:
    with st.expander("Краткие ответы на контрольные вопросы"):
        path = Path(__file__).resolve().parents[1] / "LAB08_ANSWERS.md"
        if path.exists():
            st.markdown(path.read_text(encoding="utf-8"))
        else:
            st.info("Файл ответов не найден. Смотрите LAB08_ANSWERS.md в каталоге приложения.")
            st.markdown(
                "Исходный lab8.doc отсутствует в рабочей среде, поэтому ответы могут быть только "
                "реконструкцией по общепринятой теории сети Хопфилда, а не прямым изложением файла."
            )


def _help_panel(memory: dict) -> None:
    with st.expander("Что означают эти величины? Интерактивные иллюстрации"):
        st.markdown(
            "**Энергия** `E=−0.5·sᵀWs` — число, которое не возрастает при канонических асинхронных "
            "обновлениях. **Аттрактор** — состояние, в которое сеть приходит и остаётся. "
            "**Бассейн** — доля стартов, попадающих в аттрактор. **Хэмминг** — число различающихся "
            "пикселей. **Робастность** — сохранение восстановления при шуме W."
        )
        st.markdown("##### Хэмминг между двумя эталонами")
        columns = st.columns(2)
        with columns[0]:
            first = st.selectbox("Первый эталон", range(memory["K"]),
                                 format_func=lambda index: memory["names"][index], key="lab08_help_h1")
        with columns[1]:
            second = st.selectbox("Второй эталон", range(memory["K"]),
                                  format_func=lambda index: memory["names"][index], key="lab08_help_h2")
        st.write(f"Хэмминг = **{hamming(memory['patterns'][first], memory['patterns'][second])}** "
                 f"из {memory['N']} пикселей.")
        st.markdown("##### Облако энергий и расстояние до эталона")
        if st.button("Показать 120 случайных состояний", key="lab08_help_energy"):
            generator = np.random.default_rng(42)
            samples = generator.choice(np.asarray([-1, 1], dtype=np.int8), size=(120, memory["N"]))
            energies = [energy(state, memory["W"]) for state in samples]
            distances = [hamming(state, memory["patterns"][0]) for state in samples]
            st.session_state["lab08_help_cloud"] = (energies, distances)
        cloud = st.session_state.get("lab08_help_cloud")
        if cloud:
            import plotly.graph_objects as go

            st.plotly_chart(
                go.Figure(go.Scatter(x=cloud[1], y=cloud[0], mode="markers",
                                     marker=dict(color="#2563eb", size=6),
                                     name="случайные состояния"))
                .update_layout(xaxis_title="Хэмминг до эталона №1", yaxis_title="Энергия E", height=340),
                use_container_width=True,
            )
            st.caption("Это реальные вычисления энергии для 120 случайных состояний, не декоративный график.")
        st.markdown("##### Последние исследования")
        studies = st.session_state.get("lab08_study") or {}
        if "basins" in studies:
            st.write("Бассейны:", {key: round(float(value), 3)
                                   for key, value in studies["basins"]["result"]["fractions"].items()})
        if "robustness" in studies:
            st.write(
                "Робастность (условие @ шум W → доля успешных):",
                {f"{row['condition']} @ {row['noise_level']}": round(float(row["rate"]), 3)
                 for row in studies["robustness"]["result"]["rows"]},
            )
        if not studies:
            st.caption("Запустите серию выше — здесь появятся её реальные результаты.")


def _tasks_panel(memory: dict) -> None:
    with st.expander("Педагогические мини-задания A–D", expanded=False):
        st.caption("Для каждого задания: гипотеза → действие → наблюдение → вывод, чек-лист и сохранение в историю.")
        tabs = st.tabs([f"{key} · {value['name'].split('·', 1)[1].strip()}" for key, value in TASK_DEFS.items()])
        for tab, (task_id, definition) in zip(tabs, TASK_DEFS.items()):
            with tab:
                st.markdown(f"**{definition['name']}**")
                st.write(definition["prompt"])
                hypothesis = st.text_area("Гипотеза (до запуска)", key=f"lab08_task_{task_id}_hypothesis")
                action = st.text_area("Действие", key=f"lab08_task_{task_id}_action")
                observation = st.text_area("Наблюдение (числа и факты)", key=f"lab08_task_{task_id}_observation")
                conclusion = st.text_area("Вывод", key=f"lab08_task_{task_id}_conclusion")
                checks = {}
                for index, label in enumerate(definition["checks"]):
                    checks[label] = st.checkbox(label, key=f"lab08_task_{task_id}_check_{index}")
                if st.button(f"Сохранить результаты задания {task_id}", key=f"lab08_task_{task_id}_save"):
                    try:
                        record = task_record(
                            task_id=task_id, name=definition["name"],
                            hypothesis=hypothesis, action=action,
                            observation=observation, conclusion=conclusion,
                            checklist=checks, memory=memory,
                        )
                        _store_registry(add_record(_registry(), record))
                    except ValueError as exc:
                        st.error(f"Сохранение отклонено: {exc}")
                    else:
                        _flash(f"Задание {task_id} сохранено.")
                        st.rerun()


def _teacher_panel() -> None:
    with st.expander("Материал преподавателя (не основной экран студентов)"):
        st.markdown(
            textwrap.dedent(
                """
                **Что проверить на занятии**

                - Студент различает MLP и сеть Хопфилда: здесь нет эпох, backprop и Adam.
                - Один опрос — один нейрон; полный проход — N опросов. Счётчики не смешаны.
                - Для канонической W энергия не возрастает; для несимметричной/с диагональю —
                  гарантий нет, возможны циклы.
                - Позитив, негатив, spurious, cycle и limit — разные исходы.
                - Для N=49 не утверждается полный перебор 2^49; указаны trials и seed.
                - «Гарантия до k» без полного перебора искажений не заявляется.
                - K=7 при N=49 может быть перегружен: часть эталонов неустойчива.

                **Источник.** PDF-журнал (стр. 49–53), `lab8.doc` и `hopfield.rar` в среде
                отсутствуют. Демонстрационные образы — собственный учебный набор, не вариант
                преподавателя. Оригинальные образы можно загрузить через CSV/JSON без правки ядра.

                **Где смотреть ожидаемые числа.** `TEACHER_GUIDE_LAB08.md`, `lab08/report/report.md`,
                ZIP → `report.md`. Числа воспроизводимы только при тех же N, K, seed, trials и
                политике обновления.
                """
            )
        )


# ---------------------------------------------------------------------------
# Public renderer
# ---------------------------------------------------------------------------
def render_lab08() -> None:
    st.title("ЛР8 · Ассоциативная память")
    st.caption(
        "Сеть Хопфилда: образы хранятся в матрице связей, восстанавливаются из шума и исследуются "
        "как аттракторы. Все вычисления локальны, без аккаунтов и внешних API."
    )
    _init_state()
    step = int(st.session_state.get("lab08_step", 1))
    step = max(1, min(3, step))
    st.progress(step / 3.0, text=f"{step}/3 · {STEP_TITLES[step - 1]}")
    _show_flash()
    if step == 1:
        _screen_a()
    elif step == 2:
        _screen_b()
    else:
        _screen_c()

    st.divider()
    navigation = st.columns([1, 2, 1])
    with navigation[0]:
        if step > 1:
            if st.button("← Назад", key="lab08_nav_back"):
                st.session_state["lab08_step"] = step - 1
                st.rerun()
        else:
            st.button("← Назад", disabled=True, key="lab08_nav_back_disabled")
    with navigation[1]:
        if step == 1:
            readiness = _current_memory() is not None
            if st.button("Далее: восстановить образ", type="primary", disabled=not readiness, key="lab08_nav_next"):
                st.session_state["lab08_step"] = 2
                st.rerun()
            if not readiness:
                st.caption("Сначала сформируйте память.")
        elif step == 2:
            if st.button("Далее: исследование и отчёт", type="primary", key="lab08_nav_next"):
                st.session_state["lab08_step"] = 3
                st.rerun()
        else:
            st.caption("Это последний этап. История и экспорт доступны здесь.")
    with navigation[2]:
        st.button(
            "На главную", key="lab08_nav_home",
            on_click=lambda: st.session_state.update(global_route="Главная"),
        )
