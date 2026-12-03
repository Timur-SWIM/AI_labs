"""ZIP / CSV / JSON / Markdown export for Lab 08 and Orange.

The archive is deliberately transparent: CSV files contain one scalar per cell
(no NumPy repr in a single cell), the history is plain JSON, and the Orange
README explains what Orange can and cannot do with these files.  No external
service, Orange installation or network access is required to build the ZIP.
"""
from __future__ import annotations

import io
import json
import math
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

from . import lab08_visuals as visuals
from .lab08_hopfield import as_patterns, learn
from .lab08_patterns import (
    patterns_to_long_frame,
    patterns_to_wide_frame,
)
from .lab08_registry import SCHEMA_VERSION, export_registry, registry_rows

MAX_EXPORT_RECORDS = 500
MAX_PLOTS = 16
TRAJECTORY_LIMIT = 5000


def _utc() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _csv_bytes(frame: pd.DataFrame) -> bytes:
    return frame.to_csv(index=False, lineterminator="\n").encode("utf-8-sig")


def _json_bytes(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False).encode("utf-8")


def _records(registry: dict, kind: str) -> list[dict]:
    return [record for record in registry.get("records", []) if record.get("kind") == kind]


def _first_pattern_record(registry: dict) -> dict | None:
    for record in registry.get("records", []):
        if record.get("patterns"):
            return record
    return None


def _trajectory_rows(records: Sequence[dict]) -> list[dict]:
    rows: list[dict] = []
    for record in records:
        trace = record.get("energy_trace") or []
        changed = record.get("changed_neurons") or []
        hamming_trace = record.get("hamming_trace") or []
        n = int(record.get("N") or 0)
        final_status = record.get("status", "—")
        for index, energy_value in enumerate(trace[:TRAJECTORY_LIMIT]):
            rows.append({
                "experiment_id": record.get("experiment_id"),
                "update_idx": index,
                "sweep_idx": index // n if n else 0,
                "energy": float(energy_value),
                "changed_neuron": int(changed[index]) if index < len(changed) and changed[index] is not None else "",
                "hamming_to_reference": int(hamming_trace[index]) if index < len(hamming_trace) and hamming_trace[index] is not None else "",
                "status": final_status,
                "K": record.get("K"),
                "N": record.get("N"),
            })
    return rows


def _attractor_rows(records: Sequence[dict]) -> list[dict]:
    rows: list[dict] = []
    for record in records:
        tables = record.get("tables") or {}
        attractors = tables.get("attractors") or []
        if attractors:
            for row in attractors:
                rows.append({"experiment_id": record.get("experiment_id"), **row})
        else:
            classification = record.get("classification") or {}
            metrics = record.get("metrics") or {}
            rows.append({
                "experiment_id": record.get("experiment_id"),
                "K": record.get("K"),
                "N": record.get("N"),
                "kind": classification.get("kind", metrics.get("outcome", "—")),
                "count": 1,
                "fraction": None,
                "state": " ".join(map(str, record.get("end_state") or [])),
            })
    return rows


def _basin_rows(records: Sequence[dict]) -> list[dict]:
    rows: list[dict] = []
    for record in records:
        tables = (record.get("tables") or {}).get("rows") or []
        if tables:
            for row in tables:
                rows.append({"experiment_id": record.get("experiment_id"), **row})
        else:
            metrics = record.get("metrics") or {}
            for kind in ("positive", "negative", "spurious", "cycle", "limit"):
                count = metrics.get(kind)
                fraction = metrics.get(f"fraction_{kind}")
                if count is not None:
                    rows.append({
                        "experiment_id": record.get("experiment_id"),
                        "K": record.get("K"), "N": record.get("N"),
                        "outcome": kind, "count": count, "fraction": fraction,
                        "trials": sum(int(metrics.get(item, 0) or 0)
                                      for item in ("positive", "negative", "spurious", "cycle", "limit")),
                        "seed": record.get("seed"),
                    })
    return rows


def _study_rows(records: Sequence[dict]) -> list[dict]:
    rows: list[dict] = []
    for record in records:
        tables = (record.get("tables") or {}).get("rows") or []
        for row in tables:
            rows.append({"experiment_id": record.get("experiment_id"), **row})
    return rows


def _markdown_table(frame: pd.DataFrame, *, max_rows: int = 80) -> str:
    if frame.empty:
        return "_Нет сохранённых данных._"
    frame = frame.head(max_rows)
    columns = [str(column) for column in frame.columns]
    lines = ["| " + " | ".join(columns) + " |", "|" + "|".join(["---"] * len(columns)) + "|"]
    for _, row in frame.iterrows():
        values = []
        for value in row:
            if isinstance(value, float):
                text = f"{value:.4g}" if math.isfinite(value) else "—"
            elif value is None or (isinstance(value, float) and math.isnan(value)):
                text = "—"
            else:
                text = str(value).replace("|", "\\|").replace("\n", " ")
            values.append(text)
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def _describe_conditions() -> str:
    return (
        "Условия: **N** — число пикселей, **K** — число эталонов, **seed** — seed генератора, "
        "**trials** — число проб Monte Carlo. Все доли — эмпирические оценки; полный перебор "
        "2^N выполняется только при N≤16 и явно помечается."
    )


def build_report_markdown(registry: dict, *, notes: str = "") -> str:
    """Report built only from saved records; it never invents results."""
    stored = registry.get("records", [])
    lines = [
        "# ЛР8 · Ассоциативная память. Сеть Хопфилда",
        "",
        f"Отчёт сформирован: {_utc()}",
        "",
        "## Источник и ограничения",
        "",
        "Исходная методичка (PDF-страницы 49–53), `lab8.doc` и `hopfield.rar` в рабочей среде "
        "отсутствуют. Демонстрационный набор образов — **собственный учебный набор Playground**, "
        "а не вариант преподавателя. Формулы и определения взяты из общепринятой теории сети "
        "Хопфилда; при появлении оригинальных файлов ядро не нужно переписывать — достаточно "
        "загрузить образы через CSV/JSON.",
        "",
        _describe_conditions(),
        "",
        f"Сохранённых записей: **{len(stored)}**.",
        "",
    ]
    if notes.strip():
        lines += ["### Заметки студента", "", notes.strip(), ""]

    memory_record = _first_pattern_record(registry)
    if memory_record:
        patterns = as_patterns(memory_record["patterns"])
        names = memory_record.get("pattern_names") or [f"Образ {i + 1}" for i in range(patterns.shape[0])]
        lines += [
            "## Память",
            "",
            f"- N = {patterns.shape[1]}, K = {patterns.shape[0]}",
            f"- Эталоны: {', '.join(names)}",
            f"- fingerprint: `{memory_record.get('pattern_library_hash')}`",
            "- W = (1/N) Σ ξξᵀ, diag(W) = 0, порог θ = 0",
            "",
        ]
        checks = _stable_report(patterns)
        if not checks.empty:
            lines += ["### Устойчивость каждого эталона", "", _markdown_table(checks), ""]

    dynamics = _records(registry, "dynamics")
    if dynamics:
        rows = []
        for record in dynamics:
            metrics = record.get("metrics") or {}
            classification = record.get("classification") or {}
            rows.append({
                "ID": record.get("experiment_id"), "Название": record.get("name"),
                "K": record.get("K"), "N": record.get("N"),
                "Старт": record.get("noise_k"), "Статус": record.get("status"),
                "Итог": classification.get("kind"), "E нач.": metrics.get("initial_energy"),
                "E кон.": metrics.get("final_energy"), "Обходов": metrics.get("sweeps"),
                "H старт": metrics.get("hamming_start"), "H кон.": metrics.get("hamming_final"),
            })
        lines += ["## Динамика", "", _markdown_table(pd.DataFrame(rows)), ""]

    basins = _records(registry, "basins")
    if basins:
        basin_rows = _basin_rows(basins)
        lines += ["## Бассейны аттракторов", "", _markdown_table(pd.DataFrame(basin_rows)), ""]

    recall = _records(registry, "recall")
    if recall:
        recall_rows = _study_rows(recall)
        lines += ["## Восстановление при шуме пикселей", "", _markdown_table(pd.DataFrame(recall_rows)), ""]

    robustness = _records(registry, "robustness")
    if robustness:
        robustness_rows = _study_rows(robustness)
        lines += ["## Шум весов", "", _markdown_table(pd.DataFrame(robustness_rows)), ""]

    correlations = _records(registry, "correlations")
    if correlations:
        correlation_rows = _study_rows(correlations)
        lines += ["## Корреляции эталонов", "", _markdown_table(pd.DataFrame(correlation_rows)), ""]

    compare = _records(registry, "compare_load")
    if compare:
        compare_rows = _study_rows(compare)
        lines += ["## Сравнение K=1,3,7", "", _markdown_table(pd.DataFrame(compare_rows)), ""]

    tasks = _records(registry, "task")
    if tasks:
        lines += ["## Мини-задания", ""]
        for record in tasks:
            metrics = record.get("metrics") or {}
            lines += [
                f"### {record.get('name')}",
                "",
                f"- Гипотеза: {metrics.get('hypothesis', '—')}",
                f"- Действие: {metrics.get('action', '—')}",
                f"- Наблюдение: {metrics.get('observation', '—')}",
                f"- Вывод: {metrics.get('conclusion', '—')}",
                "",
            ]

    lines += [
        "## Что проверить перед сдачей",
        "",
        "- Все приведённые числа взяты из сохранённых записей, а не вписаны вручную.",
        "- Для каждой серии указаны trials и seed.",
        "- Позитив, негатив, ложная память, цикл и лимит не смешаны.",
        "- Для N=49 не утверждается полный перебор 2^49.",
        "- Выводы сформулированы по фактическим таблицам; Orange только визуализирует CSV.",
        "",
    ]
    return "\n".join(lines)


def _stable_report(patterns: np.ndarray) -> pd.DataFrame:
    from .lab08_hopfield import hamming, learn, run_until_stable

    weights = learn(patterns)
    rows = []
    for index, pattern in enumerate(patterns):
        result = run_until_stable(weights, pattern, patterns=patterns, target=pattern, record_states=False)
        classification = result.classification or {}
        rows.append({
            "№": index + 1,
            "Эталон": f"ξ{index + 1}",
            "Неподвижен": "да" if result.status == "fixed" and np.array_equal(result.final_state, pattern) else "нет",
            "Итог": classification.get("kind", result.status),
            "Хемминг": hamming(result.final_state, pattern),
        })
    return pd.DataFrame(rows)


def build_journal_markdown(registry: dict) -> str:
    """Tables shaped like journal sections 1.1–1.4, 2.1–2.4, 3.1–3.2."""
    lines = [
        "# Таблицы для журнала ЛР8",
        "",
        "Вписывайте только фактические значения из сохранённых experiments. "
        "Рядом с каждой серией указывайте trials и seed (они есть в CSV).",
        "",
    ]
    definitions = [
        ("1.1", "Динамика, K=1", "dynamics", 1),
        ("1.2", "Бассейны, K=1", "basins", 1),
        ("1.3", "Ассоциативная память, K=1", "recall", 1),
        ("1.4", "Робастность, K=1", "robustness", 1),
        ("2.1", "Динамика, K=3", "dynamics", 3),
        ("2.2", "Бассейны, K=3", "basins", 3),
        ("2.3", "Ассоциативная память, K=3", "recall", 3),
        ("2.4", "Робастность, K=3", "robustness", 3),
        ("3.1", "Бассейны, K=7", "basins", 7),
        ("3.2", "Робастность, K=7", "robustness", 7),
    ]
    for section, title, kind, k in definitions:
        records = [record for record in _records(registry, kind) if int(record.get("K", -1)) == k]
        lines += [f"## {section}. {title}", ""]
        if not records:
            lines += ["_Нет сохранённой серии для этого раздела._", ""]
            continue
        rows = []
        for record in records:
            metrics = record.get("metrics") or {}
            rows.append({
                "ID": record.get("experiment_id"),
                "Название": record.get("name"),
                "trials": metrics.get("trials", metric_trials(metrics)),
                "seed": record.get("seed"),
                "статус": record.get("status"),
                "итог": (record.get("classification") or {}).get("kind", metrics.get("outcome")),
            })
        lines += [_markdown_table(pd.DataFrame(rows)), ""]
    return "\n".join(lines)


def metric_trials(metrics: dict) -> Any:
    if "trials" in metrics:
        return metrics["trials"]
    values = [metrics.get(key) for key in ("positive", "negative", "spurious", "cycle", "limit")]
    numbers = [int(value) for value in values if isinstance(value, (int, float))]
    return sum(numbers) if numbers else "—"


README_ORANGE = """# Orange Data Mining и результаты ЛР8

## Что уже посчитано

Все числа **уже рассчитаны в MLP Playground**. Orange не обучает сеть Хопфилда
стандартным виджетом `Neural Network`: это другой класс моделей (MLP с
backpropagation). В Orange вы **визуализируете готовые CSV** и можете повторить
расчёт в `Python Script`, если хотите.

## Быстрый маршрут

1. `File` → `Data Table` → `patterns_wide.csv` — убедитесь, что видны p1…pN и ±1.
2. `File` → `Data Table` → `trajectories.csv`; далее `Scatter Plot`:
   X = `update_idx`, Y = `energy`, Color = `experiment_id`.
3. `File` → `Data Table` → `recall_vs_noise.csv`; `Scatter Plot`:
   X = `k`, Y = `rate`, Color = `K`. Это надёжнее, чем Line Plot: ось X задаётся явно.
4. `File` → `Data Table` → `basins.csv`; `Bar Plot`: X = `outcome`, Y = `fraction`
   (при необходимости настройте агрегацию Sum).
5. `File` → `Data Table` → `robustness.csv`; `Scatter Plot`:
   X = `weight_noise_level`, Y = `rate`, Color = `condition`.
6. `File` → `Data Table` → `correlations.csv`; `Heatmap` (если виджет доступен)
   или `Scatter Plot` X=`pattern_i`, Y=`pattern_j`, Size=`correlation`.

Если виджета `Line Plot` нет в вашей версии Orange, используйте `Scatter Plot`
с явным выбором X/Y: результат тот же для уже посчитанных точек.

## Чего здесь нет

- `weights.csv` не экспортируется как обучаемая модель Orange.
- `.ows`-файл намеренно не включён: он не проверялся в установленном Orange.
- Результаты не являются «обучением Хопфилда в Orange»; это визуализация
  траекторий и статистики, рассчитанных в Playground.

## Ограничения статистики

`basins.csv`, `recall_vs_noise.csv` и `robustness.csv` содержат `trials` и `seed`.
Для N=49 полный перебор 2^49 не выполнялся; доли — оценки Monte Carlo.
"""


def build_manifest(registry: dict, files: Sequence[str]) -> dict:
    records = registry.get("records", [])
    return {
        "schema_version": SCHEMA_VERSION,
        "encoding": "utf-8",
        "generated_at": _utc(),
        "app": "seminar_playground · ЛР8 · Ассоциативная память",
        "records": len(records),
        "kinds": {},
        "files": list(files),
        "source_limitations": [
            "PDF-журнал 211000_iu4_sem09_sii_lab_rab(1).pdf (стр. 49–53) отсутствует в рабочей среде.",
            "lab8.doc и hopfield.rar отсутствуют; демонстрационные образы — собственный учебный набор.",
            "При появлении варианта преподавателя используйте импорт CSV/JSON, ядро менять не нужно.",
        ],
        "orange": {
            "hopfield_widget": False,
            "note": "Orange не содержит стандартного виджета сети Хопфилда; CSV визуализируются, "
                    "Neural Network в Orange — это MLP, а не эта модель.",
            "ows_included": False,
        },
        "limits": {
            "max_records": MAX_EXPORT_RECORDS,
            "max_trajectory_points_per_record": TRAJECTORY_LIMIT,
            "max_plots": MAX_PLOTS,
            "exhaustive_basins_allowed_only_n_le": 16,
        },
    }


def _demo_patterns_from_records(registry: dict) -> tuple[list[str], np.ndarray] | None:
    record = _first_pattern_record(registry)
    if not record:
        return None
    matrix = as_patterns(record["patterns"])
    names = list(record.get("pattern_names") or [f"Образ {i + 1}" for i in range(matrix.shape[0])])
    return names, matrix


def _all_pattern_libraries(registry: dict) -> list[tuple[list[str], np.ndarray]]:
    libraries: list[tuple[list[str], np.ndarray]] = []
    seen: set[str] = set()
    for record in registry.get("records", []):
        if not record.get("patterns"):
            continue
        digest = str(record.get("pattern_library_hash") or "")
        if digest in seen:
            continue
        seen.add(digest)
        matrix = as_patterns(record["patterns"])
        names = list(record.get("pattern_names") or [f"Образ {i + 1}" for i in range(matrix.shape[0])])
        libraries.append((names, matrix))
    return libraries


def _plot_archive(registry: dict) -> dict[str, bytes]:
    """Create a bounded set of PNG plots with Matplotlib (no kaleido)."""
    plots: dict[str, bytes] = {}
    patterns = _demo_patterns_from_records(registry)
    if patterns:
        names, matrix = patterns
        size = int(round(matrix.shape[1] ** 0.5))
        for index, (name, pattern) in enumerate(zip(names, matrix)):
            plots[f"plots/pattern_{index + 1}.png"] = visuals.grid_png(pattern, size, title=name)
        weights = learn(matrix)
        plots["plots/weights.png"] = visuals.weight_png(weights, title=f"W · K={matrix.shape[0]} · N={matrix.shape[1]}")
    dynamics = _records(registry, "dynamics")
    for record in dynamics[:3]:
        trace = record.get("energy_trace") or []
        if trace:
            plots[f"plots/{record.get('experiment_id')}_energy.png"] = visuals.energy_png(
                trace, title=f"Энергия · {record.get('experiment_id')}"
            )
        end_state = record.get("end_state")
        if end_state:
            size = int(round(len(end_state) ** 0.5))
            plots[f"plots/{record.get('experiment_id')}_final.png"] = visuals.grid_png(
                end_state, size, title=f"Итог · {record.get('experiment_id')}"
            )
    basins = _records(registry, "basins")
    for record in basins[:3]:
        metrics = record.get("metrics") or {}
        fractions = {key: metrics.get(f"fraction_{key}", 0.0)
                     for key in ("positive", "negative", "spurious", "cycle", "limit")}
        if fractions:
            plots[f"plots/{record.get('experiment_id')}_basins.png"] = visuals.bars_png(
                ["positive", "negative", "spurious", "cycle", "limit"],
                [fractions[key] for key in ("positive", "negative", "spurious", "cycle", "limit")],
                title=f"Бассейны · {record.get('experiment_id')}",
            )
    recall = _records(registry, "recall")
    if recall:
        rows = (recall[0].get("tables") or {}).get("rows") or []
        plots["plots/recall_vs_noise.png"] = visuals.recall_png(rows)
    robustness = _records(registry, "robustness")
    if robustness:
        rows = (robustness[0].get("tables") or {}).get("rows") or []
        plots["plots/robustness.png"] = visuals.robustness_png(rows)
    correlations = _records(registry, "correlations")
    if correlations:
        rows = (correlations[0].get("tables") or {}).get("rows") or []
        if rows:
            names = sorted({row["name_i"] for row in rows} | {row["name_j"] for row in rows})
            matrix = np.zeros((len(names), len(names)))
            index = {name: position for position, name in enumerate(names)}
            for row in rows:
                first = index[row["name_i"]]
                second = index[row["name_j"]]
                matrix[first, second] = row["correlation"]
                matrix[second, first] = row["correlation"]
            np.fill_diagonal(matrix, 1.0)
            plots["plots/correlations.png"] = visuals.correlation_png(matrix, names)
    return dict(list(plots.items())[:MAX_PLOTS])


def build_zip(
    registry: dict,
    *,
    report_markdown: str | None = None,
    answers_markdown: str | None = None,
    student_notes: str = "",
) -> bytes:
    """Build the complete Orange-compatible ZIP archive."""
    if len(registry.get("records", [])) > MAX_EXPORT_RECORDS:
        raise ValueError(f"too many records to export ({MAX_EXPORT_RECORDS} max)")
    files: dict[str, bytes] = {}
    tables: dict[str, pd.DataFrame] = {}

    patterns = _demo_patterns_from_records(registry)
    if patterns:
        names, matrix = patterns
        size = int(round(matrix.shape[1] ** 0.5))
        tables["patterns_wide.csv"] = patterns_to_wide_frame(matrix, names)
    libraries = _all_pattern_libraries(registry)
    if libraries:
        long_frames = []
        for names, matrix in libraries:
            size = int(round(matrix.shape[1] ** 0.5))
            if size * size != matrix.shape[1]:
                continue
            frame = patterns_to_long_frame(matrix, names, size)
            long_frames.append(frame)
        if long_frames:
            tables["patterns.csv"] = pd.concat(long_frames, ignore_index=True)

    dynamics = _records(registry, "dynamics")
    trajectory_rows = _trajectory_rows(dynamics)
    tables["trajectories.csv"] = pd.DataFrame(trajectory_rows) if trajectory_rows else pd.DataFrame(
        columns=["experiment_id", "update_idx", "sweep_idx", "energy", "changed_neuron",
                 "hamming_to_reference", "status", "K", "N"]
    )

    basins = _records(registry, "basins")
    basin_rows = _basin_rows(basins)
    tables["basins.csv"] = pd.DataFrame(basin_rows) if basin_rows else pd.DataFrame(
        columns=["experiment_id", "K", "N", "outcome", "count", "fraction", "trials", "seed"]
    )
    attractor_rows = _attractor_rows(basins)
    tables["attractors.csv"] = pd.DataFrame(attractor_rows) if attractor_rows else pd.DataFrame(
        columns=["experiment_id", "K", "N", "kind", "count", "fraction", "state"]
    )

    recall_rows = _study_rows(_records(registry, "recall"))
    tables["recall_vs_noise.csv"] = pd.DataFrame(recall_rows) if recall_rows else pd.DataFrame(
        columns=["experiment_id", "K", "N", "k", "percent_noise", "trials", "successes", "rate"]
    )

    robustness_rows = _study_rows(_records(registry, "robustness"))
    tables["robustness.csv"] = pd.DataFrame(robustness_rows) if robustness_rows else pd.DataFrame(
        columns=["experiment_id", "K", "N", "condition", "weight_noise_level", "input_noise_k",
                 "trials", "successes", "rate"]
    )

    correlation_rows = _study_rows(_records(registry, "correlations"))
    tables["correlations.csv"] = pd.DataFrame(correlation_rows) if correlation_rows else pd.DataFrame(
        columns=["experiment_id", "K", "N", "pattern_i", "pattern_j", "correlation"]
    )

    compare_rows = _study_rows(_records(registry, "compare_load"))
    tables["compare_k.csv"] = pd.DataFrame(compare_rows) if compare_rows else pd.DataFrame(
        columns=["experiment_id", "K", "N", "stable_share", "basin_positive", "basin_spurious"]
    )

    tables["experiments.csv"] = pd.DataFrame(registry_rows(registry.get("records", [])))

    for name, frame in tables.items():
        files[name] = _csv_bytes(frame)

    report = report_markdown if report_markdown is not None else build_report_markdown(
        registry, notes=student_notes
    )
    files["report.md"] = report.encode("utf-8")
    files["journal_tables.md"] = build_journal_markdown(registry).encode("utf-8")
    files["README_ORANGE.md"] = README_ORANGE.encode("utf-8")
    if answers_markdown is None:
        fallback = Path(__file__).resolve().parents[1] / "LAB08_ANSWERS.md"
        if fallback.exists():
            answers_markdown = fallback.read_text(encoding="utf-8")
        else:
            answers_markdown = (
                "# Ответы на контрольные вопросы\n\n"
                "Файл с ответами не найден; смотрите раздел «Краткие ответы» в приложении.\n\n"
                "Исходный lab8.doc отсутствует, поэтому ответы основаны на общепринятой теории "
                "сети Хопфилда, а не на прямом изложении недоступного файла.\n"
            )
    files["answers.md"] = answers_markdown.encode("utf-8")
    files["experiments.json"] = export_registry(registry)
    files["history.json"] = export_registry(registry)

    try:
        plots = _plot_archive(registry)
    except Exception:  # plotting must never block CSV export
        plots = {}
    for name, payload in plots.items():
        files[name] = payload

    manifest = build_manifest(registry, sorted(files) + ["manifest.json"])
    files["manifest.json"] = _json_bytes(manifest)

    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name in sorted(files):
            archive.writestr(name, files[name])
    payload = buffer.getvalue()
    if len(payload) > 64 * 1024 * 1024:
        raise ValueError("ZIP is too large; export fewer records")
    return payload


def single_csv(name: str, registry: dict) -> bytes:
    """Small convenience helper for the UI download buttons."""
    bundle = build_zip(registry)
    with zipfile.ZipFile(io.BytesIO(bundle)) as archive:
        return archive.read(name)
