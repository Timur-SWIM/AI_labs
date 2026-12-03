"""Run the complete headless Lab 08 pipeline and regenerate all artefacts.

Usage:
    cd lab08
    python run_all.py

The mathematical core is imported from ``../seminar_playground/src``; there is no
second implementation of the Hebb rule or dynamics here.
"""
from __future__ import annotations

import json
import math
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "seminar_playground"))

from src import lab08_visuals as visuals  # noqa: E402
from src.lab08_hopfield import (  # noqa: E402
    DEFAULT_MAX_SWEEPS,
    add_bit_flip_noise,
    correlation_summary,
    estimate_basins,
    estimate_recall,
    estimate_weight_robustness,
    run_until_stable,
)
from src.lab08_patterns import (  # noqa: E402
    make_pattern_set,
    patterns_to_long_frame,
    patterns_to_wide_frame,
)
from src.lab08_research import (  # noqa: E402
    build_memory,
    dynamics_comparison,
    stable_patterns_report,
)

DEFAULTS = {
    "seed": 42,
    "grid_size": 7,
    "k_values": [1, 3, 7],
    "basin_trials": 500,
    "recall_trials": 10,
    "robustness_trials": 80,
    "weight_noise_levels": [0.0, 0.05, 0.1, 0.2],
    "recall_noise_k": 5,
    "recall_k_values": [0, 2, 4, 5, 6, 8, 10, 12, 14, 16, 18, 20, 24, 28, 32, 36, 40, 44, 48, 49],
}


def load_config() -> dict:
    path = HERE / "config.yaml"
    config = dict(DEFAULTS)
    if path.exists():
        loaded = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        if not isinstance(loaded, dict):
            raise ValueError("config.yaml must contain a mapping")
        config.update(loaded)
    config["seed"] = int(config["seed"])
    config["grid_size"] = int(config["grid_size"])
    config["k_values"] = [int(k) for k in config["k_values"]]
    config["basin_trials"] = int(config["basin_trials"])
    config["recall_trials"] = int(config["recall_trials"])
    config["robustness_trials"] = int(config["robustness_trials"])
    config["weight_noise_levels"] = [float(value) for value in config["weight_noise_levels"]]
    config["recall_noise_k"] = int(config["recall_noise_k"])
    config["recall_k_values"] = [int(k) for k in config["recall_k_values"]]
    return config


def reset_outputs() -> None:
    for name in ("data", "results", "plots"):
        directory = HERE / name
        if directory.exists():
            shutil.rmtree(directory)
        directory.mkdir(parents=True, exist_ok=True)
    (HERE / "report").mkdir(parents=True, exist_ok=True)


def csv_bytes(frame: pd.DataFrame) -> bytes:
    return frame.to_csv(index=False, lineterminator="\n").encode("utf-8-sig")


def write_csv(relative: str, rows: Iterable[dict] | pd.DataFrame) -> pd.DataFrame:
    frame = rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(list(rows))
    path = HERE / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(csv_bytes(frame))
    return frame


def write_png(relative: str, payload: bytes) -> None:
    path = HERE / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)


def md_table(frame: pd.DataFrame, *, max_rows: int = 40) -> str:
    if frame.empty:
        return "_Нет данных._"
    frame = frame.head(max_rows)
    columns = [str(column) for column in frame.columns]
    lines = ["| " + " | ".join(columns) + " |", "|" + "|".join(["---"] * len(columns)) + "|"]
    for _, row in frame.iterrows():
        values = []
        for value in row:
            if isinstance(value, (float, np.floating)):
                text = f"{float(value):.4g}" if math.isfinite(float(value)) else "—"
            else:
                text = "—" if value is None else str(value)
            values.append(text.replace("|", "\\|").replace("\n", " "))
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    return value


def main() -> int:
    started = time.time()
    config = load_config()
    reset_outputs()
    seed = config["seed"]
    size = config["grid_size"]
    n = size * size
    print(f"ЛР8 headless: N={n}, K={config['k_values']}, seed={seed}")

    all_sets = {}
    patterns_rows = []
    stable_rows = []
    basin_frames = []
    recall_frames = []
    robustness_frames = []
    correlation_frames = []
    compare_rows = []
    energy_traces = {}

    for k in config["k_values"]:
        print(f"  K={k}: memory")
        names, patterns = make_pattern_set(k, size)
        memory = build_memory(patterns, names)
        all_sets[k] = memory
        wide = patterns_to_wide_frame(patterns, names)
        wide.insert(0, "K", k)
        patterns_rows.append(wide)

        stable = stable_patterns_report(memory)
        for row in stable:
            stable_rows.append({"K": k, **row})
        print(f"  K={k}: basins ({config['basin_trials']} trials)")
        basins = estimate_basins(
            memory["W"], memory["patterns"], trials=config["basin_trials"],
            seed=seed, policy="sequential", max_sweeps=DEFAULT_MAX_SWEEPS,
        )
        basin_frame = pd.DataFrame([
            {"K": k, "N": n, "method": basins["method"], "trials": basins["trials"],
             "seed": basins["seed"], "outcome": kind,
             "count": basins["counts"][kind], "fraction": basins["fractions"][kind],
             "unique_attractors": basins["unique_attractors"],
             "mean_sweeps": basins["mean_sweeps"], "fixed_share": basins["fixed_share"]}
            for kind in ("positive", "negative", "spurious", "cycle", "limit")
        ])
        write_csv(f"results/basins_K{k}.csv", basin_frame)
        basin_frames.append(basin_frame)

        valid_k_values = [value for value in config["recall_k_values"] if 0 <= value <= n]
        print(f"  K={k}: recall ({config['recall_trials']} trials/pattern)")
        recall = estimate_recall(
            memory["W"], memory["patterns"], k_values=valid_k_values,
            trials=config["recall_trials"], seed=seed, policy="sequential",
        )
        recall_frame = pd.DataFrame(recall["rows"])
        recall_frame.insert(0, "K", k)
        recall_frame.insert(1, "N", n)
        recall_frame.insert(2, "seed", seed)
        write_csv(f"results/recall_K{k}.csv", recall_frame)
        recall_frames.append(recall_frame)

        print(f"  K={k}: robustness")
        robustness = estimate_weight_robustness(
            memory["W"], memory["patterns"],
            noise_levels=config["weight_noise_levels"],
            input_noise_k=config["recall_noise_k"],
            trials=config["robustness_trials"], seed=seed, policy="sequential",
        )
        robustness_frame = pd.DataFrame(robustness["rows"])
        robustness_frame.insert(0, "K", k)
        robustness_frame.insert(1, "N", n)
        robustness_frame.insert(2, "seed", seed)
        write_csv(f"results/robustness_K{k}.csv", robustness_frame)
        robustness_frames.append(robustness_frame)

        correlations = correlation_summary(memory["patterns"], memory["names"])
        correlation_frame = pd.DataFrame([
            {"K": k, "N": n, "pattern_i": pair["first"] + 1, "pattern_j": pair["second"] + 1,
             "name_i": pair["first_name"], "name_j": pair["second_name"],
             "correlation": pair["correlation"]}
            for pair in correlations["pairs"]
        ])
        write_csv(f"results/correlations_K{k}.csv", correlation_frame)
        correlation_frames.append(correlation_frame)

        # One reproducible trajectory per K for the energy plot.
        start, _ = add_bit_flip_noise(memory["patterns"][0], config["recall_noise_k"], seed=seed)
        trajectory = run_until_stable(
            memory["W"], start, patterns=memory["patterns"], target=memory["patterns"][0],
            max_sweeps=DEFAULT_MAX_SWEEPS, record_states=True,
        )
        energy_traces[k] = trajectory.energy_trace
        write_png(f"plots/energy_K{k}.png", visuals.energy_png(
            trajectory.energy_trace, title=f"Энергия · K={k}, шум k={config['recall_noise_k']}"
        ))
        write_png(f"plots/weights_K{k}.png", visuals.weight_png(memory["W"], title=f"W · K={k}, N={n}"))
        for index, (name, pattern) in enumerate(zip(names, patterns)):
            write_png(f"plots/pattern_K{k}_{index + 1}.png", visuals.grid_png(pattern, size, title=name))
        write_png(f"plots/basins_K{k}.png", visuals.bars_png(
            ["positive", "negative", "spurious", "cycle", "limit"],
            [basins["fractions"][key] for key in ("positive", "negative", "spurious", "cycle", "limit")],
            title=f"Бассейны · K={k}",
        ))
        write_png(f"plots/recall_K{k}.png", visuals.recall_png(recall["rows"], title=f"Восстановление · K={k}"))
        write_png(f"plots/robustness_K{k}.png", visuals.robustness_png(
            robustness["rows"], title=f"Шум весов · K={k}"
        ))
        if k > 1:
            write_png(f"plots/correlations_K{k}.png", visuals.correlation_png(
                correlations["matrix"], names, title=f"Корреляции · K={k}"
            ))

        baseline = next((row for row in robustness["rows"] if row["condition"] == "baseline"), {})
        rate_at_noise = next(
            (row for row in recall["rows"] if row["k"] == config["recall_noise_k"]),
            None,
        )
        compare_rows.append({
            "K": k, "N": n, "seed": seed, "trials": config["basin_trials"],
            "unique_memories": memory["unique_memories"],
            "stable_patterns": sum(1 for row in stable if row["stable"]),
            "max_abs_correlation": (
                correlations["max_abs_pair"]["abs_correlation"] if correlations["max_abs_pair"] else 0.0
            ),
            "basin_positive": basins["fractions"]["positive"],
            "basin_negative": basins["fractions"]["negative"],
            "basin_spurious": basins["fractions"]["spurious"],
            "basin_cycle": basins["fractions"]["cycle"],
            "basin_limit": basins["fractions"]["limit"],
            "unique_attractors": basins["unique_attractors"],
            "mean_basin_sweeps": basins.get("mean_sweeps"),
            "fixed_share": basins.get("fixed_share"),
            "recall_k": config["recall_noise_k"],
            "recall_rate_at_k": rate_at_noise["rate"] if rate_at_noise else None,
            "max_k_rate_95": recall["max_k_rate_95"],
            "max_k_all_success": recall["max_k_all_success"],
            "robustness_baseline_rate": baseline.get("rate"),
        })

    patterns_frame = pd.concat(patterns_rows, ignore_index=True)
    write_csv("data/patterns_wide.csv", patterns_frame)
    long_frames = []
    for k, memory in all_sets.items():
        frame = patterns_to_long_frame(memory["patterns"], memory["names"], size)
        frame["K"] = k
        long_frames.append(frame)
    write_csv("data/patterns.csv", pd.concat(long_frames, ignore_index=True))

    write_csv("results/stable_patterns.csv", stable_rows)
    trace_rows = []
    for k, trace in energy_traces.items():
        for update_index, energy_value in enumerate(trace):
            trace_rows.append({
                "K": k, "N": n, "seed": seed, "update_idx": update_index,
                "energy": float(energy_value),
            })
    write_csv("results/energy_trace.csv", trace_rows)
    dynamics = dynamics_comparison(size=size, noise_k=config["recall_noise_k"], seed=seed)
    write_csv("results/dynamics.csv", dynamics["rows"])
    compare_frame = write_csv("results/compare_k.csv", compare_rows)

    summary = {
        "generated_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        "config": config,
        "N": n,
        "K": config["k_values"],
        "elapsed_seconds": round(time.time() - started, 2),
        "compare": compare_rows,
        "stable_patterns": stable_rows,
        "source_limitations": [
            "PDF-журнал (стр. 49–53), lab8.doc и hopfield.rar отсутствуют в рабочей среде.",
            "Демонстрационные образы — собственный учебный набор, не вариант преподавателя.",
            "Для N=49 полный перебор 2^49 не выполнялся; бассейны оценены Monte Carlo.",
        ],
    }
    (HERE / "results" / "summary.json").write_text(
        json.dumps(json_safe(summary), ensure_ascii=False, indent=2), encoding="utf-8"
    )

    report = build_report(
        config=config, n=n, compare_frame=compare_frame, stable_rows=stable_rows,
        basin_frames=basin_frames, recall_frames=recall_frames,
        robustness_frames=robustness_frames, correlation_frames=correlation_frames,
        dynamics=dynamics, elapsed=time.time() - started,
    )
    (HERE / "report" / "report.md").write_text(report, encoding="utf-8")
    answers = ROOT / "seminar_playground" / "LAB08_ANSWERS.md"
    if answers.exists():
        (HERE / "report" / "answers.md").write_text(answers.read_text(encoding="utf-8"), encoding="utf-8")
    print(f"Done in {time.time() - started:.1f}s")
    return 0


def build_report(
    *,
    config: dict,
    n: int,
    compare_frame: pd.DataFrame,
    stable_rows: list[dict],
    basin_frames: list[pd.DataFrame],
    recall_frames: list[pd.DataFrame],
    robustness_frames: list[pd.DataFrame],
    correlation_frames: list[pd.DataFrame],
    dynamics: dict,
    elapsed: float,
) -> str:
    lines = [
        "# Отчёт · ЛР8 «Ассоциативная память. Сеть Хопфилда»",
        "",
        f"Сформирован: {datetime.now(timezone.utc).replace(microsecond=0).isoformat()}",
        "",
        "## Источник и ограничения",
        "",
        "PDF-журнал (стр. 49–53), `lab8.doc` и `hopfield.rar` в рабочей среде **отсутствуют**. "
        "Демонстрационный набор образов — собственный учебный набор Playground, не вариант "
        "преподавателя. Формулы — общепринятая теория сети Хопфилда. При появлении оригинальных "
        "образов их можно загрузить через CSV/JSON без изменения ядра.",
        "",
        f"Конфигурация: N={n}, K={config['k_values']}, seed={config['seed']}, "
        f"basin_trials={config['basin_trials']}, recall_trials={config['recall_trials']}, "
        f"robustness_trials={config['robustness_trials']}, "
        f"weight_noise_levels={config['weight_noise_levels']}.",
        "Доли бассейнов — Monte Carlo; для N=49 полный перебор 2^49 не выполнялся.",
        "",
        "## Сводная таблица",
        "",
        md_table(compare_frame),
        "",
        "## Устойчивость эталонов",
        "",
        "Проверяется каждый эталон отдельно; при перегрузке не все они обязаны быть неподвижными.",
        "",
        md_table(pd.DataFrame(stable_rows)),
        "",
        "## Динамика",
        "",
        md_table(pd.DataFrame(dynamics["rows"])),
        "",
    ]
    for k in config["k_values"]:
        lines += [f"## K={k}", ""]
        lines += ["### Бассейны", "", md_table(basin_frames[config["k_values"].index(k)]), ""]
        lines += ["### Восстановление при шуме", "", md_table(recall_frames[config["k_values"].index(k)]), ""]
        lines += ["### Шум весов", "", md_table(robustness_frames[config["k_values"].index(k)]), ""]
        lines += ["### Корреляции", "", md_table(correlation_frames[config["k_values"].index(k)]), ""]
        lines += [
            f"![Энергия K={k}](../plots/energy_K{k}.png)",
            "",
            f"![Бассейны K={k}](../plots/basins_K{k}.png)",
            "",
            f"![Восстановление K={k}](../plots/recall_K{k}.png)",
            "",
            f"![Шум весов K={k}](../plots/robustness_K{k}.png)",
            "",
        ]
    lines += [
        "## Что можно утверждать по этим данным",
        "",
        "- Все числа получены запуском `run_all.py`; они воспроизводимы при тех же N, K, seed, "
        "trials и политике обновления.",
        "- Различия K=1,3,7 относятся к этим наборам и этому seed; это не универсальный закон.",
        "- Для неканонических матриц (шум без симметрии/диагонали) теорема о невозрастании "
        "энергии не применяется; в таблицах есть отдельные условия.",
        "- «Гарантированного k» нет: восстановление оценено статистически, а не полным перебором "
        "всех искажений.",
        "",
        f"Время выполнения: {elapsed:.1f} с.",
        "",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    raise SystemExit(main())
