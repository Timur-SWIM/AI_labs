"""Data-driven Plotly and Matplotlib visuals for Lab 08.

Every figure is built from the arrays currently in the session; there are no
pre-rendered "result" pictures.  Plotly is used for interactive browser charts.
Matplotlib (already a project dependency) produces PNG bytes for the ZIP report
without adding kaleido or any other heavy dependency.
"""
from __future__ import annotations

import io
from typing import Any, Iterable, Sequence

import numpy as np
import plotly.graph_objects as go
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from plotly.subplots import make_subplots

POSITIVE_COLOR = "#1d4ed8"
NEGATIVE_COLOR = "#f1f5f9"
OUTLINE_CHANGED = "#ea580c"
OUTLINE_NOISE = "#dc2626"
TEXT_DARK = "#0f172a"


def _grid_values(state: Any, size: int) -> np.ndarray:
    vector = np.asarray(state, dtype=np.int8).reshape(-1)
    if vector.size != size * size:
        raise ValueError("state length does not match the grid size")
    return vector.reshape(size, size)


def _cell_annotations(figure: go.Figure, values: np.ndarray, *, show_values: bool, font_size: int) -> None:
    if not show_values:
        return
    size = values.shape[0]
    for row in range(size):
        for column in range(size):
            positive = values[row, column] > 0
            figure.add_annotation(
                x=column,
                y=row,
                text="+1" if positive else "−1",
                showarrow=False,
                font=dict(color="#ffffff" if positive else TEXT_DARK, size=font_size),
            )


def _outline_shapes(figure: go.Figure, values: np.ndarray, indices: Iterable[int], color: str, width: int = 3) -> None:
    size = values.shape[1]
    for index in indices:
        row, column = divmod(int(index), size)
        figure.add_shape(
            type="rect",
            x0=column - 0.5,
            x1=column + 0.5,
            y0=row - 0.5,
            y1=row + 0.5,
            line=dict(color=color, width=width),
            fillcolor="rgba(0,0,0,0)",
            layer="above",
        )


def grid_figure(
    state: Any,
    size: int,
    *,
    title: str = "",
    outline: Iterable[int] | None = None,
    outline_color: str = OUTLINE_CHANGED,
    show_values: bool = True,
    height: int | None = None,
) -> go.Figure:
    """One bipolar cell grid with explicit +1/−1 labels and outlines."""
    values = _grid_values(state, int(size))
    figure = go.Figure(
        go.Heatmap(
            z=values.astype(float),
            zmin=-1,
            zmax=1,
            colorscale=[[0.0, NEGATIVE_COLOR], [1.0, POSITIVE_COLOR]],
            showscale=False,
            xgap=1,
            ygap=1,
            hovertemplate="строка %{y}, столбец %{x}<br>значение %{z}<extra></extra>",
        )
    )
    _cell_annotations(figure, values, show_values=show_values, font_size=14 if size <= 7 else 10)
    if outline:
        _outline_shapes(figure, values, outline, outline_color)
    figure.update_layout(
        title=dict(text=title, font=dict(size=15)),
        height=height or (360 if size <= 7 else 420),
        margin=dict(l=10, r=10, t=42 if title else 10, b=10),
        xaxis=dict(visible=False, constrain="domain"),
        yaxis=dict(visible=False, autorange="reversed", scaleanchor="x", constrain="domain"),
        plot_bgcolor="white",
        paper_bgcolor="white",
        showlegend=False,
    )
    return figure


def compare_states_figure(
    states: Sequence[Any],
    titles: Sequence[str],
    size: int,
    *,
    highlight: Sequence[Sequence[int]] | None = None,
    vertical: bool = False,
) -> go.Figure:
    """Three-state comparison (reference / noisy / current) in one figure."""
    if len(states) != len(titles):
        raise ValueError("states and titles must have equal length")
    columns = len(states)
    rows = 1
    if vertical:
        rows, columns = columns, 1
    figure = make_subplots(
        rows=rows,
        cols=columns,
        subplot_titles=list(titles),
        horizontal_spacing=0.04 if not vertical else 0.02,
        vertical_spacing=0.08 if vertical else 0.04,
    )
    for index, state in enumerate(states):
        row = index + 1 if vertical else 1
        column = 1 if vertical else index + 1
        values = _grid_values(state, int(size))
        figure.add_trace(
            go.Heatmap(
                z=values.astype(float),
                zmin=-1,
                zmax=1,
                colorscale=[[0.0, NEGATIVE_COLOR], [1.0, POSITIVE_COLOR]],
                showscale=False,
                xgap=1,
                ygap=1,
                hoverinfo="skip",
                showlegend=False,
            ),
            row=row,
            col=column,
        )
        if highlight is not None and index < len(highlight):
            for pixel in highlight[index]:
                pixel_row, pixel_column = divmod(int(pixel), int(size))
                figure.add_shape(
                    type="rect",
                    x0=pixel_column - 0.5,
                    x1=pixel_column + 0.5,
                    y0=pixel_row - 0.5,
                    y1=pixel_row + 0.5,
                    line=dict(color=OUTLINE_CHANGED, width=3),
                    fillcolor="rgba(0,0,0,0)",
                    layer="above",
                    row=row,
                    col=column,
                )
    figure.update_xaxes(visible=False)
    figure.update_yaxes(visible=False, autorange="reversed")
    figure.update_layout(
        height=260 if not vertical else 720,
        margin=dict(l=10, r=10, t=40, b=10),
        plot_bgcolor="white",
        paper_bgcolor="white",
    )
    for annotation in figure.layout.annotations[: len(states)]:
        annotation.font.size = 13
    return figure


def energy_figure(trace: Sequence[float], *, current_index: int | None = None, height: int = 340) -> go.Figure:
    values = np.asarray(list(trace), dtype=float)
    if values.size == 0:
        return go.Figure().update_layout(title="Энергия появится после первого обновления", height=height)
    x = np.arange(values.size)
    figure = go.Figure(
        go.Scatter(x=x, y=values, mode="lines+markers", name="Энергия E", line=dict(color="#0f766e", width=2),
                   marker=dict(size=5))
    )
    if current_index is not None:
        index = int(np.clip(current_index, 0, values.size - 1))
        figure.add_trace(go.Scatter(x=[index], y=[values[index]], mode="markers", name="Текущий кадр",
                                    marker=dict(size=12, color=OUTLINE_CHANGED, symbol="circle-open")))
        figure.add_vline(x=index, line_dash="dot", line_color="#94a3b8")
    figure.update_layout(
        title="Энергия E от числа опросов",
        xaxis_title="Опросы (микро-обновления)",
        yaxis_title="E",
        height=height,
        margin=dict(l=10, r=10, t=40, b=10),
        showlegend=False,
    )
    return figure


def frame_strip_figure(states: Sequence[Any], size: int, *, max_frames: int = 400) -> go.Figure:
    if not states:
        return go.Figure().update_layout(title="Кадры появятся после первых обновлений", height=240)
    matrix = np.asarray(states, dtype=np.int8)
    if matrix.ndim != 2 or matrix.shape[1] != size * size:
        raise ValueError("states do not match the grid size")
    if matrix.shape[0] > max_frames:
        indices = np.linspace(0, matrix.shape[0] - 1, max_frames).astype(int)
        matrix = matrix[indices]
    return go.Figure(
        go.Heatmap(
            z=matrix.astype(float),
            zmin=-1,
            zmax=1,
            colorscale=[[0.0, NEGATIVE_COLOR], [1.0, POSITIVE_COLOR]],
            colorbar=dict(title="s", tickvals=[-1, 1], ticktext=["−1", "+1"]),
            hovertemplate="обновление %{y}, пиксель %{x}<extra></extra>",
        )
    ).update_layout(
        title="Лента кадров: состояние по времени (каждый ряд — один кадр)",
        xaxis_title="Пиксель",
        yaxis_title="Кадр",
        height=300,
        margin=dict(l=10, r=10, t=40, b=10),
    )


def weight_heatmap(W: Any, *, title: str = "Матрица связей W", height: int = 430) -> go.Figure:
    weights = np.asarray(W, dtype=float)
    limit = float(np.max(np.abs(weights))) if weights.size else 1.0
    limit = limit if limit > 0 else 1.0
    return go.Figure(
        go.Heatmap(z=weights, zmin=-limit, zmax=limit, colorscale="RdBu", zmid=0,
                   colorbar=dict(title="W"))
    ).update_layout(title=title, height=height, margin=dict(l=10, r=10, t=40, b=10),
                    xaxis_title="нейрон j", yaxis_title="нейрон i")


def delta_weight_heatmap(delta: Any, *, title: str = "Возмущение ΔW", height: int = 360) -> go.Figure:
    values = np.asarray(delta, dtype=float)
    limit = float(np.max(np.abs(values))) if values.size else 1.0
    limit = limit if limit > 0 else 1.0
    return go.Figure(
        go.Heatmap(z=values, zmin=-limit, zmax=limit, colorscale="RdBu", zmid=0,
                   colorbar=dict(title="ΔW"))
    ).update_layout(title=title, height=height, margin=dict(l=10, r=10, t=40, b=10))


def basin_bar_figure(fractions: dict, *, title: str = "Доли исходов") -> go.Figure:
    labels = [("positive", "Позитив"), ("negative", "Негатив"), ("spurious", "Ложная память"),
              ("cycle", "Цикл"), ("limit", "Лимит")]
    keys = [key for key, _ in labels]
    values = [float(fractions.get(key, 0.0)) for key in keys]
    figure = go.Figure(go.Bar(x=[label for _, label in labels], y=values,
                              marker_color=["#16a34a", "#2563eb", "#dc2626", "#d97706", "#64748b"],
                              text=[f"{value:.1%}" for value in values], textposition="outside"))
    figure.update_layout(title=title, yaxis_title="Доля стартов", yaxis_range=[0, max(0.05, max(values) * 1.2)],
                         height=360, margin=dict(l=10, r=10, t=40, b=10))
    return figure


def correlation_heatmap(correlations: Any, names: Sequence[str], *, title: str = "Корреляции эталонов") -> go.Figure:
    values = np.asarray(correlations, dtype=float)
    return go.Figure(
        go.Heatmap(z=values, zmin=-1, zmax=1, colorscale="RdBu", zmid=0,
                   x=list(names), y=list(names), text=np.round(values, 2), texttemplate="%{text}",
                   colorbar=dict(title="corr"))
    ).update_layout(title=title, height=420, margin=dict(l=10, r=10, t=40, b=10))


def recall_figure(rows: Sequence[dict], *, title: str = "Восстановление при шуме пикселей") -> go.Figure:
    if not rows:
        return go.Figure().update_layout(title="Нет данных", height=360)
    # x-axis is Hamming noise k; the percent is available in the hover text.
    x = [row["k"] for row in rows]
    rates = [row["rate"] for row in rows]
    spurious = [row.get("spurious", 0) / max(1, row["trials"]) for row in rows]
    negative = [row.get("negative", 0) / max(1, row["trials"]) for row in rows]
    figure = go.Figure()
    figure.add_trace(go.Scatter(x=x, y=rates, mode="lines+markers", name="Точное восстановление",
                                line=dict(color="#16a34a", width=2)))
    figure.add_trace(go.Scatter(x=x, y=negative, mode="lines", name="Ушло в негатив",
                                line=dict(color="#2563eb", dash="dot")))
    figure.add_trace(go.Scatter(x=x, y=spurious, mode="lines", name="Ложная память",
                                line=dict(color="#dc2626", dash="dash")))
    figure.update_layout(title=title, xaxis_title="Перевёрнуто k бит", yaxis_title="Доля",
                         yaxis_range=[0, 1.02], height=380, margin=dict(l=10, r=10, t=40, b=10))
    return figure


def robustness_figure(rows: Sequence[dict], *, title: str = "Устойчивость к шуму весов") -> go.Figure:
    if not rows:
        return go.Figure().update_layout(title="Нет данных", height=380)
    figure = go.Figure()
    labels = {
        "baseline": "Базовая W",
        "noise_symmetry_zero": "Шум + симметрия + diag=0",
        "noise_zero": "Шум + diag=0",
        "noise_symmetry": "Шум + симметрия",
        "noise_only": "Шум без гарантий",
    }
    colors = {"baseline": "#0f172a", "noise_symmetry_zero": "#16a34a",
              "noise_zero": "#2563eb", "noise_symmetry": "#d97706", "noise_only": "#dc2626"}
    for condition in labels:
        subset = [row for row in rows if row["condition"] == condition]
        if not subset:
            continue
        subset.sort(key=lambda row: row.get("noise_level", row.get("weight_noise_level", 0.0)))
        figure.add_trace(go.Scatter(
            x=[row.get("noise_level", row.get("weight_noise_level", 0.0)) for row in subset],
            y=[row["rate"] for row in subset],
            mode="lines+markers",
            name=labels[condition],
            line=dict(color=colors[condition]),
        ))
    figure.update_layout(title=title, xaxis_title="Относительный шум W", yaxis_title="Доля успешных",
                         yaxis_range=[0, 1.02], height=400, margin=dict(l=10, r=10, t=40, b=10))
    return figure


def load_comparison_figure(rows: Sequence[dict], *, title: str = "Сравнение K=1,3,7") -> go.Figure:
    if not rows:
        return go.Figure().update_layout(title="Нет данных", height=380)
    k = [str(row["K"]) for row in rows]
    figure = go.Figure()
    for key, label, color in (
        ("stable_share", "Устойчивые эталоны", "#16a34a"),
        ("basin_positive", "Доля позитива", "#2563eb"),
        ("basin_spurious", "Доля ложной памяти", "#dc2626"),
        ("basin_cycle", "Доля цикла", "#d97706"),
        ("basin_limit", "Доля лимита", "#64748b"),
    ):
        figure.add_trace(go.Bar(x=k, y=[row.get(key, 0) for row in rows], name=label, marker_color=color))
    figure.update_layout(title=title, xaxis_title="K — число эталонов", yaxis_title="Доля",
                         barmode="group", height=420, margin=dict(l=10, r=10, t=40, b=10))
    return figure


def dynamics_comparison_figure(rows: Sequence[dict], *, title: str = "Старты и энергии") -> go.Figure:
    if not rows:
        return go.Figure().update_layout(title="Нет данных", height=360)
    figure = go.Figure()
    for start in ("позитив", "негатив", "случайный", "шум"):
        subset = [row for row in rows if row["start"] == start]
        if not subset:
            continue
        figure.add_trace(go.Scatter(
            x=[row["K"] for row in subset], y=[row["final_energy"] for row in subset],
            mode="markers+lines", name=start,
            text=[row["status"] for row in subset],
        ))
    figure.update_layout(title=title, xaxis_title="K", yaxis_title="Конечная энергия",
                         height=380, margin=dict(l=10, r=10, t=40, b=10))
    return figure


# ---------------------------------------------------------------------------
# Matplotlib PNG bytes for the export package
# ---------------------------------------------------------------------------
def _png_bytes(figure: Figure) -> bytes:
    buffer = io.BytesIO()
    FigureCanvasAgg(figure)
    figure.savefig(buffer, format="png", dpi=150, bbox_inches="tight", facecolor="white")
    return buffer.getvalue()


def grid_png(state: Any, size: int, *, title: str = "", dpi: int = 150) -> bytes:
    values = _grid_values(state, int(size))
    figure = Figure(figsize=(4.2, 4.2), dpi=dpi)
    axis = figure.add_subplot(111)
    axis.imshow(values, cmap="Blues", vmin=-1.4, vmax=1.4, interpolation="nearest")
    for row in range(int(size)):
        for column in range(int(size)):
            positive = values[row, column] > 0
            axis.text(column, row, "+1" if positive else "−1", ha="center", va="center",
                      fontsize=7 if size > 7 else 8, color="white" if positive else "#0f172a")
    axis.set_xticks(np.arange(-0.5, size, 1), minor=True)
    axis.set_yticks(np.arange(-0.5, size, 1), minor=True)
    axis.grid(which="minor", color="white", linewidth=0.8)
    axis.tick_params(which="both", bottom=False, left=False, labelbottom=False, labelleft=False)
    if title:
        axis.set_title(title, fontsize=10)
    return _png_bytes(figure)


def comparison_png(states: Sequence[Any], titles: Sequence[str], size: int, *, dpi: int = 150) -> bytes:
    count = len(states)
    figure = Figure(figsize=(4.0 * count, 4.0), dpi=dpi)
    for index, (state, title) in enumerate(zip(states, titles)):
        axis = figure.add_subplot(1, count, index + 1)
        values = _grid_values(state, int(size))
        axis.imshow(values, cmap="Blues", vmin=-1.4, vmax=1.4, interpolation="nearest")
        axis.set_title(title, fontsize=10)
        axis.tick_params(which="both", bottom=False, left=False, labelbottom=False, labelleft=False)
    return _png_bytes(figure)


def energy_png(trace: Sequence[float], *, title: str = "Энергия", dpi: int = 150) -> bytes:
    figure = Figure(figsize=(7.0, 3.6), dpi=dpi)
    axis = figure.add_subplot(111)
    values = np.asarray(list(trace), dtype=float)
    axis.plot(np.arange(values.size), values, marker="o", markersize=2.5, color="#0f766e")
    axis.set_title(title, fontsize=10)
    axis.set_xlabel("Опросы")
    axis.set_ylabel("E")
    axis.grid(alpha=0.25)
    return _png_bytes(figure)


def bars_png(labels: Sequence[str], values: Sequence[float], *, title: str = "", dpi: int = 150) -> bytes:
    figure = Figure(figsize=(7.0, 3.6), dpi=dpi)
    axis = figure.add_subplot(111)
    axis.bar(list(labels), list(values), color="#2563eb")
    axis.set_title(title, fontsize=10)
    axis.set_ylim(0, 1.02)
    axis.grid(axis="y", alpha=0.25)
    return _png_bytes(figure)


def heatmap_png(matrix: Any, *, title: str = "", dpi: int = 150) -> bytes:
    figure = Figure(figsize=(5.2, 4.6), dpi=dpi)
    axis = figure.add_subplot(111)
    image = axis.imshow(np.asarray(matrix, dtype=float), cmap="RdBu", vmin=-1, vmax=1)
    figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    axis.set_title(title, fontsize=10)
    return _png_bytes(figure)


def weight_png(W: Any, *, title: str = "Матрица W", dpi: int = 150) -> bytes:
    matrix = np.asarray(W, dtype=float)
    limit = float(np.max(np.abs(matrix))) or 1.0
    figure = Figure(figsize=(5.4, 4.8), dpi=dpi)
    axis = figure.add_subplot(111)
    image = axis.imshow(matrix, cmap="RdBu", vmin=-limit, vmax=limit)
    figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    axis.set_title(title, fontsize=10)
    return _png_bytes(figure)


def recall_png(rows: Sequence[dict], *, title: str = "Восстановление при шуме", dpi: int = 150) -> bytes:
    figure = Figure(figsize=(7.0, 3.8), dpi=dpi)
    axis = figure.add_subplot(111)
    if rows:
        axis.plot([row["k"] for row in rows], [row["rate"] for row in rows], marker="o",
                  color="#16a34a", label="точное восстановление")
        axis.plot([row["k"] for row in rows],
                  [row.get("spurious", 0) / max(1, row["trials"]) for row in rows],
                  linestyle="--", color="#dc2626", label="ложная память")
        axis.set_ylim(-0.02, 1.02)
    axis.set_xlabel("k — перевёрнуто бит")
    axis.set_ylabel("доля")
    axis.set_title(title, fontsize=10)
    axis.grid(alpha=0.25)
    axis.legend(fontsize=8)
    return _png_bytes(figure)


def robustness_png(rows: Sequence[dict], *, title: str = "Шум весов", dpi: int = 150) -> bytes:
    figure = Figure(figsize=(7.0, 3.8), dpi=dpi)
    axis = figure.add_subplot(111)
    for condition in ("baseline", "noise_symmetry_zero", "noise_zero", "noise_symmetry", "noise_only"):
        subset = sorted((row for row in rows if row["condition"] == condition),
                        key=lambda row: row.get("noise_level", row.get("weight_noise_level", 0.0)))
        if subset:
            axis.plot([row.get("noise_level", row.get("weight_noise_level", 0.0)) for row in subset],
                      [row["rate"] for row in subset],
                      marker="o", label=condition)
    axis.set_xlabel("относительный шум W")
    axis.set_ylabel("доля успешных")
    axis.set_ylim(-0.02, 1.02)
    axis.set_title(title, fontsize=10)
    axis.grid(alpha=0.25)
    axis.legend(fontsize=7)
    return _png_bytes(figure)


def correlation_png(matrix: Any, names: Sequence[str], *, title: str = "Корреляции", dpi: int = 150) -> bytes:
    values = np.asarray(matrix, dtype=float)
    figure = Figure(figsize=(5.8, 4.8), dpi=dpi)
    axis = figure.add_subplot(111)
    image = axis.imshow(values, cmap="RdBu", vmin=-1, vmax=1)
    axis.set_xticks(range(len(names)), list(names), rotation=45, ha="right", fontsize=8)
    axis.set_yticks(range(len(names)), list(names), fontsize=8)
    figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    axis.set_title(title, fontsize=10)
    return _png_bytes(figure)
