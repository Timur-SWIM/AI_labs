"""Ready-made and user-supplied bipolar patterns for Lab 08.

The demo library is a *self-declared teaching set*, not the variant from the
unavailable lab manual.  It is generated procedurally at several fixed grid
sizes so every experiment keeps one constant N.  Each cell is ``+1`` or ``-1``;
the UI maps those values to two colours and shows the sign explicitly.
"""
from __future__ import annotations

import hashlib
import io
import json
from typing import Any, Iterable, Sequence

import numpy as np
import pandas as pd

from .lab08_hopfield import as_patterns

GRID_SIZES = (4, 5, 7)
DEFAULT_GRID_SIZE = 7
MAX_CUSTOM_PATTERNS = 7
PATTERN_HASH_VERSION = "bipolar-patterns-v1"

# Order matters: K=1 uses the first pattern, K=3 the first three, K=7 all seven.
PATTERN_SHAPES: tuple[tuple[str, str], ...] = (
    ("cross", "Крест"),
    ("frame", "Рамка"),
    ("letter_T", "Буква Т"),
    ("letter_L", "Буква L"),
    ("letter_X", "Крест X"),
    ("diamond", "Ромб"),
    ("corners", "Уголки"),
)


def _shape_mask(name: str, size: int) -> np.ndarray:
    rows, cols = np.indices((size, size))
    middle = (size - 1) // 2
    if name == "cross":
        mask = (rows == middle) | (cols == middle)
    elif name == "frame":
        mask = (rows == 0) | (rows == size - 1) | (cols == 0) | (cols == size - 1)
    elif name == "letter_T":
        mask = (rows == 0) | (cols == middle)
    elif name == "letter_L":
        mask = (cols == 0) | (rows == size - 1)
    elif name == "letter_X":
        mask = (rows == cols) | (rows + cols == size - 1)
    elif name == "diamond":
        mask = (np.abs(rows - middle) + np.abs(cols - middle)) <= middle
    elif name == "corners":
        block = 1 if size <= 5 else 2
        mask = (
            ((rows < block) & (cols < block))
            | ((rows < block) & (cols >= size - block))
            | ((rows >= size - block) & (cols < block))
            | ((rows >= size - block) & (cols >= size - block))
        )
    else:
        raise ValueError(f"unknown demo shape: {name}")
    return mask


def shape_pattern(name: str, size: int = DEFAULT_GRID_SIZE) -> np.ndarray:
    """Return a single procedural demo pattern as a flat bipolar vector."""
    if size not in GRID_SIZES:
        raise ValueError(f"size must be one of {GRID_SIZES}")
    mask = _shape_mask(name, size)
    return np.where(mask, np.int8(1), np.int8(-1)).reshape(-1)


def pattern_names() -> list[str]:
    return [shape_id for shape_id, _ in PATTERN_SHAPES]


def pattern_labels() -> dict[str, str]:
    return dict(PATTERN_SHAPES)


def make_pattern_set(k: int, size: int = DEFAULT_GRID_SIZE) -> tuple[list[str], np.ndarray]:
    """Return ``(names, patterns)`` for K = 1, 3 or 7 at one fixed size."""
    k = int(k)
    if k not in (1, 3, 7):
        raise ValueError("the demo library supports K = 1, 3 or 7")
    if k > len(PATTERN_SHAPES):
        raise ValueError("not enough demo shapes")
    labels = pattern_labels()
    chosen = PATTERN_SHAPES[:k]
    names = [labels[shape_id] for shape_id, _ in chosen]
    patterns = np.vstack([shape_pattern(shape_id, size) for shape_id, _ in chosen])
    return names, patterns.astype(np.int8, copy=False)


def default_patterns(size: int = DEFAULT_GRID_SIZE) -> tuple[list[str], np.ndarray]:
    return make_pattern_set(3, size)


def validate_patterns(
    patterns: Any,
    names: Sequence[str] | None = None,
    *,
    expected_n: int | None = None,
) -> tuple[list[str], np.ndarray]:
    """Validate a pattern matrix and return clean names plus ``int8`` data."""
    matrix = as_patterns(patterns)
    if expected_n is not None and matrix.shape[1] != int(expected_n):
        raise ValueError(f"expected N={expected_n}, got N={matrix.shape[1]}")
    if names is None:
        clean_names = [f"Образ {index + 1}" for index in range(matrix.shape[0])]
    else:
        clean_names = [str(name).strip() for name in names]
        if len(clean_names) != matrix.shape[0]:
            raise ValueError("names length must match the number of patterns")
        if any(not name for name in clean_names):
            raise ValueError("pattern names must not be empty")
    return clean_names, matrix


def pattern_library_hash(patterns: Any) -> str:
    """Stable SHA-256 fingerprint of the bipolar pattern library."""
    matrix = as_patterns(patterns)
    payload = PATTERN_HASH_VERSION.encode("ascii") + b"|" + matrix.shape[0].to_bytes(4, "big")
    payload += matrix.shape[1].to_bytes(4, "big") + matrix.astype(np.int8).tobytes()
    return hashlib.sha256(payload).hexdigest()


def pattern_diagnostics(patterns: Any, names: Sequence[str] | None = None) -> dict:
    """Duplicates, antipodal pairs, correlations and capacity warnings."""
    labels, matrix = validate_patterns(patterns, names)
    k, n = matrix.shape
    corr = (matrix.astype(float) @ matrix.astype(float).T) / n
    pairs = []
    for first in range(k):
        for second in range(first + 1, k):
            pairs.append({
                "first": first,
                "second": second,
                "first_name": labels[first],
                "second_name": labels[second],
                "correlation": float(corr[first, second]),
            })
    duplicates = [pair for pair in pairs if pair["correlation"] >= 1.0 - 1e-9]
    antipodal = [pair for pair in pairs if pair["correlation"] <= -1.0 + 1e-9]
    max_pair = max(pairs, key=lambda item: item["correlation"]) if pairs else None
    min_pair = min(pairs, key=lambda item: item["correlation"]) if pairs else None
    max_abs_pair = max(pairs, key=lambda item: abs(item["correlation"])) if pairs else None
    # Classical Hopfield capacity is about 0.138 * N memories.  This is a
    # heuristic reference, not a guarantee for a particular correlated set.
    capacity_reference = 0.138 * n
    warnings: list[str] = []
    if duplicates:
        warnings.append("Есть совпадающие образы: они не создают новых независимых воспоминаний.")
    if antipodal:
        warnings.append("Есть пара xi и -xi: в стандартной сети это одно воспоминание с точностью до знака.")
    if k > capacity_reference:
        warnings.append(
            f"K={k} выше классического ориентира ёмкости 0.138·N≈{capacity_reference:.1f}: "
            "возможны ложные аттракторы и потеря устойчивости эталонов."
        )
    if max_abs_pair and max_abs_pair["correlation"] > 0.5 and not duplicates and not antipodal:
        warnings.append("Сильная корреляция эталонов (>0.5) повышает риск смешанных состояний.")
    return {
        "N": n,
        "K": k,
        "names": labels,
        "duplicate_pairs": duplicates,
        "antipodal_pairs": antipodal,
        "max_pair": max_pair,
        "min_pair": min_pair,
        "max_abs_pair": max_abs_pair,
        "correlations": corr.astype(float).tolist(),
        "unique_memories": int(len(_unique_up_to_sign(matrix))),
        "capacity_reference": float(capacity_reference),
        "warnings": warnings,
    }


def _unique_up_to_sign(matrix: np.ndarray) -> list[np.ndarray]:
    seen: set[tuple[int, ...]] = set()
    unique: list[np.ndarray] = []
    for row in matrix:
        key = tuple(int(value) for value in row)
        if key in seen or tuple(-value for value in key) in seen:
            continue
        seen.add(key)
        unique.append(row)
    return unique


def patterns_to_wide_frame(patterns: Any, names: Sequence[str] | None = None) -> pd.DataFrame:
    labels, matrix = validate_patterns(patterns, names)
    columns = [f"p{index + 1}" for index in range(matrix.shape[1])]
    frame = pd.DataFrame(matrix, columns=columns)
    frame.insert(0, "name", labels)
    frame.insert(0, "pattern_index", range(len(labels)))
    return frame


def patterns_to_long_frame(patterns: Any, names: Sequence[str] | None = None, size: int | None = None) -> pd.DataFrame:
    labels, matrix = validate_patterns(patterns, names)
    n = matrix.shape[1]
    grid = int(size) if size is not None else int(round(n ** 0.5))
    rows = []
    for index, (label, pattern) in enumerate(zip(labels, matrix)):
        for pixel, value in enumerate(pattern):
            rows.append({
                "pattern_index": index,
                "pattern": label,
                "pixel": pixel,
                "row": pixel // grid,
                "col": pixel % grid,
                "value": int(value),
                "K": matrix.shape[0],
                "N": n,
            })
    return pd.DataFrame(rows)


def states_to_frame(states: Iterable[Any], *, prefix: str = "s") -> pd.DataFrame:
    matrix = np.asarray(list(states), dtype=np.int8)
    if matrix.ndim != 2:
        raise ValueError("states must be a sequence of equal-length vectors")
    return pd.DataFrame(matrix, columns=[f"{prefix}{index + 1}" for index in range(matrix.shape[1])])


def pattern_grid_ascii(pattern: Any, size: int | None = None) -> str:
    """Render one pattern as text (``#`` = +1, ``.`` = -1)."""
    vector = np.asarray(pattern).reshape(-1)
    grid = int(size) if size is not None else int(round(vector.size ** 0.5))
    if grid * grid != vector.size:
        raise ValueError("pattern length is not a square grid")
    symbols = np.where(vector.reshape(grid, grid) > 0, "#", ".")
    return "\n".join("".join(row) for row in symbols)


def _parse_bipolar(value: Any) -> int:
    if isinstance(value, str):
        text = value.strip()
        if text in ("+1", "1", "+", "#", "True", "true", "истина"):
            return 1
        if text in ("-1", "−1", "-", ".", "False", "false", "ложь"):
            return -1
        raise ValueError(f"not a bipolar value: {value!r}")
    number = int(value)
    if number not in (-1, 1):
        raise ValueError(f"not a bipolar value: {value!r}")
    return number


def parse_patterns_json(payload: bytes | str) -> tuple[list[str], np.ndarray]:
    """Parse a user JSON file in one of several forgiving layouts."""
    if isinstance(payload, bytes):
        try:
            text = payload.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise ValueError("JSON must be UTF-8") from exc
    else:
        text = payload
    if len(text.encode("utf-8")) > 1_000_000:
        raise ValueError("JSON file is too large (limit 1 MB)")
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid JSON: {exc}") from exc
    names: list[str] | None = None
    rows: Any
    if isinstance(data, dict):
        rows = data.get("patterns") or data.get("vectors") or data.get("data")
        if rows is None:
            raise ValueError("JSON object must contain 'patterns'")
        raw_names = data.get("names")
        if raw_names is not None:
            names = [str(name) for name in raw_names]
    elif isinstance(data, list):
        rows = data
    else:
        raise ValueError("JSON must be a list or an object with 'patterns'")
    if not isinstance(rows, list):
        raise ValueError("'patterns' must be a list")
    matrix: list[list[int]] = []
    for item in rows:
        if isinstance(item, dict):
            pixels = item.get("pixels") or item.get("values") or item.get("pattern")
            if pixels is None:
                raise ValueError("pattern object needs 'pixels'")
            if item.get("name") and names is None:
                names = []
            matrix.append([_parse_bipolar(value) for value in pixels])
        elif isinstance(item, list):
            matrix.append([_parse_bipolar(value) for value in item])
        else:
            raise ValueError("each pattern must be a list or an object")
    if not matrix:
        raise ValueError("no patterns found")
    return validate_patterns(np.asarray(matrix, dtype=np.int8), names)


def parse_patterns_csv(payload: bytes | str) -> tuple[list[str], np.ndarray]:
    """Parse wide (one pattern per row) or long (pattern/pixel/value) CSV."""
    if isinstance(payload, bytes):
        try:
            text = payload.decode("utf-8-sig")
        except UnicodeDecodeError:
            try:
                text = payload.decode("cp1251")
            except UnicodeDecodeError as exc:
                raise ValueError("CSV must be UTF-8 or CP1251") from exc
    else:
        text = payload
    if len(text.encode("utf-8")) > 1_000_000:
        raise ValueError("CSV file is too large (limit 1 MB)")
    stripped = text.strip()
    if not stripped:
        raise ValueError("CSV is empty")
    first_line = stripped.splitlines()[0]
    delimiter = "\t" if "\t" in first_line else (";" if ";" in first_line and "," not in first_line else ",")
    try:
        frame = pd.read_csv(io.StringIO(text), sep=delimiter)
    except Exception as exc:  # pandas raises several parser types
        raise ValueError(f"cannot read CSV: {exc}") from exc
    if frame.empty:
        raise ValueError("CSV contains no data rows")
    lower = {str(column).strip().lower(): column for column in frame.columns}
    long_value = next((lower[key] for key in ("value", "pixel_value", "sign") if key in lower), None)
    long_pixel = next((lower[key] for key in ("pixel", "pixel_index", "index") if key in lower), None)
    long_pattern = next((lower[key] for key in ("pattern", "pattern_name", "name", "образ") if key in lower), None)
    if long_value is not None and long_pixel is not None:
        if long_pattern is None:
            frame["_pattern"] = "Образ 1"
            long_pattern = "_pattern"
        grouped: list[tuple[str, list[int]]] = []
        for label, part in frame.groupby(long_pattern, sort=False):
            part = part.sort_values(long_pixel)
            values = [_parse_bipolar(value) for value in part[long_value].tolist()]
            grouped.append((str(label), values))
        lengths = {len(values) for _, values in grouped}
        if len(lengths) != 1:
            raise ValueError("all long-format patterns must have the same number of pixels")
        names = [label for label, _ in grouped]
        matrix = np.asarray([values for _, values in grouped], dtype=np.int8)
        return validate_patterns(matrix, names)
    # Wide format: ignore obvious metadata columns, parse all remaining rows.
    pixel_columns = []
    for column in frame.columns:
        key = str(column).strip().lower()
        if key in ("name", "pattern", "pattern_name", "pattern_index", "k", "n"):
            continue
        values = frame[column]
        if values.map(lambda value: _is_bipolar_like(value)).all():
            pixel_columns.append(column)
    if not pixel_columns:
        raise ValueError("CSV must contain bipolar columns (-1/+1)")
    matrix = np.asarray(
        [[_parse_bipolar(value) for value in row] for row in frame[pixel_columns].to_numpy()],
        dtype=np.int8,
    )
    names_column = next((lower[key] for key in ("name", "pattern", "pattern_name") if key in lower), None)
    names = [str(value) for value in frame[names_column].tolist()] if names_column else None
    return validate_patterns(matrix, names)


def _is_bipolar_like(value: Any) -> bool:
    try:
        _parse_bipolar(value)
        return True
    except (ValueError, TypeError):
        return False


def parse_custom_patterns(filename: str, payload: bytes) -> tuple[list[str], np.ndarray]:
    """Dispatch a browser upload to the JSON or CSV parser."""
    suffix = filename.lower().rsplit(".", 1)[-1]
    if suffix == "json":
        return parse_patterns_json(payload)
    if suffix in ("csv", "txt", "tsv"):
        return parse_patterns_csv(payload)
    raise ValueError("supported formats: .csv, .tsv, .txt, .json")


def toggle_pixel(pattern: Any, pixel: int) -> np.ndarray:
    """Flip one pixel of a pattern (used by the clickable editor)."""
    vector = np.asarray(pattern, dtype=np.int8).copy()
    if vector.ndim != 1:
        raise ValueError("pattern must be one-dimensional")
    index = int(pixel)
    if not 0 <= index < vector.size:
        raise ValueError("pixel index is outside the pattern")
    vector[index] = -vector[index]
    return vector


def invert_pattern(pattern: Any) -> np.ndarray:
    return -np.asarray(pattern, dtype=np.int8)


def clear_pattern(size: int, value: int = -1) -> np.ndarray:
    if int(value) not in (-1, 1):
        raise ValueError("value must be -1 or 1")
    return np.full(int(size), int(value), dtype=np.int8)


def clone_pattern(pattern: Any) -> np.ndarray:
    return np.asarray(pattern, dtype=np.int8).copy()
