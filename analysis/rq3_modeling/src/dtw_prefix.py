"""Train-fitted dynamic-time-warping templates for FS-cropped geometry."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Mapping

import numpy as np

try:
    from numba import njit, prange
except ImportError:  # pragma: no cover - exercised in the light-weight audit environment
    njit = None
    prange = range


@dataclass(frozen=True)
class DtwTemplate:
    """A shape template and scaling fitted from Train prefixes only."""

    template: np.ndarray
    geometry_center: np.ndarray
    geometry_scale: np.ndarray
    channel_names: tuple[str, ...]
    training_pitch_ids: tuple[str, ...]
    training_game_ids: tuple[str, ...]
    medoid_candidate_ids: tuple[str, ...]
    medoid_pitch_id: str
    template_length: int
    dba_iterations: int
    window_fraction: float
    fit_scope: Mapping[str, object]


@dataclass(frozen=True)
class SequencePreprocessor:
    """Train-only per-channel scaling and median-imputation parameters."""

    representation: str
    center: np.ndarray
    scale: np.ndarray
    training_pitch_ids: tuple[str, ...]
    training_game_ids: tuple[str, ...]
    fit_scope: Mapping[str, object]


def _ids(records: Iterable[Mapping], field: str, what: str) -> tuple[str, ...]:
    values = tuple(str(record.get(field, "")) for record in records)
    if not values or any(not value for value in values):
        raise ValueError(f"DTW records require non-empty {what}")
    if len(values) != len(set(values)):
        raise ValueError(f"DTW records contain duplicate {what}")
    return values


def validate_template_scope(
    template_ids,
    train_ids,
    evaluation_ids=(),
    *,
    training_game_ids=(),
    evaluation_game_ids=(),
):
    """Validate pitch and game membership for a fitted reference."""
    template = set(str(value) for value in template_ids)
    train = set(str(value) for value in train_ids)
    evaluation = set(str(value) for value in evaluation_ids)
    if not template:
        raise ValueError("DTW template must contain at least one training pitch")
    outside = template - train
    if outside:
        raise ValueError("DTW template contains pitch IDs outside training: " + ", ".join(sorted(outside)))
    overlap = template & evaluation
    if overlap:
        raise ValueError("DTW template overlaps evaluation pitch IDs: " + ", ".join(sorted(overlap)))
    training_games = set(str(value) for value in training_game_ids)
    evaluation_games = set(str(value) for value in evaluation_game_ids)
    game_overlap = training_games & evaluation_games
    if game_overlap:
        raise ValueError("DTW training and evaluation games overlap: " + ", ".join(sorted(game_overlap)))


def _record_arrays(record: Mapping, *, channel_count: int | None = None):
    geometry = np.asarray(record.get("geometry"), dtype=np.float64)
    elapsed = np.asarray(record.get("elapsed_seconds"), dtype=np.float64)
    duration = float(record.get("duration_sec", np.nan))
    if geometry.ndim != 2 or not len(geometry):
        raise ValueError("DTW geometry must be a non-empty (frames, channels) matrix")
    if channel_count is not None and geometry.shape[1] != channel_count:
        raise ValueError("DTW geometry channel count differs from the fitted template")
    if elapsed.shape != (len(geometry),) or not np.isfinite(elapsed).all():
        raise ValueError("DTW elapsed_seconds must be a finite vector matching geometry frames")
    if np.any(np.diff(elapsed) <= 0):
        raise ValueError("DTW elapsed_seconds must be strictly increasing")
    if abs(float(elapsed[0])) > 1e-8:
        raise ValueError("DTW elapsed_seconds must start at source PKH")
    if not np.isfinite(duration) or duration <= 0:
        raise ValueError("DTW source duration must be finite and positive")
    if abs(float(elapsed[-1]) - duration) > 1e-6:
        raise ValueError("DTW source duration must match the original PKH-to-FS timestamps")
    if np.isinf(geometry).any():
        raise ValueError("DTW geometry contains infinite values; only finite values and NaN masks are allowed")
    if not np.isfinite(geometry).any():
        raise ValueError("DTW geometry must contain at least one finite observation")
    return geometry, elapsed, duration


def _local_cost_matrix(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    common = np.isfinite(left[:, None, :]) & np.isfinite(right[None, :, :])
    count = common.sum(axis=2)
    difference = np.where(common, left[:, None, :] - right[None, :, :], 0.0)
    squared = (difference * difference).sum(axis=2)
    cost = np.full(count.shape, np.inf, dtype=np.float64)
    np.divide(squared, count, out=cost, where=count > 0)
    return cost


def _dtw_path_from_cost(cost: np.ndarray, window_fraction: float) -> tuple[np.ndarray, float]:
    n, m = cost.shape
    if n < 1 or m < 1:
        raise ValueError("DTW requires non-empty sequences")
    radius = max(abs(n - m), int(np.ceil(window_fraction * max(n, m))))
    accumulated = np.full((n, m), np.inf, dtype=np.float64)
    previous = np.full((n, m), -1, dtype=np.int8)
    if np.isfinite(cost[0, 0]):
        accumulated[0, 0] = cost[0, 0]
    for i in range(n):
        diagonal_center = 0 if n == 1 else int(round(i * (m - 1) / (n - 1)))
        start = max(0, diagonal_center - radius)
        stop = min(m, diagonal_center + radius + 1)
        for j in range(start, stop):
            if (i == 0 and j == 0) or not np.isfinite(cost[i, j]):
                continue
            options = []
            if i > 0 and j > 0:
                options.append((accumulated[i - 1, j - 1], 0, i - 1, j - 1))
            if i > 0:
                options.append((accumulated[i - 1, j], 1, i - 1, j))
            if j > 0:
                options.append((accumulated[i, j - 1], 2, i, j - 1))
            if not options:
                continue
            best_cost, direction, pi, pj = min(options, key=lambda item: (item[0], item[1]))
            if np.isfinite(best_cost):
                accumulated[i, j] = best_cost + cost[i, j]
                previous[i, j] = direction
    if not np.isfinite(accumulated[-1, -1]):
        raise ValueError("no valid DTW path: geometry channels have no connected finite alignment")
    i, j = n - 1, m - 1
    path = [(i, j)]
    while i or j:
        direction = int(previous[i, j])
        if direction == 0:
            i, j = i - 1, j - 1
        elif direction == 1:
            i -= 1
        elif direction == 2:
            j -= 1
        else:
            raise RuntimeError("DTW backtrace encountered a missing predecessor")
        path.append((i, j))
    path.reverse()
    matrix = np.asarray(path, dtype=np.int32)
    distance = float(accumulated[-1, -1] / len(matrix))
    return matrix, distance


def _align(left: np.ndarray, right: np.ndarray, window_fraction: float):
    return _dtw_path_from_cost(_local_cost_matrix(left, right), window_fraction)


def _resample(values: np.ndarray, length: int) -> np.ndarray:
    source = np.asarray(values, dtype=np.float64)
    target_axis = np.linspace(0.0, 1.0, length)
    source_axis = np.linspace(0.0, 1.0, len(source))
    result = np.full((length, source.shape[1]), np.nan, dtype=np.float64)
    for channel in range(source.shape[1]):
        finite = np.isfinite(source[:, channel])
        if not finite.any():
            continue
        if finite.sum() == 1:
            result[:, channel] = source[finite, channel][0]
        else:
            result[:, channel] = np.interp(target_axis, source_axis[finite], source[finite, channel])
    return result


def _dba_update(template: np.ndarray, sequences: list[np.ndarray], window_fraction: float) -> np.ndarray:
    sums = np.zeros_like(template, dtype=np.float64)
    counts = np.zeros_like(template, dtype=np.int64)
    for sequence in sequences:
        path, _ = _align(template, sequence, window_fraction)
        for template_index, sequence_index in path:
            values = sequence[sequence_index]
            finite = np.isfinite(values)
            sums[template_index, finite] += values[finite]
            counts[template_index, finite] += 1
    updated = template.copy()
    np.divide(sums, counts, out=updated, where=counts > 0)
    return updated


def fit_train_dtw_template(
    train_records: Iterable[Mapping],
    *,
    evaluation_records: Iterable[Mapping] = (),
    template_length: int = 32,
    medoid_candidate_count: int = 64,
    dba_iterations: int = 2,
    window_fraction: float = 0.2,
) -> DtwTemplate:
    """Fit channel scaling and a DTW barycenter from Train-only prefixes.

    Template initialization is a deterministic medoid among up to 64
    lexically/evenly selected Train pitch IDs. Two DBA updates then use every
    eligible Train prefix. Evaluation records are checked for split and game
    disjointness, but their geometry and labels are never read.
    """
    records = tuple(train_records)
    evaluation = tuple(evaluation_records)
    if not records:
        raise ValueError("Train-only DTW fit requires at least one Train prefix")
    if any(str(record.get("split", "")).lower() != "train" for record in records):
        raise ValueError("Train-only DTW fit rejects any non-Train prefix")
    if any(str(record.get("split", "")).lower() == "train" for record in evaluation):
        raise ValueError("DTW evaluation records must be Validation or Test, never Train")
    pitch_ids = _ids(records, "pitch_uid", "pitch_uid")
    game_ids = tuple(str(record.get("game_pk", "")) for record in records)
    if any(not value for value in game_ids):
        raise ValueError("DTW records require non-empty game_pk")
    evaluation_ids = tuple(str(record.get("pitch_uid", "")) for record in evaluation)
    evaluation_games = tuple(str(record.get("game_pk", "")) for record in evaluation)
    if any(not value for value in evaluation_ids + evaluation_games):
        raise ValueError("DTW evaluation records require pitch_uid and game_pk")
    if len(evaluation_ids) != len(set(evaluation_ids)):
        raise ValueError("DTW evaluation records contain duplicate pitch_uid")
    if any(str(record.get("split", "")).lower() not in {"validation", "test"} for record in evaluation):
        raise ValueError("DTW evaluation records must belong to Validation or Test")
    validate_template_scope(
        pitch_ids,
        pitch_ids,
        evaluation_ids,
        training_game_ids=game_ids,
        evaluation_game_ids=evaluation_games,
    )
    if template_length < 2 or medoid_candidate_count < 1 or dba_iterations < 0:
        raise ValueError("DTW template length, medoid candidates, and DBA iterations are invalid")
    if not 0 <= window_fraction <= 1:
        raise ValueError("DTW window_fraction must be between zero and one")

    channel_names = tuple(str(value) for value in records[0].get("channel_names", ()))
    if channel_names and any(tuple(record.get("channel_names", ())) != channel_names for record in records):
        raise ValueError("Train prefixes have inconsistent geometry channel names")
    arrays = [_record_arrays(record) for record in records]
    channel_count = arrays[0][0].shape[1]
    if any(array.shape[1] != channel_count for array, _, _ in arrays):
        raise ValueError("Train prefixes have inconsistent geometry channel counts")
    if channel_names and len(channel_names) != channel_count:
        raise ValueError("channel_names length does not match geometry")
    if not channel_names:
        channel_names = tuple(f"channel_{index:02d}" for index in range(channel_count))

    all_values = np.concatenate([array for array, _, _ in arrays], axis=0)
    if not np.isfinite(all_values).any(axis=0).all():
        raise ValueError("Train-only DTW fit has a geometry channel with no finite observation")
    center = np.nanmedian(all_values, axis=0)
    q25 = np.nanquantile(all_values, 0.25, axis=0)
    q75 = np.nanquantile(all_values, 0.75, axis=0)
    scale = q75 - q25
    scale[~np.isfinite(scale) | (scale <= 1e-8)] = 1.0
    if not np.isfinite(center).all():
        raise ValueError("Train-only DTW scaler could not estimate all geometry channels")
    scaled = [(array - center) / scale for array, _, _ in arrays]
    for item in scaled:
        item[~np.isfinite(item)] = np.nan

    sorted_indices = sorted(range(len(records)), key=lambda index: pitch_ids[index])
    candidate_count = min(len(records), int(medoid_candidate_count))
    positions = np.linspace(0, len(sorted_indices) - 1, candidate_count).round().astype(int)
    candidate_indices = [sorted_indices[position] for position in positions]
    candidate_ids = tuple(pitch_ids[index] for index in candidate_indices)
    candidate_distances = np.zeros((candidate_count, candidate_count), dtype=np.float64)
    for left_index in range(candidate_count):
        for right_index in range(left_index + 1, candidate_count):
            _, distance = _align(scaled[candidate_indices[left_index]], scaled[candidate_indices[right_index]], window_fraction)
            candidate_distances[left_index, right_index] = distance
            candidate_distances[right_index, left_index] = distance
    average_distances = candidate_distances.mean(axis=1)
    medoid_position = min(range(candidate_count), key=lambda index: (average_distances[index], candidate_ids[index]))
    medoid_index = candidate_indices[medoid_position]
    template = _resample(scaled[medoid_index], int(template_length))
    for _ in range(int(dba_iterations)):
        template = _dba_update(template, scaled, window_fraction)

    fit_scope = {
        "split": "train",
        "train_pitch_count": len(records),
        "train_game_count": len(set(game_ids)),
        "medoid_candidate_count": candidate_count,
        "medoid_candidate_rule": "pitch_uid lexical order, evenly spaced positions",
        "medoid_pitch_id": pitch_ids[medoid_index],
        "template_fit": "medoid initialization plus prefix-only DTW barycenter averaging",
        "dba_iterations": int(dba_iterations),
        "template_length": int(template_length),
        "scaler": "Train-only per-channel median and IQR; unit fallback for zero IQR",
        "window_fraction": float(window_fraction),
        "uses_target_labels": False,
        "evaluation_values_used": False,
    }
    template = np.asarray(template, dtype=np.float64)
    center = np.asarray(center, dtype=np.float64)
    scale = np.asarray(scale, dtype=np.float64)
    template.setflags(write=False)
    center.setflags(write=False)
    scale.setflags(write=False)
    return DtwTemplate(
        template=template,
        geometry_center=center,
        geometry_scale=scale,
        channel_names=channel_names,
        training_pitch_ids=pitch_ids,
        training_game_ids=tuple(sorted(set(game_ids))),
        medoid_candidate_ids=candidate_ids,
        medoid_pitch_id=pitch_ids[medoid_index],
        template_length=int(template_length),
        dba_iterations=int(dba_iterations),
        window_fraction=float(window_fraction),
        fit_scope=fit_scope,
    )


def transform_prefix_sequence(template: DtwTemplate, record: Mapping) -> dict[str, np.ndarray | float | str]:
    """Align one PKH-to-FS geometry sequence to a frozen Train template."""
    split = str(record.get("split", "")).lower()
    if split not in {"train", "validation", "test"}:
        raise ValueError("DTW sequence split must be Train, Validation, or Test")
    pitch_uid = str(record.get("pitch_uid", ""))
    game_pk = str(record.get("game_pk", ""))
    if not pitch_uid or not game_pk:
        raise ValueError("DTW sequence requires pitch_uid and game_pk")
    if split != "train" and (pitch_uid in template.training_pitch_ids or game_pk in template.training_game_ids):
        raise ValueError("DTW Train and evaluation pitch/game IDs overlap")
    raw_geometry, elapsed, duration = _record_arrays(record, channel_count=template.template.shape[1])
    names = tuple(str(value) for value in record.get("channel_names", template.channel_names))
    if names != template.channel_names:
        raise ValueError("DTW sequence geometry channel order differs from the Train template")
    geometry = (raw_geometry - template.geometry_center) / template.geometry_scale
    geometry[~np.isfinite(geometry)] = np.nan
    path, distance = _align(template.template, geometry, template.window_fraction)
    aligned = np.full_like(template.template, np.nan)
    aligned_elapsed = np.full(template.template_length, np.nan, dtype=np.float64)
    for template_index in range(template.template_length):
        source_indices = path[path[:, 0] == template_index, 1]
        if not len(source_indices):
            raise RuntimeError("DTW path omitted a fitted template frame")
        observations = geometry[source_indices]
        finite = np.isfinite(observations)
        channel_counts = finite.sum(axis=0)
        channel_sums = np.where(finite, observations, 0.0).sum(axis=0)
        np.divide(
            channel_sums,
            channel_counts,
            out=aligned[template_index],
            where=channel_counts > 0,
        )
        aligned_elapsed[template_index] = float(np.mean(elapsed[source_indices]))
    if not np.isfinite(aligned).any():
        raise ValueError("DTW aligned sequence has no valid geometry observations")
    return {
        "pitch_uid": pitch_uid,
        "game_pk": game_pk,
        "split": split,
        "geometry": aligned.astype(np.float32),
        "elapsed_seconds": aligned_elapsed.astype(np.float32),
        "duration_sec": float(duration),
        "path": path,
        "dtw_distance": float(distance),
        "channel_names": template.channel_names,
    }


def build_d_dplus_inputs(aligned: Mapping) -> dict[str, dict[str, np.ndarray | float | None]]:
    """Materialize D geometry-only and D+ geometry-plus-original-time inputs.

    Both alternatives receive the exact same aligned geometry and DTW path.
    The D tensor contains no timestamp or duration feature. D+ appends physical
    elapsed seconds along the shared warp path and retains source duration as a
    separately auditable scalar for Train-only model preprocessing.
    """
    geometry = np.asarray(aligned.get("geometry"), dtype=np.float32)
    elapsed = np.asarray(aligned.get("elapsed_seconds"), dtype=np.float32)
    duration = float(aligned.get("duration_sec", np.nan))
    path = np.asarray(aligned.get("path"))
    if geometry.ndim != 2 or not len(geometry):
        raise ValueError("aligned geometry must be a non-empty matrix")
    if elapsed.shape != (len(geometry),) or not np.isfinite(elapsed).all():
        raise ValueError("aligned elapsed seconds must match geometry rows")
    if np.isinf(geometry).any() or not np.isfinite(duration) or duration <= 0:
        raise ValueError("aligned geometry and source duration are invalid")
    if path.ndim != 2 or path.shape[1] != 2:
        raise ValueError("aligned DTW path must have template and source indices")
    d_sequence = geometry.copy()
    duration_channel = np.full(len(geometry), duration, dtype=np.float32)
    dplus_sequence = np.column_stack((geometry, elapsed, duration_channel)).astype(np.float32)
    return {
        "D": {"sequence": d_sequence, "duration_sec": None},
        "D+": {"sequence": dplus_sequence, "duration_sec": duration},
    }


def fit_train_sequence_preprocessor(
    train_aligned: Iterable[Mapping],
    *,
    representation: str,
) -> SequencePreprocessor:
    """Fit per-channel IQR scaling and median imputation on Train sequences."""
    if representation not in {"D", "D+"}:
        raise ValueError("sequence representation must be D or D+")
    records = tuple(train_aligned)
    if not records or any(str(record.get("split", "")).lower() != "train" for record in records):
        raise ValueError("sequence preprocessing fit is Train-only and requires Train records")
    pitch_ids = _ids(records, "pitch_uid", "pitch_uid")
    game_ids = tuple(str(record.get("game_pk", "")) for record in records)
    if any(not value for value in game_ids):
        raise ValueError("sequence preprocessing records require game_pk")
    matrices = [build_d_dplus_inputs(record)[representation]["sequence"] for record in records]
    shape = matrices[0].shape
    if any(matrix.shape != shape for matrix in matrices):
        raise ValueError("Train sequence inputs must share a fixed aligned shape")
    flattened = np.concatenate([np.asarray(matrix, dtype=np.float64).reshape(-1, shape[1]) for matrix in matrices])
    finite_count = np.isfinite(flattened).sum(axis=0)
    if np.any(finite_count == 0):
        raise ValueError("Train-only preprocessing cannot impute a channel with no valid Train values")
    center = np.nanmedian(flattened, axis=0)
    quantiles = np.nanquantile(flattened, [0.25, 0.75], axis=0)
    scale = quantiles[1] - quantiles[0]
    scale[~np.isfinite(scale) | (scale <= 1e-8)] = 1.0
    if not np.isfinite(center).all():
        raise ValueError("Train-only sequence medians are non-finite")
    center.setflags(write=False)
    scale.setflags(write=False)
    return SequencePreprocessor(
        representation=representation,
        center=center,
        scale=scale,
        training_pitch_ids=pitch_ids,
        training_game_ids=tuple(sorted(set(game_ids))),
        fit_scope={
            "split": "train",
            "training_pitch_count": len(records),
            "training_game_count": len(set(game_ids)),
            "representation": representation,
            "feature_scaler": "per-channel Train median and IQR; unit fallback for zero IQR",
            "missing_value_rule": "impute NaN with the Train channel median before scaling",
            "evaluation_values_used": False,
        },
    )


def transform_sequence_preprocessor(preprocessor: SequencePreprocessor, aligned: Mapping) -> np.ndarray:
    """Apply the frozen Train median/IQR scaler and median imputation."""
    model_input = np.asarray(
        build_d_dplus_inputs(aligned)[preprocessor.representation]["sequence"],
        dtype=np.float64,
    )
    if model_input.ndim != 2 or model_input.shape[1] != len(preprocessor.center):
        raise ValueError("sequence input shape differs from the fitted Train preprocessor")
    filled = np.where(np.isfinite(model_input), model_input, preprocessor.center)
    transformed = (filled - preprocessor.center) / preprocessor.scale
    if not np.isfinite(transformed).all():
        raise FloatingPointError("Train-fitted sequence preprocessing produced non-finite values")
    return transformed.astype(np.float32)


def _pack_aligned(records: Iterable[Mapping]):
    rows = tuple(records)
    if not rows:
        raise ValueError("DTW distance calculation requires non-empty Train and evaluation records")
    pitch_ids = _ids(rows, "pitch_uid", "pitch_uid")
    game_ids = tuple(str(record.get("game_pk", "")) for record in rows)
    if any(not value for value in game_ids):
        raise ValueError("DTW aligned records require game_pk")
    arrays = [np.asarray(record.get("geometry"), dtype=np.float64) for record in rows]
    expected_shape = arrays[0].shape
    if len(expected_shape) != 2 or not expected_shape[0] or not expected_shape[1]:
        raise ValueError("aligned DTW geometry must be a non-empty matrix")
    if any(array.shape != expected_shape for array in arrays):
        raise ValueError("aligned DTW records must have a common template shape")
    if any(np.isinf(array).any() or not np.isfinite(array).any() for array in arrays):
        raise ValueError("aligned DTW geometry contains infinite or wholly missing observations")
    elapsed = [np.asarray(record.get("elapsed_seconds"), dtype=np.float64) for record in rows]
    durations = np.asarray([float(record.get("duration_sec", np.nan)) for record in rows], dtype=np.float64)
    if any(times.shape != (expected_shape[0],) or not np.isfinite(times).all() for times in elapsed):
        raise ValueError("aligned DTW elapsed times must match template length")
    if np.any(np.diff(np.stack(elapsed), axis=1) < 0):
        raise ValueError("aligned DTW elapsed times must be monotonic")
    if not np.isfinite(durations).all() or np.any(durations <= 0):
        raise ValueError("aligned DTW durations must be finite and positive")
    return rows, pitch_ids, game_ids, arrays, elapsed, durations


def _pairwise_dtw_kernel_python(train_geometry, eval_geometry, train_elapsed, eval_elapsed,
                                train_duration, eval_duration, time_center, time_scale, window_fraction):
    n_train = len(train_geometry)
    n_eval = len(eval_geometry)
    d_distances = np.empty((n_train, n_eval), dtype=np.float64)
    dplus_distances = np.empty((n_train, n_eval), dtype=np.float64)
    for train_index in range(n_train):
        for eval_index in range(n_eval):
            path, _ = _align(train_geometry[train_index], eval_geometry[eval_index], window_fraction)
            d_total = 0.0
            dplus_total = 0.0
            for left_index, right_index in path:
                left = train_geometry[train_index, left_index]
                right = eval_geometry[eval_index, right_index]
                common = np.isfinite(left) & np.isfinite(right)
                count = int(common.sum())
                geometry_cost = float(np.square(left[common] - right[common]).mean())
                d_total += geometry_cost
                elapsed_left = (train_elapsed[train_index, left_index] - time_center[0]) / time_scale[0]
                elapsed_right = (eval_elapsed[eval_index, right_index] - time_center[0]) / time_scale[0]
                duration_left = (train_duration[train_index] - time_center[1]) / time_scale[1]
                duration_right = (eval_duration[eval_index] - time_center[1]) / time_scale[1]
                dplus_total += (
                    float(np.square(left[common] - right[common]).sum())
                    + float((elapsed_left - elapsed_right) ** 2)
                    + float((duration_left - duration_right) ** 2)
                ) / (count + 2)
            d_distances[train_index, eval_index] = d_total / len(path)
            dplus_distances[train_index, eval_index] = dplus_total / len(path)
    return d_distances, dplus_distances


if njit is not None:
    @njit(parallel=True, cache=False)
    def _pairwise_dtw_kernel_numba(train_geometry, eval_geometry, train_elapsed, eval_elapsed,
                                   train_duration, eval_duration, time_center, time_scale, window_fraction):
        n_train, template_length, channels = train_geometry.shape
        n_eval = eval_geometry.shape[0]
        d_distances = np.empty((n_train, n_eval), dtype=np.float64)
        dplus_distances = np.empty((n_train, n_eval), dtype=np.float64)
        radius = int(np.ceil(window_fraction * template_length))
        for train_index in prange(n_train):
            for eval_index in range(n_eval):
                accumulated = np.full((template_length, template_length), np.inf, dtype=np.float64)
                predecessor = np.full((template_length, template_length), -1, dtype=np.int8)
                for i in range(template_length):
                    j_start = max(0, i - radius)
                    j_stop = min(template_length, i + radius + 1)
                    for j in range(j_start, j_stop):
                        valid_count = 0
                        local_sum = 0.0
                        for channel in range(channels):
                            left_value = train_geometry[train_index, i, channel]
                            right_value = eval_geometry[eval_index, j, channel]
                            if np.isfinite(left_value) and np.isfinite(right_value):
                                difference = left_value - right_value
                                local_sum += difference * difference
                                valid_count += 1
                        if valid_count == 0:
                            continue
                        local_cost = local_sum / valid_count
                        if i == 0 and j == 0:
                            accumulated[i, j] = local_cost
                            continue
                        best = np.inf
                        direction = -1
                        if i > 0 and j > 0 and accumulated[i - 1, j - 1] < best:
                            best = accumulated[i - 1, j - 1]
                            direction = 0
                        if i > 0 and accumulated[i - 1, j] < best:
                            best = accumulated[i - 1, j]
                            direction = 1
                        if j > 0 and accumulated[i, j - 1] < best:
                            best = accumulated[i, j - 1]
                            direction = 2
                        if np.isfinite(best):
                            accumulated[i, j] = best + local_cost
                            predecessor[i, j] = direction
                if not np.isfinite(accumulated[template_length - 1, template_length - 1]):
                    d_distances[train_index, eval_index] = np.inf
                    dplus_distances[train_index, eval_index] = np.inf
                    continue
                i = template_length - 1
                j = template_length - 1
                path_length = 0
                d_total = 0.0
                dplus_total = 0.0
                while True:
                    valid_count = 0
                    local_sum = 0.0
                    for channel in range(channels):
                        left_value = train_geometry[train_index, i, channel]
                        right_value = eval_geometry[eval_index, j, channel]
                        if np.isfinite(left_value) and np.isfinite(right_value):
                            difference = left_value - right_value
                            local_sum += difference * difference
                            valid_count += 1
                    if valid_count == 0:
                        d_distances[train_index, eval_index] = np.inf
                        dplus_distances[train_index, eval_index] = np.inf
                        path_length = 0
                        break
                    d_total += local_sum / valid_count
                    left_elapsed = (train_elapsed[train_index, i] - time_center[0]) / time_scale[0]
                    right_elapsed = (eval_elapsed[eval_index, j] - time_center[0]) / time_scale[0]
                    left_duration = (train_duration[train_index] - time_center[1]) / time_scale[1]
                    right_duration = (eval_duration[eval_index] - time_center[1]) / time_scale[1]
                    dplus_total += (
                        local_sum + (left_elapsed - right_elapsed) ** 2 + (left_duration - right_duration) ** 2
                    ) / (valid_count + 2)
                    path_length += 1
                    if i == 0 and j == 0:
                        break
                    direction = predecessor[i, j]
                    if direction == 0:
                        i -= 1
                        j -= 1
                    elif direction == 1:
                        i -= 1
                    elif direction == 2:
                        j -= 1
                    else:
                        path_length = 0
                        break
                if path_length > 0:
                    d_distances[train_index, eval_index] = d_total / path_length
                    dplus_distances[train_index, eval_index] = dplus_total / path_length
        return d_distances, dplus_distances
else:
    _pairwise_dtw_kernel_numba = None


def pairwise_dtw_distance_matrices(
    train_aligned: Iterable[Mapping],
    evaluation_aligned: Iterable[Mapping],
    *,
    window_fraction: float = 0.2,
) -> dict:
    """Compute full Train-by-evaluation DTW-kNN distances for D and D+.

    The dynamic-programming path is selected from D geometry only and reused
    when adding Train-standardized physical elapsed time and source duration to
    D+. No evaluation values fit the timing scaler. When Numba is installed the
    full rectangular matrix is computed in parallel native code; the Python
    fallback preserves exact semantics for small tests.
    """
    train, train_ids, train_games, train_geometry, train_elapsed, train_duration = _pack_aligned(train_aligned)
    evaluation, evaluation_ids, evaluation_games, eval_geometry, eval_elapsed, eval_duration = _pack_aligned(evaluation_aligned)
    if any(str(record.get("split", "")).lower() != "train" for record in train):
        raise ValueError("DTW distance references must be Train-only")
    if any(str(record.get("split", "")).lower() not in {"validation", "test"} for record in evaluation):
        raise ValueError("DTW distance evaluation records must be Validation or Test")
    validate_template_scope(
        train_ids,
        train_ids,
        evaluation_ids,
        training_game_ids=train_games,
        evaluation_game_ids=evaluation_games,
    )
    if not 0 <= window_fraction <= 1:
        raise ValueError("DTW window_fraction must be between zero and one")
    geometry_shape = train_geometry[0].shape
    if any(array.shape != geometry_shape for array in train_geometry + eval_geometry):
        raise ValueError("Train and evaluation aligned geometry shapes differ")
    train_geometry_array = np.stack(train_geometry)
    eval_geometry_array = np.stack(eval_geometry)
    train_elapsed_array = np.stack(train_elapsed)
    eval_elapsed_array = np.stack(eval_elapsed)
    train_duration_array = np.asarray(train_duration, dtype=np.float64)
    eval_duration_array = np.asarray(eval_duration, dtype=np.float64)
    # Separate scaler statistics for elapsed path coordinates and source duration.
    elapsed_center = float(np.median(train_elapsed_array))
    duration_center = float(np.median(train_duration_array))
    elapsed_q = np.quantile(train_elapsed_array, [0.25, 0.75])
    duration_q = np.quantile(train_duration_array, [0.25, 0.75])
    time_center = np.asarray([elapsed_center, duration_center], dtype=np.float64)
    time_scale = np.asarray([elapsed_q[1] - elapsed_q[0], duration_q[1] - duration_q[0]], dtype=np.float64)
    time_scale[~np.isfinite(time_scale) | (time_scale <= 1e-8)] = 1.0
    kernel = _pairwise_dtw_kernel_numba or _pairwise_dtw_kernel_python
    d_distances, dplus_distances = kernel(
        train_geometry_array,
        eval_geometry_array,
        train_elapsed_array,
        eval_elapsed_array,
        train_duration_array,
        eval_duration_array,
        time_center,
        time_scale,
        float(window_fraction),
    )
    return {
        "D": d_distances,
        "D+": dplus_distances,
        "time_scaler": {
            "fit_split": "train",
            "elapsed_seconds_median": elapsed_center,
            "elapsed_seconds_iqr": float(time_scale[0]),
            "duration_seconds_median": duration_center,
            "duration_seconds_iqr": float(time_scale[1]),
            "train_pitch_count": len(train),
            "train_game_count": len(set(train_games)),
            "evaluation_values_used": False,
        },
        "fit_scope": {
            "split": "train",
            "training_pitch_count": len(train),
            "training_game_count": len(set(train_games)),
            "evaluation_pitch_count": len(evaluation),
            "distance_backend": "numba_parallel" if _pairwise_dtw_kernel_numba is not None else "python_reference",
            "path_selected_from": "D geometry only",
            "same_path_for_D_and_D_plus": True,
            "comparison_pairs": len(train) * len(evaluation),
            "uses_target_labels": False,
        },
    }
