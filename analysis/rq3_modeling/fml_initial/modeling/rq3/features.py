"""Train-fitted tabular and sequence transforms."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


class TrainOnlyTransformer:
    """Impute, standardize, and one-hot encode using fit data only."""

    def __init__(self, *, numeric_columns: list[str], categorical_columns: list[str]):
        if not numeric_columns and not categorical_columns:
            raise ValueError("at least one input column is required")
        if len(set(numeric_columns + categorical_columns)) != len(numeric_columns + categorical_columns):
            raise ValueError("a feature cannot be both numeric and categorical or appear twice")
        self.numeric_columns = list(numeric_columns)
        self.categorical_columns = list(categorical_columns)
        self.numeric_mean_: dict[str, float] = {}
        self.numeric_scale_: dict[str, float] = {}
        self.categories_: dict[str, tuple[str, ...]] = {}
        self.feature_names_out_: tuple[str, ...] = ()
        self.fitted_ = False

    @staticmethod
    def _category(value: object) -> str:
        return "__MISSING__" if pd.isna(value) else str(value)

    def fit(self, frame: pd.DataFrame) -> "TrainOnlyTransformer":
        missing = set(self.numeric_columns + self.categorical_columns) - set(frame.columns)
        if missing:
            raise ValueError(f"input table is missing configured features: {sorted(missing)}")
        if len(frame) == 0:
            raise ValueError("cannot fit the input transform on an empty training split")
        names: list[str] = []
        for column in self.numeric_columns:
            values = pd.to_numeric(frame[column], errors="coerce").to_numpy(dtype=np.float64, copy=True)
            values[~np.isfinite(values)] = np.nan
            mean = float(np.nanmean(values)) if np.isfinite(values).any() else 0.0
            filled = np.where(np.isfinite(values), values, mean)
            scale = float(np.std(filled, ddof=0))
            if not np.isfinite(scale) or scale <= 1e-12:
                scale = 1.0
            self.numeric_mean_[column] = mean
            self.numeric_scale_[column] = scale
            names.append(column)
        for column in self.categorical_columns:
            categories = tuple(sorted({self._category(value) for value in frame[column].tolist()}))
            if "__MISSING__" not in categories:
                categories = (*categories, "__MISSING__")
            self.categories_[column] = categories
            names.extend(f"{column}=={category}" for category in categories)
        self.feature_names_out_ = tuple(names)
        self.fitted_ = True
        return self

    def transform(self, frame: pd.DataFrame) -> np.ndarray:
        if not self.fitted_:
            raise RuntimeError("transformer must be fit on the training split before transform")
        missing = set(self.numeric_columns + self.categorical_columns) - set(frame.columns)
        if missing:
            raise ValueError(f"input table is missing configured features: {sorted(missing)}")
        parts: list[np.ndarray] = []
        for column in self.numeric_columns:
            values = pd.to_numeric(frame[column], errors="coerce").to_numpy(dtype=np.float64, copy=True)
            values[~np.isfinite(values)] = self.numeric_mean_[column]
            values = (values - self.numeric_mean_[column]) / self.numeric_scale_[column]
            parts.append(values[:, None])
        for column in self.categorical_columns:
            categories = self.categories_[column]
            category_index = {category: index for index, category in enumerate(categories)}
            matrix = np.zeros((len(frame), len(categories)), dtype=np.float64)
            for row, value in enumerate(frame[column].tolist()):
                category = self._category(value)
                if category in category_index:
                    matrix[row, category_index[category]] = 1.0
            parts.append(matrix)
        return np.concatenate(parts, axis=1).astype(np.float32, copy=False)

    def fit_transform(self, frame: pd.DataFrame) -> np.ndarray:
        return self.fit(frame).transform(frame)


@dataclass
class SequenceBatch:
    values: np.ndarray
    valid_mask: np.ndarray
    interp_mask: np.ndarray
    sequence_mask: np.ndarray
    pitch_uids: tuple[str, ...]


def build_sequence_batch(
    frame: pd.DataFrame,
    sequence_store,
    *,
    feature_names: list[str],
    time_field: str,
    start_value: float,
    end_value: float,
) -> SequenceBatch:
    """Select an explicitly configured window and feature allowlist, then pad right."""
    if not feature_names:
        raise ValueError("Q sequence feature allowlist is empty")
    if start_value > end_value:
        raise ValueError("sequence start_value must not exceed end_value")
    if time_field not in {"rel_br", "timestamps_sec", "frame_indices"}:
        raise ValueError("time_field must be rel_br, timestamps_sec, or frame_indices")
    name_to_index = {name: index for index, name in enumerate(sequence_store.feature_names)}
    unknown = sorted(set(feature_names) - set(name_to_index))
    if unknown:
        raise ValueError(f"features_ts.npz has no configured sequence features: {unknown}")
    columns = [name_to_index[name] for name in feature_names]
    records = []
    for row in frame.itertuples(index=False):
        record = sequence_store.get(str(row.video_id))
        times = getattr(record, time_field)
        selected = np.isfinite(times) & (times >= start_value) & (times <= end_value)
        if not selected.any():
            raise ValueError(f"configured sequence window is empty for pitch_uid={row.pitch_uid}")
        records.append((
            str(row.pitch_uid), record.values[selected][:, columns],
            record.valid_mask[selected][:, columns], record.interp_mask[selected][:, columns],
        ))
    maximum_length = max(values.shape[0] for _, values, _, _ in records)
    shape = (len(records), maximum_length, len(columns))
    values_out = np.full(shape, np.nan, dtype=np.float32)
    valid_out = np.zeros(shape, dtype=bool)
    interp_out = np.zeros(shape, dtype=bool)
    sequence_mask = np.zeros((len(records), maximum_length), dtype=bool)
    pitch_uids: list[str] = []
    for index, (pitch_uid, values, valid, interp) in enumerate(records):
        length = values.shape[0]
        values_out[index, :length] = values
        valid_out[index, :length] = valid
        interp_out[index, :length] = interp
        sequence_mask[index, :length] = True
        pitch_uids.append(pitch_uid)
    return SequenceBatch(values_out, valid_out, interp_out, sequence_mask, tuple(pitch_uids))


class TrainOnlySequenceTransformer:
    """Per-channel sequence imputation/scaling fitted on train valid frames only."""

    def __init__(self, *, include_interpolated_values: bool, append_valid_mask: bool = True, append_interp_mask: bool = False):
        self.include_interpolated_values = include_interpolated_values
        self.append_valid_mask = append_valid_mask
        self.append_interp_mask = append_interp_mask
        self.mean_: np.ndarray | None = None
        self.scale_: np.ndarray | None = None

    def fit(self, batch: SequenceBatch) -> "TrainOnlySequenceTransformer":
        source_valid = batch.valid_mask & np.isfinite(batch.values)
        if not self.include_interpolated_values:
            source_valid &= ~batch.interp_mask
        feature_count = batch.values.shape[2]
        means = np.zeros(feature_count, dtype=np.float64)
        scales = np.ones(feature_count, dtype=np.float64)
        for feature_index in range(feature_count):
            selected = batch.values[:, :, feature_index][source_valid[:, :, feature_index] & batch.sequence_mask]
            if selected.size:
                means[feature_index] = np.mean(selected)
                scale = np.std(selected)
                scales[feature_index] = scale if np.isfinite(scale) and scale > 1e-12 else 1.0
        self.mean_, self.scale_ = means, scales
        return self

    def transform(self, batch: SequenceBatch) -> np.ndarray:
        if self.mean_ is None or self.scale_ is None:
            raise RuntimeError("sequence transformer must be fit on training sequences first")
        source_valid = batch.valid_mask & np.isfinite(batch.values)
        if not self.include_interpolated_values:
            source_valid &= ~batch.interp_mask
        filled = np.where(source_valid, batch.values, self.mean_[None, None, :])
        values = ((filled - self.mean_[None, None, :]) / self.scale_[None, None, :]).astype(np.float32)
        values[~batch.sequence_mask] = 0.0
        extras = []
        if self.append_valid_mask:
            extras.append(source_valid.astype(np.float32))
        if self.append_interp_mask:
            extras.append((batch.interp_mask & batch.sequence_mask[:, :, None]).astype(np.float32))
        if extras:
            values = np.concatenate([values, *extras], axis=2)
        return values
