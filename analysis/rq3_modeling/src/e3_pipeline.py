"""Fixed-budget D versus D+ sequence experiments with Train-only fit scope."""

from __future__ import annotations

import csv
import importlib.metadata
import json
import platform
import sys
import time
from pathlib import Path
from typing import Iterable, Mapping

import numpy as np

from baselines import classification_metrics
from config_fingerprint import fit_configuration_hash
from dtw_prefix import (
    build_d_dplus_inputs,
    fit_train_dtw_template,
    fit_train_sequence_preprocessor,
    pairwise_dtw_distance_matrices,
    transform_prefix_sequence,
    transform_sequence_preprocessor,
)


TARGET_LABELS = {"zone_id": tuple(range(13)), "outside": (0, 1)}
E3_MODEL_IDS = ("Q01", "Q02", "Q03", "Q04", "Q05", "Q06", "Q07", "Q08", "Q09", "Q10")


def build_minirocket_classifier():
    """Q04 MiniRocket with fixed RidgeClassifier and no pitch-level CV."""
    from aeon.classification.convolution_based import MiniRocketClassifier
    from sklearn.linear_model import RidgeClassifier

    return MiniRocketClassifier(
        n_kernels=1008,
        max_dilations_per_kernel=16,
        estimator=RidgeClassifier(alpha=1.0),
        n_jobs=1,
        random_state=42,
    )


def build_shapelet_classifier():
    """Q03 with a bounded, fixed shapelet transform and probability-capable RF."""
    from aeon.classification.shapelet_based import ShapeletTransformClassifier
    from sklearn.ensemble import RandomForestClassifier

    estimator = RandomForestClassifier(
        n_estimators=100,
        max_features="sqrt",
        min_samples_leaf=2,
        class_weight="balanced_subsample",
        n_jobs=1,
        random_state=42,
    )
    return ShapeletTransformClassifier(
        n_shapelet_samples=300,
        max_shapelets=20,
        max_shapelet_length=16,
        estimator=estimator,
        batch_size=100,
        transform_limit_in_minutes=1,
        time_limit_in_minutes=2,
        n_jobs=1,
        random_state=42,
    )


def _append_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=fieldnames, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _class_aligned_probabilities(model, x_validation, labels: tuple[int, ...]) -> np.ndarray:
    probabilities = np.asarray(model.predict_proba(x_validation), dtype=np.float64)
    classes = tuple(int(value) for value in model.classes_)
    aligned = np.zeros((len(x_validation), len(labels)), dtype=np.float64)
    label_index = {value: index for index, value in enumerate(labels)}
    for column, label in enumerate(classes):
        aligned[:, label_index[label]] = probabilities[:, column]
    row_sums = aligned.sum(axis=1, keepdims=True)
    if np.any(row_sums <= 0):
        raise ValueError("classifier produced no probability mass for the fixed E3 label order")
    return aligned / row_sums


def _knn_predictions(distances: np.ndarray, y_train: np.ndarray, labels: tuple[int, ...], k: int = 5):
    matrix = np.asarray(distances, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[0] != len(y_train) or not np.isfinite(matrix).all():
        raise ValueError("Q01 requires a complete finite Train-by-Validation distance matrix")
    if not 1 <= k <= matrix.shape[0]:
        raise ValueError("Q01 k must be within the Train pitch count")
    label_index = {label: index for index, label in enumerate(labels)}
    probabilities = np.zeros((matrix.shape[1], len(labels)), dtype=np.float64)
    for column in range(matrix.shape[1]):
        neighbors = np.argsort(matrix[:, column], kind="stable")[:k]
        for index in neighbors:
            probabilities[column, label_index[int(y_train[index])]] += 1.0 / k
    predictions = np.asarray(labels, dtype=np.int64)[probabilities.argmax(axis=1)]
    return predictions, probabilities


def _build_torch_model(model_id: str, input_channels: int, n_classes: int):
    import torch
    from torch import nn

    hidden = 16

    class SmallCNN(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv1 = nn.Conv1d(input_channels, hidden, kernel_size=3, padding=1)
            self.activation1 = nn.GELU()
            self.conv2 = nn.Conv1d(hidden, hidden, kernel_size=3, padding=1)
            self.activation2 = nn.GELU()
            self.output = nn.Linear(hidden, n_classes)

        def forward_masked(self, values, frame_mask):
            values = values if frame_mask is None else values * frame_mask.unsqueeze(-1)
            hidden_values = self.activation1(self.conv1(values.transpose(1, 2)))
            if frame_mask is not None:
                hidden_values = hidden_values * frame_mask.unsqueeze(1)
            encoded = self.activation2(self.conv2(hidden_values))
            if frame_mask is not None:
                encoded = encoded * frame_mask.unsqueeze(1)
            if frame_mask is None:
                pooled = encoded.mean(dim=2)
            else:
                weights = frame_mask.unsqueeze(1).to(encoded.dtype)
                pooled = (encoded * weights).sum(dim=2) / weights.sum(dim=2).clamp_min(1.0)
            return self.output(pooled)

        def forward(self, values, frame_mask=None):
            return self.forward_masked(values, frame_mask)

    class SmallTCN(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv1 = nn.Conv1d(input_channels, hidden, kernel_size=3, padding=1, dilation=1)
            self.activation1 = nn.GELU()
            self.conv2 = nn.Conv1d(hidden, hidden, kernel_size=3, padding=2, dilation=2)
            self.activation2 = nn.GELU()
            self.output = nn.Linear(hidden, n_classes)

        def forward(self, values, frame_mask=None):
            values = values if frame_mask is None else values * frame_mask.unsqueeze(-1)
            hidden_values = self.activation1(self.conv1(values.transpose(1, 2)))
            if frame_mask is not None:
                hidden_values = hidden_values * frame_mask.unsqueeze(1)
            encoded = self.activation2(self.conv2(hidden_values))
            if frame_mask is not None:
                encoded = encoded * frame_mask.unsqueeze(1)
            if frame_mask is None:
                pooled = encoded.mean(dim=2)
            else:
                weights = frame_mask.unsqueeze(1).to(encoded.dtype)
                pooled = (encoded * weights).sum(dim=2) / weights.sum(dim=2).clamp_min(1.0)
            return self.output(pooled)

    class SmallRNN(nn.Module):
        def __init__(self, recurrent):
            super().__init__()
            self.recurrent = recurrent(input_channels, hidden, batch_first=True)
            self.output = nn.Linear(hidden, n_classes)

        def forward(self, values, frame_mask=None):
            if frame_mask is not None:
                from torch.nn.utils.rnn import pack_padded_sequence
                lengths = frame_mask.sum(dim=1).to(dtype=torch.long, device="cpu")
                packed = pack_padded_sequence(values, lengths, batch_first=True, enforce_sorted=False)
                _, state = self.recurrent(packed)
            else:
                _, state = self.recurrent(values)
            last = state[0] if isinstance(state, tuple) else state
            return self.output(last[-1])

    class InceptionBlock(nn.Module):
        def __init__(self, channels, residual_channels=None):
            super().__init__()
            branch = 8
            self.bottleneck = nn.Conv1d(channels, 16, kernel_size=1, bias=False)
            self.conv3 = nn.Conv1d(16, branch, kernel_size=3, padding=1, bias=False)
            self.conv5 = nn.Conv1d(16, branch, kernel_size=5, padding=2, bias=False)
            self.conv7 = nn.Conv1d(16, branch, kernel_size=7, padding=3, bias=False)
            self.pool = nn.Sequential(nn.MaxPool1d(kernel_size=3, stride=1, padding=1),
                                      nn.Conv1d(channels, branch, kernel_size=1, bias=False))
            self.norm = nn.BatchNorm1d(branch * 4)
            self.residual = (nn.Conv1d(channels, branch * 4, kernel_size=1, bias=False)
                             if residual_channels is not None else None)

        def forward(self, values):
            bottleneck = self.bottleneck(values)
            combined = torch.cat((self.conv3(bottleneck), self.conv5(bottleneck),
                                  self.conv7(bottleneck), self.pool(values)), dim=1)
            combined = self.norm(combined)
            if self.residual is not None:
                combined = combined + self.residual(values)
            return torch.nn.functional.gelu(combined)

    class SmallInception(nn.Module):
        def __init__(self):
            super().__init__()
            self.blocks = nn.Sequential(InceptionBlock(input_channels),
                                        InceptionBlock(32, residual_channels=32),
                                        InceptionBlock(32, residual_channels=32))
            self.output = nn.Linear(32, n_classes)

        def forward(self, values, frame_mask=None):
            values = values if frame_mask is None else values * frame_mask.unsqueeze(-1)
            encoded = self.blocks(values.transpose(1, 2))
            if frame_mask is None:
                encoded = encoded.mean(dim=2)
            else:
                weights = frame_mask.unsqueeze(1).to(encoded.dtype)
                encoded = (encoded * weights).sum(dim=2) / weights.sum(dim=2).clamp_min(1.0)
            return self.output(encoded)

    class SmallTransformer(nn.Module):
        def __init__(self):
            super().__init__()
            width = 16
            self.input_projection = nn.Linear(input_channels, width)
            layer = nn.TransformerEncoderLayer(
                d_model=width, nhead=2, dim_feedforward=32, dropout=0.0,
                activation="gelu", batch_first=True, norm_first=True,
            )
            self.encoder = nn.TransformerEncoder(layer, num_layers=1, enable_nested_tensor=False)
            self.output = nn.Linear(width, n_classes)

        def forward(self, values, frame_mask=None):
            encoded = self.input_projection(values)
            steps = torch.arange(encoded.shape[1], device=encoded.device, dtype=encoded.dtype).unsqueeze(1)
            frequencies = torch.exp(torch.arange(0, 16, 2, device=encoded.device, dtype=encoded.dtype)
                                    * (-np.log(10000.0) / 16.0))
            position = torch.zeros((encoded.shape[1], 16), device=encoded.device, dtype=encoded.dtype)
            position[:, 0::2] = torch.sin(steps * frequencies)
            position[:, 1::2] = torch.cos(steps * frequencies)
            key_padding_mask = None if frame_mask is None else ~frame_mask
            encoded = self.encoder(encoded + position, src_key_padding_mask=key_padding_mask)
            if frame_mask is None:
                pooled = encoded.mean(dim=1)
            else:
                weights = frame_mask.unsqueeze(-1).to(encoded.dtype)
                pooled = (encoded * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1.0)
            return self.output(pooled)

    if model_id == "Q05":
        return SmallCNN()
    if model_id == "Q06":
        return SmallTCN()
    if model_id == "Q07":
        return SmallRNN(nn.GRU)
    if model_id == "Q08":
        return SmallRNN(nn.LSTM)
    if model_id == "Q09":
        return SmallInception()
    if model_id == "Q10":
        return SmallTransformer()
    raise ValueError(f"unsupported E3 torch model: {model_id}")


def _fit_torch_model(model_id: str, x_train: np.ndarray, y_train: np.ndarray,
                     x_validation: np.ndarray, n_classes: int,
                     train_frame_mask: np.ndarray | None = None,
                     validation_frame_mask: np.ndarray | None = None,
                     seed: int = 42):
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, TensorDataset

    if isinstance(seed, bool) or int(seed) != seed:
        raise ValueError("neural sequence seed must be an integer")
    seed = int(seed)
    epochs = 20
    batch_size = 64
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    model = _build_torch_model(model_id, x_train.shape[2], n_classes)
    model_parameter_count = int(sum(parameter.numel() for parameter in model.parameters()))
    if train_frame_mask is None:
        train_frame_mask = np.ones(x_train.shape[:2], dtype=bool)
    if validation_frame_mask is None:
        validation_frame_mask = np.ones(x_validation.shape[:2], dtype=bool)
    if train_frame_mask.shape != x_train.shape[:2] or validation_frame_mask.shape != x_validation.shape[:2]:
        raise ValueError("neural sequence frame masks must match the sample/time dimensions")
    counts = np.bincount(y_train, minlength=n_classes).astype(np.float64)
    weights = np.zeros(n_classes, dtype=np.float32)
    present = counts > 0
    weights[present] = len(y_train) / (int(present.sum()) * counts[present])
    loss_function = nn.CrossEntropyLoss(weight=torch.tensor(weights))
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    generator = torch.Generator().manual_seed(seed)
    dataset = TensorDataset(
        torch.tensor(x_train, dtype=torch.float32), torch.tensor(y_train, dtype=torch.long),
        torch.tensor(train_frame_mask, dtype=torch.bool),
    )
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, generator=generator, num_workers=0)
    model.train()
    final_loss = None
    epoch_train_losses = []
    for _ in range(epochs):
        epoch_loss = 0.0
        seen = 0
        for batch_x, batch_y, batch_mask in loader:
            optimizer.zero_grad(set_to_none=True)
            logits = model(batch_x, batch_mask)
            loss = loss_function(logits, batch_y)
            if not torch.isfinite(loss):
                raise FloatingPointError("E3 neural model produced a non-finite Train loss")
            loss.backward()
            optimizer.step()
            epoch_loss += float(loss.detach()) * len(batch_y)
            seen += len(batch_y)
        final_loss = epoch_loss / seen
        epoch_train_losses.append(float(final_loss))
    model.eval()
    with torch.no_grad():
        logits = model(
            torch.tensor(x_validation, dtype=torch.float32),
            torch.tensor(validation_frame_mask, dtype=torch.bool),
        )
        probability = torch.softmax(logits, dim=1).cpu().numpy()
        prediction = probability.argmax(axis=1)
    config = {
        "seed": seed,
        "epochs": epochs,
        "batch_size": batch_size,
        "hidden_channels": 16,
        "learning_rate": 1e-3,
        "optimizer": "Adam(lr=0.001)",
        "class_weights": "inverse-frequency from Train labels only",
        "early_stopping": False,
        "validation_used_for_fit": False,
        "device": "cpu",
        "final_train_loss": final_loss,
        "epoch_train_losses": epoch_train_losses,
        "frame_masked_forward": True,
        "model_parameter_count": model_parameter_count,
    }
    return prediction, probability, config


def _fit_q02(x_train: np.ndarray, y_train: np.ndarray, x_validation: np.ndarray,
             labels: tuple[int, ...]):
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression
    from sklearn.exceptions import ConvergenceWarning
    import warnings

    n_components = min(16, len(y_train) - 1, x_train.shape[1])
    pca = PCA(n_components=n_components, svd_solver="full")
    train_reduced = pca.fit_transform(x_train)
    validation_reduced = pca.transform(x_validation)
    model = LogisticRegression(C=1.0, solver="lbfgs", max_iter=2000, tol=1e-4,
                               class_weight="balanced", random_state=42)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.fit(train_reduced, y_train)
    convergence_warnings = [str(item.message) for item in caught if issubclass(item.category, ConvergenceWarning)]
    if convergence_warnings or np.any(model.n_iter_ >= model.max_iter):
        raise RuntimeError("Q02 PCA+Logistic did not converge: " + "; ".join(convergence_warnings or ["iteration cap reached"]))
    return model.predict(validation_reduced), _class_aligned_probabilities(model, validation_reduced, labels), {
        "pca_components": n_components,
        "pca_fit_scope": "Train only",
        "logistic_C": 1.0,
        "logistic_solver": "lbfgs",
        "logistic_max_iter": 2000,
        "logistic_class_weight": "balanced",
        "random_state": 42,
        "validation_used_for_fit": False,
    }


def _per_game_metrics(predictions: list[dict], labels: tuple[int, ...]) -> dict[str, dict]:
    groups: dict[str, list[dict]] = {}
    for row in predictions:
        groups.setdefault(str(row["game_pk"]), []).append(row)
    result = {}
    for game_pk, rows in groups.items():
        metric = classification_metrics(
            np.asarray([row["y_true"] for row in rows]),
            np.asarray([row["y_pred"] for row in rows]),
            None,
            labels=labels,
            probabilities_available=False,
        )
        result[game_pk] = {"macro_f1": metric["macro_f1"], "support": len(rows)}
    return result


def _probability_columns(probabilities: np.ndarray, row_index: int, labels: tuple[int, ...]) -> dict[str, float]:
    """Serialize one sample's probabilities using class IDs, not its sample index."""
    values = np.asarray(probabilities, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != len(labels) or not 0 <= row_index < len(values):
        raise ValueError("probability matrix and fixed label order differ")
    row = values[row_index]
    if not np.isfinite(row).all() or np.any(row < 0) or not np.isclose(row.sum(), 1.0, atol=1e-8):
        raise ValueError("probability row is not a finite distribution over the fixed labels")
    return {f"probability_{label}": float(row[position]) for position, label in enumerate(labels)}


def _save_model_artifacts(reports: Path, metrics: list[dict], predictions: list[dict],
                          per_class: list[dict], confusions: list[dict], fit_log: list[dict],
                          paired: list[dict], game_rows: list[dict], training_loss_rows: list[dict]) -> None:
    _append_csv(reports / "e3_metrics.csv", [
        "stage", "model_id", "input_code", "target", "split", "cohort_id", "n_train", "n_validation",
        "n_test", "support", "accuracy", "macro_f1", "balanced_accuracy", "log_loss",
        "probabilities_available", "metric_status", "config_hash", "fit_config_hash",
    ], metrics)
    prediction_fields = ["stage", "model_id", "input_code", "target", "pitch_uid", "game_pk", "y_true", "y_pred", "probabilities_available"]
    max_labels = max(len(TARGET_LABELS[target]) for target in TARGET_LABELS)
    prediction_fields.extend(f"probability_{index}" for index in range(max_labels))
    _append_csv(reports / "e3_predictions_validation.csv", prediction_fields, predictions)
    _append_csv(reports / "e3_per_class_metrics.csv", [
        "stage", "model_id", "input_code", "target", "class_id", "support", "precision", "recall", "f1",
    ], per_class)
    _append_csv(reports / "e3_confusion_matrices.csv", [
        "stage", "model_id", "input_code", "target", "true_class_id", "predicted_class_id", "count",
    ], confusions)
    _append_csv(reports / "e3_fit_log.csv", [
        "stage", "model_id", "input_code", "target", "status", "attempt_count", "fit_seconds",
        "config_json", "exception_type", "error", "fit_config_hash",
    ], fit_log)
    _append_csv(reports / "e3_paired_comparisons.csv", [
        "stage", "model_id", "target", "left_input", "right_input", "n_validation_games",
        "mean_game_macro_f1_delta", "min_game_macro_f1_delta", "max_game_macro_f1_delta", "inference_claim",
    ], paired)
    _append_csv(reports / "e3_game_metrics.csv", [
        "stage", "model_id", "input_code", "target", "game_pk", "support", "macro_f1_fixed_labels",
    ], game_rows)
    _append_csv(reports / "e3_training_loss.csv", [
        "stage", "model_id", "input_code", "target", "seed", "epoch", "train_loss", "config_hash", "fit_config_hash",
    ], training_loss_rows)


def run_e3(data, reports_dir: Path) -> dict:
    """Fit the E3 template and fixed D/D+ model matrix on Train, score Validation."""
    reports = Path(reports_dir)
    reports.mkdir(parents=True, exist_ok=True)
    if data.test_target_values_parsed != 0:
        raise ValueError("E3 refuses to run after any Test target values were parsed")
    if any(record.get("split") not in {"train", "validation"} for record in data.records):
        raise ValueError("E3 input records must contain Train/Validation only")
    train_records = sorted((record for record in data.records if record["split"] == "train"), key=lambda row: row["pitch_uid"])
    validation_records = sorted((record for record in data.records if record["split"] == "validation"), key=lambda row: row["pitch_uid"])
    if not train_records or not validation_records:
        raise ValueError("E3 requires non-empty Train and Validation detected-FS cohorts")
    train_games = {str(record["game_pk"]) for record in train_records}
    validation_games = {str(record["game_pk"]) for record in validation_records}
    if train_games & validation_games:
        raise ValueError("E3 Train and Validation game_pk values overlap")

    template_start = time.perf_counter()
    template = fit_train_dtw_template(
        train_records,
        evaluation_records=validation_records,
        template_length=32,
        medoid_candidate_count=64,
        dba_iterations=2,
        window_fraction=0.2,
    )
    template_fit_seconds = time.perf_counter() - template_start
    transform_start = time.perf_counter()
    aligned_train = [transform_prefix_sequence(template, record) for record in train_records]
    aligned_validation = [transform_prefix_sequence(template, record) for record in validation_records]
    transform_seconds = time.perf_counter() - transform_start
    distance_start = time.perf_counter()
    distance_matrices = pairwise_dtw_distance_matrices(aligned_train, aligned_validation, window_fraction=0.2)
    pairwise_seconds = time.perf_counter() - distance_start

    labels_by_target = {
        "zone_id": (np.asarray([record["zone_id"] for record in train_records], dtype=np.int64),
                    np.asarray([record["zone_id"] for record in validation_records], dtype=np.int64)),
        "outside": (np.asarray([record["outside"] for record in train_records], dtype=np.int64),
                    np.asarray([record["outside"] for record in validation_records], dtype=np.int64)),
    }
    prepared = {}
    preprocessor_scope = {}
    for representation in ("D", "D+"):
        preprocessor = fit_train_sequence_preprocessor(aligned_train, representation=representation)
        train_x = np.stack([transform_sequence_preprocessor(preprocessor, row) for row in aligned_train])
        validation_x = np.stack([transform_sequence_preprocessor(preprocessor, row) for row in aligned_validation])
        prepared[representation] = (train_x, validation_x)
        preprocessor_scope[representation] = dict(preprocessor.fit_scope)

    metric_rows: list[dict] = []
    prediction_rows: list[dict] = []
    per_class_rows: list[dict] = []
    confusion_rows: list[dict] = []
    fit_rows: list[dict] = []
    game_rows: list[dict] = []
    training_loss_rows: list[dict] = []
    completed: dict[tuple[str, str, str], list[dict]] = {}
    attempts = {model_id: 0 for model_id in E3_MODEL_IDS}
    failures = []
    model_config = {
        "Q01": {"k": 5, "distance": "shared D path; D+ adds Train-standardized elapsed seconds and duration per matched cell"},
        "Q02": {"pca_components": 16, "logistic_C": 1.0, "solver": "lbfgs", "max_iter": 2000, "class_weight": "balanced"},
        "Q04": {"n_kernels": 1008, "max_dilations_per_kernel": 16, "ridge_alpha": 1.0, "random_state": 42, "probabilities": "not_available; fixed RidgeClassifier, no internal CV"},
        "Q03": {"n_shapelet_samples": 300, "max_shapelets": 20, "max_shapelet_length": 16, "time_limit_minutes": 2, "estimator": "RandomForestClassifier(n_estimators=100, min_samples_leaf=2, class_weight=balanced_subsample)", "random_state": 42},
        "Q05": {"architecture": "2-layer Conv1d", "hidden": 16, "epochs": 20, "batch_size": 64, "seed": 42},
        "Q06": {"architecture": "dilated Conv1d TCN", "hidden": 16, "epochs": 20, "batch_size": 64, "seed": 42},
        "Q07": {"architecture": "GRU", "hidden": 16, "epochs": 20, "batch_size": 64, "seed": 42},
        "Q08": {"architecture": "LSTM", "hidden": 16, "epochs": 20, "batch_size": 64, "seed": 42},
        "Q09": {"architecture": "3-block compact InceptionTime", "filters_per_branch": 8, "kernel_sizes": [3, 5, 7], "epochs": 20, "batch_size": 64, "seed": 42, "validation_split": 0},
        "Q10": {"architecture": "1-layer tiny Transformer encoder", "d_model": 16, "nhead": 2, "epochs": 20, "batch_size": 64, "seed": 42, "validation_split": 0},
    }
    for model_id in E3_MODEL_IDS:
        for representation in ("D", "D+"):
            train_x, validation_x = prepared[representation]
            for target, labels in TARGET_LABELS.items():
                attempts[model_id] += 1
                y_train, y_validation = labels_by_target[target]
                fit_start = time.perf_counter()
                status = "DONE"
                exception_type = ""
                error = ""
                config = model_config[model_id].copy()
                fitted = {}
                fit_hash = ""
                try:
                    if model_id == "Q01":
                        matrix = distance_matrices[representation]
                        train_order = np.asarray([index for index, _ in sorted(enumerate(train_records), key=lambda item: item[1]["pitch_uid"])])
                        prediction, probability = _knn_predictions(matrix[train_order], y_train[train_order], labels, k=5)
                        probabilities_available = True
                        config["distance_matrix_pairs"] = int(matrix.size)
                        config["distance_backend"] = distance_matrices["fit_scope"]["distance_backend"]
                    elif model_id == "Q02":
                        prediction, probability, fitted = _fit_q02(
                            train_x.reshape(len(train_x), -1), y_train,
                            validation_x.reshape(len(validation_x), -1), labels,
                        )
                        config.update(fitted)
                        probabilities_available = True
                    elif model_id == "Q03":
                        model = build_shapelet_classifier()
                        x_train = np.transpose(train_x, (0, 2, 1))
                        x_validation = np.transpose(validation_x, (0, 2, 1))
                        model.fit(x_train, y_train)
                        prediction = np.asarray(model.predict(x_validation), dtype=np.int64)
                        probability = _class_aligned_probabilities(model, x_validation, labels)
                        probabilities_available = True
                        config["probability_estimator"] = "RandomForestClassifier; no internal cross-validation"
                        config["actual_fit_scope"] = "Train only"
                    elif model_id == "Q04":
                        model = build_minirocket_classifier()
                        model.fit(np.transpose(train_x, (0, 2, 1)), y_train)
                        prediction = np.asarray(model.predict(np.transpose(validation_x, (0, 2, 1))), dtype=np.int64)
                        probability = None
                        probabilities_available = False
                        config["estimator"] = "RidgeClassifier(alpha=1.0), fixed and no internal CV"
                    else:
                        prediction, probability, fitted = _fit_torch_model(
                            model_id, train_x, y_train, validation_x, len(labels)
                        )
                        config.update(fitted)
                        probabilities_available = True
                    if prediction.shape != y_validation.shape:
                        raise ValueError("E3 prediction length differs from the Validation cohort")
                    metric = classification_metrics(
                        y_validation,
                        prediction,
                        probability,
                        labels=labels,
                        probabilities_available=probabilities_available,
                    )
                    config_json = json.dumps(config, ensure_ascii=False, sort_keys=True)
                    # Epoch histories are logged artifacts, not fit settings. Keep the
                    # established configuration hash stable when adding that artifact.
                    hash_config = dict(config)
                    hash_config.pop("epoch_train_losses", None)
                    config_hash = __import__("hashlib").sha256(
                        json.dumps(hash_config, ensure_ascii=False, sort_keys=True).encode()
                    ).hexdigest()
                    fit_hash = fit_configuration_hash(config)
                    metric_row = {
                        "stage": "E3", "model_id": model_id, "input_code": representation,
                        "target": target, "split": "validation", "cohort_id": "fs_prefix_common",
                        "n_train": len(train_records), "n_validation": len(validation_records), "n_test": 0,
                        "support": metric["support"], "accuracy": metric["accuracy"],
                        "macro_f1": metric["macro_f1"], "balanced_accuracy": metric["balanced_accuracy"],
                        "log_loss": metric["log_loss"] if metric["log_loss"] is not None else "",
                        "probabilities_available": probabilities_available,
                        "metric_status": "DONE", "config_hash": config_hash, "fit_config_hash": fit_hash,
                    }
                    metric_rows.append(metric_row)
                    per_class_rows.extend({
                        "stage": "E3", "model_id": model_id, "input_code": representation,
                        "target": target, **row,
                    } for row in metric["per_class"])
                    for true_index, true_label in enumerate(labels):
                        for pred_index, pred_label in enumerate(labels):
                            confusion_rows.append({
                                "stage": "E3", "model_id": model_id, "input_code": representation,
                                "target": target, "true_class_id": true_label,
                                "predicted_class_id": pred_label,
                                "count": int(metric["confusion"][true_index, pred_index]),
                            })
                    result_predictions = []
                    for index, record in enumerate(validation_records):
                        row = {
                            "stage": "E3", "model_id": model_id, "input_code": representation,
                            "target": target, "pitch_uid": record["pitch_uid"],
                            "game_pk": record["game_pk"], "y_true": int(y_validation[index]),
                            "y_pred": int(prediction[index]), "probabilities_available": probabilities_available,
                        }
                        if probabilities_available:
                            row.update(_probability_columns(probability, index, labels))
                        result_predictions.append(row)
                        prediction_rows.append(row)
                    completed[(model_id, representation, target)] = result_predictions
                    game_metrics = _per_game_metrics(result_predictions, labels)
                    for game_pk, game_metric in game_metrics.items():
                        game_rows.append({
                            "stage": "E3", "model_id": model_id, "input_code": representation,
                            "target": target, "game_pk": game_pk,
                            "support": game_metric["support"], "macro_f1_fixed_labels": game_metric["macro_f1"],
                        })
                    for epoch, loss in enumerate(fitted.get("epoch_train_losses", ()), start=1):
                        training_loss_rows.append({
                            "stage": "E3", "model_id": model_id, "input_code": representation,
                            "target": target, "seed": int(fitted.get("seed", 42)), "epoch": epoch,
                            "train_loss": float(loss), "config_hash": config_hash, "fit_config_hash": fit_hash,
                        })
                except Exception as exc:
                    status = "FAILED"
                    exception_type = type(exc).__name__
                    error = str(exc)
                    failures.append({
                        "stage": "E3", "model_id": model_id, "input_code": representation,
                        "target": target, "exception_type": exception_type, "error": error,
                    })
                    config_json = json.dumps(config, ensure_ascii=False, sort_keys=True)
                    fit_hash = fit_configuration_hash(config)
                fit_rows.append({
                    "stage": "E3", "model_id": model_id, "input_code": representation,
                    "target": target, "status": status, "attempt_count": 1,
                    "fit_seconds": time.perf_counter() - fit_start,
                    "config_json": config_json,
                    "exception_type": exception_type, "error": error, "fit_config_hash": fit_hash,
                })

    paired_rows = []
    for model_id in E3_MODEL_IDS:
        for target, labels in TARGET_LABELS.items():
            d_rows = completed.get((model_id, "D", target))
            dplus_rows = completed.get((model_id, "D+", target))
            if not d_rows or not dplus_rows:
                continue
            d_metrics = _per_game_metrics(d_rows, labels)
            dplus_metrics = _per_game_metrics(dplus_rows, labels)
            common_games = sorted(set(d_metrics) & set(dplus_metrics))
            differences = [dplus_metrics[game]["macro_f1"] - d_metrics[game]["macro_f1"] for game in common_games]
            paired_rows.append({
                "stage": "E3", "model_id": model_id, "target": target,
                "left_input": "D", "right_input": "D+", "n_validation_games": len(common_games),
                "mean_game_macro_f1_delta": float(np.mean(differences)) if differences else "",
                "min_game_macro_f1_delta": float(np.min(differences)) if differences else "",
                "max_game_macro_f1_delta": float(np.max(differences)) if differences else "",
                "inference_claim": "descriptive only; no inferential test",
            })

    _save_model_artifacts(reports, metric_rows, prediction_rows, per_class_rows, confusion_rows,
                          fit_rows, paired_rows, game_rows, training_loss_rows)
    model_summaries = []
    for model_id in E3_MODEL_IDS:
        model_fits = [row for row in fit_rows if row["model_id"] == model_id]
        completed_fits = sum(row["status"] == "DONE" for row in model_fits)
        failed_fits = sum(row["status"] == "FAILED" for row in model_fits)
        state = "DONE" if completed_fits == 4 and failed_fits == 0 else "FAILED"
        model_summaries.append({
            "model_id": model_id, "implementation_status": "IMPLEMENTED", "status": state,
            "attempt_count": attempts[model_id], "fit_count": completed_fits, "expected_fit_count": 4,
            "failed_fit_count": failed_fits,
            "status_reason": (
                f"E3 D/D+ model-target fits completed: {completed_fits}/4; fixed Train-only preprocessing and budget, Validation scoring only."
                if state == "DONE" else
                f"E3 attempted 4 fixed D/D+ model-target fits; {completed_fits} completed and {failed_fits} failed. See reports/e3_fit_log.csv."
            ),
        })
    model_summaries.append({
        "model_id": "Q11", "implementation_status": "NOT_IMPLEMENTED", "status": "BLOCKED_DEPENDENCY",
        "attempt_count": 0, "fit_count": 0, "expected_fit_count": 0, "failed_fit_count": 0,
        "status_reason": (
            "Q11 is registered for E5 K input. E3 only constructs geometry D/D+; the K keypoint-to-joint mapping, "
            "K representation, and E5 predecessor gate have not been implemented or validated, so no Q11 fit was attempted."
        ),
    })
    done_required_ids = {"Q01", "Q02", "Q04", "Q05", "Q06", "Q07", "Q08"}
    done_required = all(item["status"] == "DONE" for item in model_summaries if item["model_id"] in done_required_ids)
    expected_metrics = len(E3_MODEL_IDS) * len(("D", "D+")) * len(TARGET_LABELS)
    cohort_valid = all(row["support"] == len(validation_records) and row["n_test"] == 0 for row in metric_rows)
    stage_passed = (
        done_required and len(metric_rows) == expected_metrics and cohort_valid
        and len(paired_rows) == len(E3_MODEL_IDS) * len(TARGET_LABELS)
        and data.test_target_values_parsed == 0
    )
    template_path = reports.parent / "outputs/e3_template.npz"
    distance_path = reports.parent / "outputs/e3_dtw_distances.npz"
    template_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        template_path, template=template.template, geometry_center=template.geometry_center,
        geometry_scale=template.geometry_scale, channel_names=np.asarray(template.channel_names),
    )
    np.savez_compressed(distance_path, D=distance_matrices["D"], Dplus=distance_matrices["D+"])
    import hashlib
    try:
        versions = {
            package: importlib.metadata.version(package)
            for package in ("aeon", "scikit-learn", "numba", "numpy", "scipy", "torch", "pandas", "pytest", "matplotlib", "PyYAML", "jupyter_client", "ipykernel", "ipython")
        }
    except importlib.metadata.PackageNotFoundError as exc:
        versions = {"missing_package": str(exc)}
    summary = {
        "stage": "E3", "status": "PASSED" if stage_passed else "FAILED",
        "subgate": "DTW_TEMPLATE_AND_FULL_PAIRWISE_DISTANCES_PASSED" if distance_matrices["fit_scope"]["distance_backend"] == "numba_parallel" else "DTW_TEMPLATE_PASSED_WITH_PYTHON_DISTANCE_BACKEND",
        "synthetic": False, "train_pitches": len(train_records), "train_games": len(train_games),
        "validation_pitches": len(validation_records), "validation_games": len(validation_games),
        "no_fs_excluded": data.n_no_fs_excluded, "no_fs_excluded_by_split": data.no_fs_excluded_by_split,
        "test_target_values_parsed": data.test_target_values_parsed, "test_predictions": 0, "test_metrics": 0,
        "template_fit_scope": dict(template.fit_scope), "template_fit_seconds": template_fit_seconds,
        "template_channel_names": list(template.channel_names), "template_shape": list(template.template.shape),
        "alignment_window_fraction": 0.2, "alignment_input": "Train-fitted prefix DTW barycenter; validation aligns to frozen Train template",
        "d_dplus_path_contract": "D and D+ share the same geometry-only Train-template alignment path; D includes geometry only, D+ appends Train-standardized warped elapsed seconds and original duration",
        "distance_matrix_fit_scope": distance_matrices["fit_scope"] | {"time_scaler": distance_matrices["time_scaler"]},
        "distance_matrix_seconds": pairwise_seconds, "distance_matrix_shape": list(distance_matrices["D"].shape),
        "distance_matrix_finite_pairs": int(np.isfinite(distance_matrices["D"]).sum()),
        "alignment_seconds": transform_seconds, "preprocessing_scope": preprocessor_scope,
        "planned_fit_count": expected_metrics, "completed_fit_count": len(metric_rows),
        "failed_fit_count": len(failures), "validation_metric_rows": len(metric_rows),
        "paired_validation_game_comparisons": len(paired_rows), "model_registry_updates": model_summaries,
        "failures": failures,
        "timing_seconds": {"template_fit": template_fit_seconds, "all_prefix_alignment": transform_seconds, "full_pairwise_matrix": pairwise_seconds},
        "runtime_environment": {"python_version": sys.version.split()[0], "platform": platform.system() + " " + platform.machine(), "versions": versions},
        "artifacts": {
            "template": "outputs/e3_template.npz", "template_sha256": hashlib.sha256(template_path.read_bytes()).hexdigest(),
            "distance_matrix": "outputs/e3_dtw_distances.npz", "distance_matrix_sha256": hashlib.sha256(distance_path.read_bytes()).hexdigest(),
            "metrics": "reports/e3_metrics.csv", "fit_log": "reports/e3_fit_log.csv",
            "validation_predictions": "reports/e3_predictions_validation.csv", "paired_games": "reports/e3_paired_comparisons.csv",
            "training_loss": "reports/e3_training_loss.csv",
        },
        "metric_artifact_counts": {
            "metrics": len(metric_rows), "predictions": len(prediction_rows), "per_class": len(per_class_rows),
            "confusion_cells": len(confusion_rows), "paired_model_target_rows": len(paired_rows),
            "validation_games": len(game_rows), "fit_log_rows": len(fit_rows),
            "training_loss_rows": len(training_loss_rows),
            "training_loss_fit_count": len({(row["model_id"], row["input_code"], row["target"]) for row in training_loss_rows}),
        },
        "models": model_summaries,
        "config_hash_semantics": (
            "Legacy config_hash is a result-sensitive run fingerprint (includes final Train loss; E3 omits per-epoch trace). "
            "fit_config_hash is the deterministic canonical hash of settings/input contract with measured loss fields removed."
        ),
        "neural_training_curve_status": (
            "Per-epoch Train losses are saved for Q05-Q10 only; Validation is never used for training or early stopping."
            if training_loss_rows else "No E3 neural training loss rows were recorded."
        ),
    }
    (reports / "e3_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return summary
