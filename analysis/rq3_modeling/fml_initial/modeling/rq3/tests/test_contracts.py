from pathlib import Path
import importlib.util
import json
import hashlib

import numpy as np
import pandas as pd
import pytest

from modeling.rq3.data import DataPaths, SequenceStore, load_linked_dataset
from modeling.rq3.features import TrainOnlySequenceTransformer, TrainOnlyTransformer, build_sequence_batch
from modeling.rq3.metrics import evaluate_predictions
from modeling.rq3.models import FrequencyPrior, MultinomialLogisticRegression, SmallGRUClassifier, make_lightgbm_classifier
from modeling.rq3.pipeline import assert_config_ready, assert_test_evaluation_allowed, run_development_smoke, split_run_frames, validate_split_manifest
from modeling.rq3.schema import RAW_ZONES, ZONE_TO_CLASS, map_raw_zones, validate_feature_selection


PROJECT_ROOT = Path(__file__).resolve().parents[3]
SPLIT_DIR = PROJECT_ROOT / "modeling" / "splits" / "Gerrit_Cole_FF_split_v1"


def test_locked_manifest_preserves_games_pitches_zones_and_no_overlap():
    """Catch a changed split, pitch assigned twice, game crossing splits, or zone drift."""
    manifest = pd.read_csv(SPLIT_DIR / "split_manifest_v1.csv", dtype={"game_pk": str})
    summary = validate_split_manifest(manifest)

    assert summary["pitch_counts"] == {"train": 1040, "validation": 249, "test": 333}
    assert summary["game_counts"] == {"train": 43, "validation": 10, "test": 13}
    assert summary["pitch_uid_unique"] is True
    assert summary["game_split_overlap"] == []
    assert summary["raw_zone_counts"] == {
        "train": {1: 21, 2: 21, 3: 32, 4: 26, 5: 41, 6: 69, 7: 46, 8: 51, 9: 76, 11: 230, 12: 126, 13: 87, 14: 214},
        "validation": {1: 6, 2: 6, 3: 8, 4: 6, 5: 11, 6: 13, 7: 10, 8: 12, 9: 18, 11: 57, 12: 34, 13: 18, 14: 50},
        "test": {1: 8, 2: 7, 3: 11, 4: 10, 5: 13, 6: 18, 7: 12, 8: 20, 9: 25, 11: 76, 12: 35, 13: 29, 14: 69},
    }
    assignment_rows = sorted(set(zip(manifest["game_pk"].astype(str), manifest["split"].astype(str))))
    assignment_bytes = "\n".join(f"{game_pk},{split}" for game_pk, split in assignment_rows).encode()
    assert hashlib.sha256(assignment_bytes).hexdigest() == "6ece1d3471ead50cde46691ce57fdf4e940575f413764841194725a94ae9d8cf"
    for split in ("train", "validation", "test"):
        split_manifest = pd.read_csv(SPLIT_DIR / f"{split}_manifest_v1.csv", dtype={"game_pk": str})
        assert set(split_manifest["pitch_uid"]) == set(manifest.loc[manifest["split"] == split, "pitch_uid"])


def test_zone_encoding_keeps_original_labels_and_rejects_zone_10():
    raw = [1, 9, 11, 14]
    assert RAW_ZONES == (1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12, 13, 14)
    assert ZONE_TO_CLASS == {1: 0, 2: 1, 3: 2, 4: 3, 5: 4, 6: 5, 7: 6, 8: 7, 9: 8, 11: 9, 12: 10, 13: 11, 14: 12}
    assert map_raw_zones(raw).tolist() == [0, 8, 9, 12]
    with pytest.raises(ValueError, match="zone"):
        map_raw_zones([10])


def test_loader_links_feature_rows_labels_manifest_and_keyed_sequences(tmp_path):
    scalar_path = tmp_path / "scalar.csv"
    labels_path = tmp_path / "labels.csv"
    manifest_path = tmp_path / "manifest.csv"
    npz_path = tmp_path / "sequences.npz"
    pd.DataFrame(
        [
            {"pitch_uid": "p1", "video_id": "v1", "game_id": 100, "scalar_x": 1.0},
            {"pitch_uid": "p2", "video_id": "v2", "game_id": 200, "scalar_x": 2.0},
            {"pitch_uid": "p3", "video_id": "v3", "game_id": 300, "scalar_x": 3.0},
        ]
    ).to_csv(scalar_path, index=False)
    pd.DataFrame(
        [
            {"pitch_uid": "p1", "video_id": "v1", "game_pk": 100, "zone_source_raw": 1, "balls": 0},
            {"pitch_uid": "p2", "video_id": "v2", "game_pk": 200, "zone_source_raw": 11, "balls": 2},
            {"pitch_uid": "p3", "video_id": "v3", "game_pk": 300, "zone_source_raw": 14, "balls": 1},
        ]
    ).to_csv(labels_path, index=False)
    pd.DataFrame(
        [
            {"split": "train", "pitch_uid": "p1", "video_id": "v1", "game_pk": 100, "zone_source_raw": 1},
            {"split": "validation", "pitch_uid": "p2", "video_id": "v2", "game_pk": 200, "zone_source_raw": 11},
            {"split": "test", "pitch_uid": "p3", "video_id": "v3", "game_pk": 300, "zone_source_raw": 14},
        ]
    ).to_csv(manifest_path, index=False)
    np.savez_compressed(
        npz_path,
        video_id=np.asarray(["v2", "v1", "v3"]),
        length=np.asarray([2, 1, 3]),
        X=np.arange(6, dtype=np.float32).reshape(6, 1),
        valid_mask=np.ones((6, 1), dtype=bool),
        interp_mask=np.zeros((6, 1), dtype=bool),
        timestamps_sec=np.arange(6, dtype=float),
        frame_indices=np.arange(6),
        phase=np.zeros(6, dtype=np.int8),
        rel_br=np.arange(6, dtype=np.int16),
        feature_names=np.asarray(["f0"]),
    )

    linked = load_linked_dataset(DataPaths(scalar_path, labels_path, npz_path, manifest_path))
    assert linked.frame["pitch_uid"].tolist() == ["p1", "p2", "p3"]
    assert linked.frame["target"].tolist() == [0, 9, 12]
    assert linked.sequences.get("v1").values[:, 0].tolist() == [2.0]
    assert linked.sequences.get("v2").values[:, 0].tolist() == [0.0, 1.0]

    labels = pd.read_csv(labels_path)
    labels.loc[labels["pitch_uid"] == "p2", "zone_source_raw"] = 9
    labels.to_csv(labels_path, index=False)
    with pytest.raises(ValueError, match="raw zones do not match"):
        load_linked_dataset(DataPaths(scalar_path, labels_path, npz_path, manifest_path))


def test_feature_gate_blocks_targets_ids_future_and_all_data_templates():
    metadata = pd.DataFrame(
        [
            {"name": "plate_z", "available_at": "post_release", "alignment_scope": "none", "fit_scope": "none"},
            {"name": "pitch_uid", "available_at": "pre_pitch", "alignment_scope": "none", "fit_scope": "none"},
            {"name": "late_feature", "available_at": "post_release", "alignment_scope": "none", "fit_scope": "none"},
            {"name": "template_distance", "available_at": "cutoff", "alignment_scope": "prefix", "fit_scope": "all_data (template)"},
        ]
    )
    for name in ["plate_z", "pitch_uid", "late_feature", "template_distance", "release_speed_mph"]:
        with pytest.raises(ValueError):
            validate_feature_selection([name], metadata, cutoff="pre_release")


def test_rq3_feature_dictionary_allows_only_explicit_prefix_families_and_blocks_dtw():
    dictionary = pd.DataFrame([
        {"family": "S_", "available_at": "cutoff", "alignment_scope": "none", "fit_scope": "none", "note": "retrospective event timing"},
        {"family": "T_dur_*, T_delta_*, T_slope_*, T_time_*_to_cutoff_ms, T_peak_*, T_tpeak_*", "available_at": "cutoff", "alignment_scope": "none", "fit_scope": "none", "note": "retrospective event timing"},
        {"family": "P_*", "available_at": "cutoff", "alignment_scope": "prefix", "fit_scope": "all_data (template)", "note": "template includes evaluation games"},
    ])
    validate_feature_selection(["S_bc_glove_shoulder_x"], dictionary, cutoff="fs")
    validate_feature_selection(["T_dur_onset_pkh_ms"], dictionary, cutoff="fs")
    with pytest.raises(ValueError, match="all data"):
        validate_feature_selection(["P_cost"], dictionary, cutoff="fs")


def test_train_only_transformer_uses_training_statistics_and_categories():
    train = pd.DataFrame({"numeric": [1.0, 3.0], "side": ["L", "R"]})
    valid = pd.DataFrame({"numeric": [100.0], "side": ["X"]})
    transformer = TrainOnlyTransformer(numeric_columns=["numeric"], categorical_columns=["side"])
    train_x = transformer.fit_transform(train)
    valid_x = transformer.transform(valid)

    assert transformer.numeric_mean_["numeric"] == 2.0
    assert np.allclose(train_x[:, 0], [-1.0, 1.0])
    assert np.isclose(valid_x[0, 0], 98.0)
    assert valid_x.shape == train_x[:1].shape
    assert valid_x[0, 1:].sum() == 0.0  # unseen category was not fitted on validation


def test_common_metrics_keep_all_13_classes_and_define_unsupported_recall_as_null():
    y = np.asarray([0, 0, 1, 1])
    predicted = np.asarray([0, 1, 1, 1])
    probabilities = np.zeros((4, 13), dtype=float)
    probabilities[0, 0], probabilities[0, 1] = 0.8, 0.2
    probabilities[1, 0], probabilities[1, 1] = 0.4, 0.6
    probabilities[2, 0], probabilities[2, 1] = 0.2, 0.8
    probabilities[3, 0], probabilities[3, 1] = 0.1, 0.9

    result = evaluate_predictions(y, predicted, probabilities)
    assert result["macro_f1"] == pytest.approx(1.4666666667 / 13)
    assert result["balanced_accuracy"] == pytest.approx(0.75)
    assert result["per_zone_recall"]["1"] == pytest.approx(0.5)
    assert result["per_zone_recall"]["2"] == 1.0
    assert result["per_zone_recall"]["3"] is None
    assert np.asarray(result["confusion_matrix"]).shape == (13, 13)
    assert result["log_loss"] == pytest.approx(float(-np.mean(np.log([0.8, 0.4, 0.8, 0.9]))))


def test_frequency_prior_and_multinomial_logistic_return_fixed_class_width():
    x = np.asarray([[0.0], [1.0], [2.0], [3.0]])
    y = np.asarray([0, 0, 1, 12])
    prior = FrequencyPrior().fit(x, y)
    assert prior.predict_proba(x[:1]).shape == (1, 13)
    assert np.allclose(prior.predict_proba(x[:1])[0, [0, 1, 12]], [0.5, 0.25, 0.25])

    model = MultinomialLogisticRegression(max_epochs=30, learning_rate=0.05)
    model.fit(x, y)
    prob = model.predict_proba(x)
    assert prob.shape == (4, 13)
    assert np.isfinite(prob).all()
    assert np.allclose(prob.sum(axis=1), 1.0)


def test_unresolved_research_features_and_cutoff_block_real_run():
    pending = {"families": {name: {"status": "pending_rq2", "features": [], "cutoff": None} for name in ["S", "U", "T", "Q"]}}
    with pytest.raises(ValueError, match="RQ2"):
        assert_config_ready(pending, family="S")
    with pytest.raises(ValueError, match="non-context"):
        assert_config_ready({"context_only": {"features": ["game_pk"]}}, family="context_only")


def test_test_evaluation_requires_final_design_and_frozen_model_selection():
    with pytest.raises(ValueError, match="frozen"):
        assert_test_evaluation_allowed({"test_evaluation": {"study_decisions_finalized": True, "model_selection_frozen": False}})
    assert_test_evaluation_allowed({"test_evaluation": {"study_decisions_finalized": True, "model_selection_frozen": True}})


def test_development_smoke_executes_models_without_research_data_or_test():
    result = run_development_smoke()
    assert result["run_type"] == "development_smoke"
    assert result["uses_research_data"] is False
    assert result["evaluates_research_test"] is False
    assert result["models_executed"][:2] == ["frequency_prior", "multinomial_logistic_regression"]
    if importlib.util.find_spec("torch") is not None:
        assert "small_gru_q" in result["models_executed"]
    if importlib.util.find_spec("lightgbm") is None:
        assert any(item.startswith("lightgbm:") for item in result["optional_models_skipped"])


def test_final_test_frame_is_separate_from_validation_selection_frame():
    frame = pd.DataFrame({
        "split": ["train", "validation", "test"],
        "pitch_uid": ["train-pitch", "validation-pitch", "test-pitch"],
    })
    train, validation, evaluation = split_run_frames(frame, "test")
    assert train["pitch_uid"].tolist() == ["train-pitch"]
    assert validation["pitch_uid"].tolist() == ["validation-pitch"]
    assert evaluation["pitch_uid"].tolist() == ["test-pitch"]


def test_q_window_selection_and_sequence_scaling_fit_training_frames_only():
    store = SequenceStore({
        "video_id": np.asarray(["v_train", "v_valid"]),
        "length": np.asarray([3, 3]),
        "X": np.asarray([[0, 0], [2, 20], [4, 40], [100, 1000], [102, 1020], [104, 1040]], dtype=np.float32),
        "valid_mask": np.ones((6, 2), dtype=bool),
        "interp_mask": np.zeros((6, 2), dtype=bool),
        "timestamps_sec": np.arange(6, dtype=float),
        "frame_indices": np.arange(6),
        "phase": np.zeros(6, dtype=np.int8),
        "rel_br": np.asarray([0, 1, 2, 0, 1, 2]),
        "feature_names": np.asarray(["f0", "f1"]),
    })
    train_frame = pd.DataFrame([{"pitch_uid": "p_train", "video_id": "v_train"}])
    valid_frame = pd.DataFrame([{"pitch_uid": "p_valid", "video_id": "v_valid"}])
    options = {"feature_names": ["f0", "f1"], "time_field": "rel_br", "start_value": 1, "end_value": 2}
    train = build_sequence_batch(train_frame, store, **options)
    valid = build_sequence_batch(valid_frame, store, **options)
    transform = TrainOnlySequenceTransformer(include_interpolated_values=True, append_valid_mask=False).fit(train)
    valid_x = transform.transform(valid)

    assert train.values[0, :, 0].tolist() == [2.0, 4.0]
    assert transform.mean_.tolist() == [3.0, 30.0]
    assert np.allclose(valid_x[0, :, 0], [99.0, 101.0])
    assert valid.sequence_mask.tolist() == [[True, True]]


def test_optional_lightgbm_and_gru_dependencies_fail_with_install_guidance_or_run():
    if importlib.util.find_spec("lightgbm") is None:
        with pytest.raises(RuntimeError, match="LightGBM is optional"):
            make_lightgbm_classifier()
    else:
        assert make_lightgbm_classifier() is not None

    x_train = np.zeros((26, 3, 1), dtype=np.float32)
    mask_train = np.ones((26, 3), dtype=bool)
    y_train = np.tile(np.arange(13), 2)
    x_valid = np.zeros((13, 3, 1), dtype=np.float32)
    mask_valid = np.ones((13, 3), dtype=bool)
    y_valid = np.arange(13)
    gru = SmallGRUClassifier(input_size=1, hidden_size=4, epochs=2, patience=2, batch_size=13)
    if importlib.util.find_spec("torch") is None:
        with pytest.raises(RuntimeError, match="PyTorch is optional"):
            gru.fit(x_train, mask_train, y_train, validation_data=(x_valid, mask_valid, y_valid))
    else:
        gru.fit(x_train, mask_train, y_train, validation_data=(x_valid, mask_valid, y_valid))
        assert gru.predict_proba(x_valid, mask_valid).shape == (13, 13)


def test_visualization_notebook_is_valid_json_with_compilable_cells():
    notebook_path = PROJECT_ROOT / "modeling" / "rq3" / "rq3_modeling_visualization.ipynb"
    notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
    assert notebook["nbformat"] == 4
    for index, cell in enumerate(notebook["cells"]):
        if cell["cell_type"] == "code":
            compile("".join(cell["source"]), f"{notebook_path}:cell-{index}", "exec")

