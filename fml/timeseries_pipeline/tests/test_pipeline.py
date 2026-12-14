from __future__ import annotations

import csv
import copy
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from timeseries_pipeline.adapters import (GameSplitAdapter, InputValidationAdapter,
                                          IntegratedReportAdapter, ScopedTargetAdapter,
                                          StageAdapter, StageBlocked, UnavailableAdapter,
                                          StageContext, StageOutcome)
from timeseries_pipeline.config import DEFAULT_CONFIG, load_config
from timeseries_pipeline.runner import _validate_adapter_audit, run_pipeline
from timeseries_pipeline.schema import InputSchemaError, inspect_manifest, validate_pose
from timeseries_pipeline.split import SplitBlocked, build_game_split, validate_game_split


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class Dataset:
    def __init__(self, root: Path, games: int = 9, pitch_uid: bool = True, game_pk: bool = True):
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)
        self.pose_path = self.root / "synthetic.npz"
        names = np.array([
            "nose", "left_eye", "right_eye", "left_ear", "right_ear", "left_shoulder",
            "right_shoulder", "left_elbow", "right_elbow", "left_wrist", "right_wrist",
            "left_hip", "right_hip", "left_knee", "right_knee", "left_ankle", "right_ankle",
        ])
        np.savez(self.pose_path,
                 keypoints_xy=np.zeros((4, 17, 2), dtype=np.float32),
                 keypoint_scores=np.ones((4, 17), dtype=np.float32),
                 timestamps_sec=np.array([0.0, 0.02, 0.04, 0.06], dtype=np.float32),
                 frame_indices=np.arange(4, dtype=np.int32), keypoint_names=names)
        self.manifest = self.root / "manifest.csv"
        fields = ["video_id", "pitch_uid", "game_pk", "group_key_source", "identity_method",
                  "identity_evidence_json", "pitcher", "date", "season", "pitch", "fps",
                  "keypoint_file", "zone_num"]
        if not pitch_uid:
            fields.remove("pitch_uid")
        if not game_pk:
            fields.remove("game_pk")
        rows = []
        for i in range(games):
            row = {"video_id": f"video-{i}", "pitch_uid": f"pitch-{i}", "game_pk": f"game-{i}",
                   "group_key_source": "game_pk" if game_pk else "",
                   "identity_method": "synthetic_exact_id_join" if game_pk else "",
                   "identity_evidence_json": json.dumps({"fixture": "synthetic"}) if game_pk else "",
                   "pitcher": "Synthetic Pitcher(R)", "date": f"2024-04-{i+1:02d}", "season": "2024",
                   "pitch": "FF", "fps": "50", "keypoint_file": self.pose_path.name,
                   "zone_num": str(i % 13 + 1)}
            rows.append({field: row[field] for field in fields})
        self.write_rows(fields, rows)

    def write_rows(self, fields, rows):
        with self.manifest.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)


class StageCounter(StageAdapter):
    def __init__(self, stage: str, counter: dict[str, int], *, fail: bool = False):
        self.stage = stage
        self.counter = counter
        self.fail = fail

    def run(self, context: StageContext) -> StageOutcome:
        self.counter[self.stage] = self.counter.get(self.stage, 0) + 1
        if self.fail:
            raise StageBlocked("fixture failure")
        output = context.output_dir
        details = {}
        if self.stage == "preprocessing":
            self.assert_raw_manifest(context)
            path = output / "prepared_ids.csv"
            with context.input_manifest.open("r", encoding="utf-8-sig", newline="") as stream:
                rows = list(csv.DictReader(stream))
            with path.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=["pitch_uid", "game_pk"])
                writer.writeheader()
                for row in rows:
                    writer.writerow({"pitch_uid": row["pitch_uid"], "game_pk": row["game_pk"]})
            return StageOutcome(artifacts=["prepared_ids.csv"])
        if self.stage == "feature_bank":
            source = next(path for path in context.allowed_inputs if path.name == "prepared_ids.csv")
            with source.open("r", encoding="utf-8", newline="") as stream:
                rows = list(csv.DictReader(stream))
            target = output / "features.csv"
            with target.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=["pitch_uid", "game_pk", "feature_x"])
                writer.writeheader()
                for i, row in enumerate(rows):
                    writer.writerow({**row, "feature_x": i / 10})
            registry = output / "feature_registry.json"
            registry.write_text(json.dumps({"registry_version": 1, "features": [{
                "name": "feature_x", "formula": "synthetic fixture", "unit": "unitless", "joints": [],
                "coordinate_frame": "synthetic", "mask_policy": "none", "fit_scope": "none",
                "uses_cross_pitch_reference": False, "uses_dtw_template": False, "uses_target": False,
                "uses_test_data_for_fit": False, "availability": "per_pitch_full_sequence",
                "depends_on_future_frames": True, "realtime_claim_allowed": False,
            }]}), encoding="utf-8")
            return StageOutcome(artifacts=["features.csv", "feature_registry.json"])
        if self.stage == "rq1":
            names = {path.name for path in context.allowed_inputs}
            expected = {"train_features.csv", "validation_features.csv", "test_features.csv",
                        "train_ids.csv", "validation_ids.csv", "test_ids.csv", "split_lock.json",
                        "feature_registry.json"}
            if names != expected:
                raise AssertionError(f"RQ1 access boundary mismatch: {names}")
            if context.input_manifest is not None:
                raise AssertionError("RQ1 received the raw manifest instead of its frozen, feature-only inputs")
            if any("target" in name or name.endswith("_targets.csv") for name in names):
                raise AssertionError(f"RQ1 received target access: {names}")
            details = {"data_scope": "all_cohort_pose", "target_accessed": False,
                       "rq3_candidate_scope": "train"}
        if self.stage == "rq2":
            names = {path.name for path in context.allowed_inputs}
            if not {"train_targets.csv", "train_features.csv", "feature_registry.json"} <= names:
                raise AssertionError(f"RQ2 train-only inputs missing: {names}")
            if {"validation_targets.csv", "test_targets.csv", "validation_features.csv", "test_features.csv"} & names:
                raise AssertionError(f"RQ2 received held-out inputs: {names}")
            if context.input_manifest is not None or "selected_rows" in context.validation:
                raise AssertionError("RQ2 received raw/unpartitioned metadata")
            details = {"target_scope": "train"}
        if self.stage == "rq3_selection":
            names = {path.name for path in context.allowed_inputs}
            if "train_targets.csv" not in names or "validation_targets.csv" not in names or "feature_registry.json" not in names:
                raise AssertionError(f"RQ3 selection must receive Train and Validation labels: {names}")
            if "test_targets.csv" in names or "test_features.csv" in names:
                raise AssertionError("RQ3 selection received Test")
            details = {"selection_scope": "train_validation", "feature_selection_fit_scope": "train",
                       "learned_transform_fit_scope": "train",
                       "dtw_template_fit_scope": "not_used", "test_accessed": False}
        if self.stage == "rq3_test_evaluation":
            names = {path.name for path in context.allowed_inputs}
            if "test_manifest.csv" not in names or "test_features.csv" not in names or "test_targets.csv" not in names:
                raise AssertionError(f"authorized Test adapter lacks Test-only inputs: {names}")
            details = {"model_fit_scope": "train_validation", "feature_selection_fit_scope": "train",
                       "learned_transform_fit_scope": "train",
                       "dtw_template_fit_scope": "not_used", "test_accessed_after_freeze": True,
                       "existing_test_predictions_reused": False}
        path = output / f"{self.stage}.txt"
        path.write_text(self.stage, encoding="utf-8")
        return StageOutcome(artifacts=[path.name], details=details)

    @staticmethod
    def assert_raw_manifest(context):
        if context.input_manifest is None:
            raise AssertionError("preprocessing adapter should receive the source manifest")


def _adapters(calls: dict[str, int], fail: str | None = None):
    return {
        "input_validation": InputValidationAdapter(),
        "preprocessing": StageCounter("preprocessing", calls, fail=fail == "preprocessing"),
        "feature_bank": StageCounter("feature_bank", calls, fail=fail == "feature_bank"),
        "split_freeze": GameSplitAdapter(),
        "train_target_access": ScopedTargetAdapter("train"),
        "rq1": StageCounter("rq1", calls, fail=fail == "rq1"),
        "rq2": StageCounter("rq2", calls, fail=fail == "rq2"),
        "validation_target_access": ScopedTargetAdapter("validation"),
        "rq3_selection": StageCounter("rq3_selection", calls, fail=fail == "rq3_selection"),
        "rq3_test_evaluation": StageCounter("rq3_test_evaluation", calls, fail=fail == "rq3_test_evaluation"),
        "integrated_report": IntegratedReportAdapter(),
    }


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.dataset = Dataset(self.root / "input")
        self.config, _ = load_config(DEFAULT_CONFIG)
        self.config["split"] = {"train": 0.6, "validation": 0.2, "test": 0.2, "seed": 42}
        self.config_path = self.root / "config.json"
        self.output = self.root / "run"
        self.write_config()

    def write_config(self, config=None):
        config = self.config if config is None else config
        self.config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")

    def test_valid_input_and_keypoint_schema(self):
        report = inspect_manifest(self.dataset.manifest, self.config["cohort"])
        self.assertEqual(report["rows_selected"], 9)
        self.assertTrue(report["group_identity"]["pitch_uid_column_present"])
        self.assertEqual(validate_pose(self.dataset.pose_path)["joints"], 17)

    def test_pose_validation_allows_nan_missing_markers_but_rejects_infinities(self):
        with np.load(self.dataset.pose_path, allow_pickle=False) as archive:
            payload = {name: archive[name] for name in archive.files}
        payload["keypoints_xy"][0, 0, 0] = np.nan
        payload["keypoint_scores"][0, 0] = np.nan
        np.savez(self.dataset.pose_path, **payload)
        self.assertEqual(validate_pose(self.dataset.pose_path)["joints"], 17)

        for key, index in (("keypoints_xy", (0, 0, 0)), ("keypoint_scores", (0, 0))):
            invalid = {name: value.copy() for name, value in payload.items()}
            invalid[key][index] = np.inf
            np.savez(self.dataset.pose_path, **invalid)
            with self.subTest(key=key), self.assertRaisesRegex(InputSchemaError, "contains infinite values"):
                validate_pose(self.dataset.pose_path)

    def test_invalid_metadata_alias_and_season_are_rejected(self):
        fields, rows = self._read_manifest()
        rows[0]["season"] = "2023"
        self.dataset.write_rows(fields, rows)
        with self.assertRaisesRegex(InputSchemaError, "season conflicts"):
            inspect_manifest(self.dataset.manifest, self.config["cohort"])

    def test_invalid_input_is_recorded_and_blocks_every_downstream_stage(self):
        fields, rows = self._read_manifest()
        rows[0]["fps"] = "not-a-number"
        self.dataset.write_rows(fields, rows)
        result = run_pipeline(self.dataset.manifest, self.config_path, self.output, adapters=_adapters({}))
        self.assertEqual(result["stages"]["input_validation"]["status"], "failed")
        self.assertTrue(all(result["stages"][name]["status"] == "blocked"
                            for name in result["stages"] if name not in {"input_validation", "integrated_report"}))
        self.assertTrue((self.output / "attempts" / result["attempt_id"] / "integrated_report.json").is_file())

    def test_missing_pitch_uid_or_game_pk_blocks_group_split(self):
        no_ids = Dataset(self.root / "legacy", pitch_uid=False, game_pk=False)
        report = inspect_manifest(no_ids.manifest, self.config["cohort"])
        with self.assertRaisesRegex(SplitBlocked, "no pitch_uid"):
            build_game_split(report["selected_rows"], self.config["split"], self.root / "split")

    def test_game_pk_and_pitch_uid_do_not_cross_splits(self):
        report = inspect_manifest(self.dataset.manifest, self.config["cohort"])
        built = build_game_split(report["selected_rows"], self.config["split"], self.root / "split")
        manifests = {}
        for name in ("train", "validation", "test"):
            with (self.root / "split" / f"{name}_manifest.csv").open(newline="", encoding="utf-8") as stream:
                manifests[name] = list(csv.DictReader(stream))
        summary = validate_game_split(manifests)
        self.assertEqual(sum(item["games"] for item in summary.values()), 9)
        self.assertFalse(built["details"]["target_values_read_for_assignment"])
        self.assertNotIn("zone_num", manifests["train"][0])
        split_lock = json.loads((self.root / "split" / "split_lock.json").read_text(encoding="utf-8"))
        self.assertFalse(split_lock["target_values_read_for_assignment"])
        game = manifests["train"][0]["game_pk"]
        copied = dict(manifests["train"][0])
        manifests["test"].append(copied)
        with self.assertRaisesRegex(SplitBlocked, "overlap"):
            validate_game_split(manifests)

    def test_split_refuses_conflicting_pitch_game_or_feature_target_leak(self):
        report = inspect_manifest(self.dataset.manifest, self.config["cohort"])
        rows = [dict(row) for row in report["selected_rows"]]
        rows[1]["pitch_uid"] = rows[0]["pitch_uid"]
        with self.assertRaisesRegex(SplitBlocked, "multiple game_pk"):
            build_game_split(rows, self.config["split"], self.root / "conflict")

    def test_split_requires_explicit_verified_game_identity_provenance(self):
        report = inspect_manifest(self.dataset.manifest, self.config["cohort"])
        variants = (
            ("group_key_source", "date_proxy"),
            ("identity_method", ""),
            ("identity_evidence_json", "{}"),
            ("identity_evidence_json", "not-json"),
        )
        for field, value in variants:
            with self.subTest(field=field, value=value):
                rows = [dict(row) for row in report["selected_rows"]]
                rows[0][field] = value
                with self.assertRaisesRegex(SplitBlocked, "lacks game_pk provenance"):
                    build_game_split(rows, self.config["split"], self.root / f"bad-{field}")

    def test_failed_stage_blocks_all_dependents_but_writes_diagnostic_report(self):
        calls: dict[str, int] = {}
        result = run_pipeline(self.dataset.manifest, self.config_path, self.output,
                              adapters=_adapters(calls, fail="preprocessing"))
        self.assertEqual(result["stages"]["preprocessing"]["status"], "blocked")
        self.assertEqual(result["stages"]["feature_bank"]["status"], "blocked")
        self.assertEqual(result["stages"]["rq1"]["status"], "blocked")
        self.assertEqual(result["stages"]["integrated_report"]["status"], "completed_with_blockers")
        self.assertNotIn("feature_bank", calls)
        report_path = self.output / "cache" / "integrated_report" / result["stages"]["integrated_report"]["fingerprint"] / "integrated_report.json"
        self.assertTrue(report_path.is_file())

    def test_cache_reuses_valid_stages_and_rq3_config_invalidates_only_downstream(self):
        self.write_config()
        calls: dict[str, int] = {}
        first = run_pipeline(self.dataset.manifest, self.config_path, self.output, adapters=_adapters(calls))
        self.assertEqual(first["stages"]["split_freeze"]["status"], "success")
        self.assertEqual(first["stages"]["rq2"]["status"], "success")
        self.assertEqual(first["stages"]["rq3_test_evaluation"]["status"], "blocked")
        second = run_pipeline(self.dataset.manifest, self.config_path, self.output, resume=True, adapters=_adapters(calls))
        for name in ("input_validation", "preprocessing", "feature_bank", "split_freeze", "rq1", "rq2", "rq3_selection"):
            self.assertTrue(second["stages"][name]["cache_hit"], name)
        self.assertEqual(calls["rq2"], 1)
        changed = copy.deepcopy(self.config)
        changed["rq3"] = {"protocol_id": "updated-freeze"}
        self.write_config(changed)
        third = run_pipeline(self.dataset.manifest, self.config_path, self.output, resume=True, adapters=_adapters(calls))
        for name in ("input_validation", "preprocessing", "feature_bank", "split_freeze", "rq1", "rq2"):
            self.assertTrue(third["stages"][name]["cache_hit"], name)
        self.assertFalse(third["stages"]["rq3_selection"]["cache_hit"])
        self.assertEqual(calls["rq3_selection"], 2)
        self.assertNotIn("rq3_test_evaluation", calls)

    def test_test_label_change_does_not_rerun_preprocessing_or_expose_test_targets(self):
        self.write_config()
        calls: dict[str, int] = {}
        first = run_pipeline(self.dataset.manifest, self.config_path, self.output, adapters=_adapters(calls))
        split_dir = self.output / "cache" / "split_freeze" / first["stages"]["split_freeze"]["fingerprint"]
        with (split_dir / "test_ids.csv").open("r", encoding="utf-8", newline="") as stream:
            test_pitch = next(csv.DictReader(stream))["pitch_uid"]
        fields, rows = self._read_manifest()
        for row in rows:
            if row["pitch_uid"] == test_pitch:
                row["zone_num"] = "99"
        self.dataset.write_rows(fields, rows)
        second = run_pipeline(self.dataset.manifest, self.config_path, self.output, resume=True, adapters=_adapters(calls))
        self.assertFalse(second["stages"]["input_validation"]["cache_hit"])
        for name in ("preprocessing", "feature_bank", "split_freeze", "rq1", "train_target_access", "rq2",
                     "validation_target_access", "rq3_selection"):
            self.assertTrue(second["stages"][name]["cache_hit"], name)
        self.assertEqual(second["stages"]["rq3_test_evaluation"]["status"], "blocked")
        self.assertNotIn("rq3_test_evaluation", calls)
        self.assertFalse(any((self.output / "cache" / "rq3_test_evaluation").rglob("test_targets.csv")))

    def test_test_access_runs_only_with_frozen_protocol_and_explicit_authorization(self):
        authorization = self.root / "test_access.json"
        authorization.write_text(json.dumps({
            "record_id": "new-cohort-test-approval-1", "protocol_frozen": True,
            "selection_frozen": True, "test_access_authorized": True,
        }), encoding="utf-8")
        configured = copy.deepcopy(self.config)
        configured["evaluation"] = {"enabled": True, "protocol_frozen": True,
                                    "selection_frozen": True, "authorization_record": "test_access.json"}
        self.write_config(configured)
        calls: dict[str, int] = {}
        result = run_pipeline(self.dataset.manifest, self.config_path, self.output, adapters=_adapters(calls))
        self.assertEqual(result["stages"]["rq3_test_evaluation"]["status"], "success")
        self.assertEqual(calls["rq3_test_evaluation"], 1)
        self.assertEqual(result["overall_status"], "success")

    def test_unconnected_rq2_does_not_open_train_targets(self):
        self.write_config()
        calls: dict[str, int] = {}
        adapters = _adapters(calls)
        adapters["rq2"] = UnavailableAdapter("rq2", "fixture has no RQ2 implementation")
        result = run_pipeline(self.dataset.manifest, self.config_path, self.output, adapters=adapters)
        self.assertEqual(result["stages"]["train_target_access"]["status"], "blocked")
        self.assertIn("Train target cells were not opened", result["stages"]["train_target_access"]["message"])
        target_stage = result["stages"]["train_target_access"]
        self.assertFalse(target_stage.get("artifacts"))
        self.assertFalse(any((self.output / "cache").rglob("train_targets.csv")))

    def test_feature_bank_label_column_blocks_split(self):
        self.write_config()
        calls: dict[str, int] = {}
        adapters = _adapters(calls)
        class LeakyFeatureBank(StageAdapter):
            def run(self, context):
                rows_path = next(path for path in context.allowed_inputs if path.name == "prepared_ids.csv")
                with rows_path.open("r", encoding="utf-8", newline="") as stream:
                    rows = list(csv.DictReader(stream))
                path = context.output_dir / "features.csv"
                with path.open("w", encoding="utf-8", newline="") as stream:
                    writer = csv.DictWriter(stream, fieldnames=["pitch_uid", "game_pk", "zone_num"])
                    writer.writeheader()
                    for row in rows:
                        writer.writerow({"pitch_uid": row["pitch_uid"], "game_pk": row["game_pk"], "zone_num": "1"})
                registry = context.output_dir / "feature_registry.json"
                registry.write_text(json.dumps({"registry_version": 1, "features": []}), encoding="utf-8")
                return StageOutcome(artifacts=["features.csv", "feature_registry.json"])
        adapters["feature_bank"] = LeakyFeatureBank()
        result = run_pipeline(self.dataset.manifest, self.config_path, self.output, adapters=adapters)
        self.assertEqual(result["stages"]["split_freeze"]["status"], "blocked")
        self.assertIn("must not be features", result["stages"]["split_freeze"]["message"])

    def test_feature_bank_cannot_fit_scalers_or_dtw_templates_before_split(self):
        self.write_config()
        calls: dict[str, int] = {}
        adapters = _adapters(calls)
        class FittedFeatureBank(StageAdapter):
            def run(self, context):
                outcome = StageCounter("feature_bank", calls).run(context)
                registry_path = context.output_dir / "feature_registry.json"
                registry = json.loads(registry_path.read_text(encoding="utf-8"))
                registry["features"][0]["fit_scope"] = "all_pitches"
                registry["features"][0]["uses_dtw_template"] = True
                registry_path.write_text(json.dumps(registry), encoding="utf-8")
                return outcome
        adapters["feature_bank"] = FittedFeatureBank()
        result = run_pipeline(self.dataset.manifest, self.config_path, self.output, adapters=adapters)
        self.assertEqual(result["stages"]["split_freeze"]["status"], "blocked")
        self.assertIn("fits or uses a cohort reference", result["stages"]["split_freeze"]["message"])

    def test_rq3_selection_must_report_train_only_fit_scopes(self):
        self.write_config()
        calls: dict[str, int] = {}
        adapters = _adapters(calls)
        class LeakyRQ3Selection(StageAdapter):
            def run(self, context):
                outcome = StageCounter("rq3_selection", calls).run(context)
                outcome.details["learned_transform_fit_scope"] = "train_validation"
                return outcome
        adapters["rq3_selection"] = LeakyRQ3Selection()
        result = run_pipeline(self.dataset.manifest, self.config_path, self.output, adapters=adapters)
        self.assertEqual(result["stages"]["rq3_selection"]["status"], "blocked")
        self.assertIn("Train/fold only", result["stages"]["rq3_selection"]["message"])
        self.assertEqual(result["stages"]["rq3_test_evaluation"]["status"], "blocked")

    def test_rq1_requires_label_free_scope_and_train_only_candidate_recomputation(self):
        valid = {"data_scope": "all_cohort_pose", "target_accessed": False,
                 "rq3_candidate_scope": "training_folds"}
        _validate_adapter_audit("rq1", valid)
        for invalid in (
            {**valid, "target_accessed": True},
            {**valid, "rq3_candidate_scope": "all_cohort"},
            {key: value for key, value in valid.items() if key != "target_accessed"},
        ):
            with self.subTest(invalid=invalid), self.assertRaises(StageBlocked):
                _validate_adapter_audit("rq1", invalid)

    def test_test_access_requires_frozen_protocol_selection_and_record(self):
        self.write_config()
        calls: dict[str, int] = {}
        result = run_pipeline(self.dataset.manifest, self.config_path, self.output, adapters=_adapters(calls))
        self.assertEqual(result["stages"]["rq3_test_evaluation"]["status"], "blocked")
        self.assertIn("evaluation.enabled is false", result["stages"]["rq3_test_evaluation"]["message"])
        self.assertNotIn("rq3_test_evaluation", calls)

    def test_cole_data_and_existing_analysis_files_are_unchanged_by_synthetic_pipeline_run(self):
        repo = Path(__file__).resolve().parents[2]
        protected_roots = [repo / "data/preprocessed/GerritCole_30fps_v1",
                           repo / "analysis"]
        references = [path for root in protected_roots if root.is_dir() for path in root.rglob("*") if path.is_file()]
        before = {str(path): _sha(path) for path in references}
        self.write_config()
        run_pipeline(self.dataset.manifest, self.config_path, self.output, adapters=_adapters({}))
        after = {str(path): _sha(path) for path in references if path.is_file()}
        self.assertEqual(after, before)

    def _read_manifest(self):
        with self.dataset.manifest.open("r", encoding="utf-8", newline="") as stream:
            reader = csv.DictReader(stream)
            return list(reader.fieldnames), list(reader)


if __name__ == "__main__":
    unittest.main(verbosity=2)
