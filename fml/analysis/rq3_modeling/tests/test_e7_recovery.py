import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/recover_e7_from_predictions.py"


def _recovery_module():
    if not SCRIPT.is_file():
        raise AssertionError("existing-prediction recovery CLI is missing")
    spec = importlib.util.spec_from_file_location("recover_e7_from_predictions", SCRIPT)
    if spec is None or spec.loader is None:
        raise AssertionError("recovery CLI could not be loaded")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class E7RecoveryTests(unittest.TestCase):
    def _frozen_pairs(self):
        rows = [
            {"stage": "E3", "model_id": "Q04", "input_code": "D+", "target": "zone_id"},
            {"stage": "E3", "model_id": "Q06", "input_code": "D", "target": "zone_id"},
            {"stage": "E3", "model_id": "Q06", "input_code": "D+", "target": "zone_id"},
        ]
        pair_specs = (
            ("P05", "E3", "Q06", "D", "D+", "zone_id"),
            ("P05", "E3", "Q08", "D", "D+", "outside"),
            ("P06", "E4", "Q06", "D_matched", "R_time", "zone_id"),
            ("P06", "E4", "Q08", "D_matched", "R_time", "outside"),
            ("P07", "E5", "Q07", "R_time", "K_time", "zone_id"),
            ("P07", "E5", "Q06", "R_time", "K_time", "outside"),
        )
        winners = []
        for pair_id, stage, model_id, left, right, target in pair_specs:
            winners.append({
                "comparison_id": pair_id, "stage": stage, "model_id": model_id,
                "left_input": left, "right_input": right, "target": target,
            })
            if pair_id == "P05" and target == "zone_id":
                continue
            rows.extend([
                {"stage": stage, "model_id": model_id, "input_code": left, "target": target},
                {"stage": stage, "model_id": model_id, "input_code": right, "target": target},
            ])
        return rows, winners

    def test_p05_zone_pair_uses_frozen_q06_rows_when_q04_dplus_comes_first(self):
        recovery = _recovery_module()
        frozen, winners = self._frozen_pairs()

        resolved = recovery.resolve_recovery_pairs(frozen, winners)

        p05 = next(row for row in resolved if row["comparison_id"] == "P05" and row["target"] == "zone_id")
        self.assertEqual(p05["left_candidate"]["model_id"], "Q06")
        self.assertEqual(p05["right_candidate"]["model_id"], "Q06")
        self.assertEqual(p05["left_candidate"]["input_code"], "D")
        self.assertEqual(p05["right_candidate"]["input_code"], "D+")

    def test_preflight_rejects_duplicate_condition_pitch_rows(self):
        recovery = _recovery_module()
        base = {
            "stage": "E1", "model_id": "B1", "input_code": "NONE", "target": "zone_id",
            "pitch_uid": "p1", "game_pk": "g1", "predicted_label": "0",
            "probabilities_available": "false",
        }

        with self.assertRaisesRegex(ValueError, "duplicate.*condition/pitch"):
            recovery.validate_prediction_rows(
                [base, dict(base)], [{k: base[k] for k in ("stage", "model_id", "input_code", "target")}],
                [{"pitch_uid": "p1", "video_id": "v1", "game_pk": "g1"}],
                expected_prediction_rows=2,
                expected_prediction_sha256=None,
                expected_full_count=1,
                expected_fs_count=1,
            )

    def test_prediction_schema_rejects_truth_columns_but_allows_target_metadata(self):
        recovery = _recovery_module()
        fields = [
            "stage", "model_id", "input_code", "target", "pitch_uid", "game_pk",
            "predicted_label", "probabilities_available",
            *[f"probability_{label}" for label in range(13)],
        ]
        recovery.validate_prediction_fields(fields)

        with self.assertRaisesRegex(ValueError, "target/truth columns"):
            recovery.validate_prediction_fields(fields + ["zone_id"])

    def test_preflight_rejects_pitch_game_mapping_changes_between_conditions(self):
        recovery = _recovery_module()
        frozen = [
            {"stage": "E1", "model_id": "B1", "input_code": "NONE", "target": "zone_id"},
            {"stage": "E3", "model_id": "Q06", "input_code": "D", "target": "zone_id"},
        ]
        rows = []
        for condition, game_overrides in ((frozen[0], {}), (frozen[1], {"p2": "wrong-game"})):
            for pitch, game in (("p1", "g1"), ("p2", "g2")):
                rows.append(condition | {
                    "pitch_uid": pitch, "game_pk": game_overrides.get(pitch, game),
                    "predicted_label": "0", "probabilities_available": "false",
                })

        with self.assertRaisesRegex(ValueError, "game_pk"):
            recovery.validate_prediction_rows(
                rows, frozen, [{"pitch_uid": "p1", "game_pk": "g1"}, {"pitch_uid": "p2", "game_pk": "g2"}],
                expected_prediction_rows=4, expected_prediction_sha256=None,
                expected_full_count=2, expected_fs_count=2, expected_test_games=None,
            )

    def test_recovery_target_join_checks_game_and_exact_pitch_coverage(self):
        recovery = _recovery_module()
        manifest = [{"pitch_uid": f"p{i}", "video_id": f"v{i}", "game_pk": f"g{i % 13}"}
                    for i in range(333)]
        targets = [{
            "pitch_uid": row["pitch_uid"], "video_id": row["video_id"],
            "game_pk": "wrong-game" if row["pitch_uid"] == "p0" else row["game_pk"],
            "zone_source_raw": "1", "zone_id": "0", "field_status": "observed",
        } for row in manifest]

        with self.assertRaisesRegex(ValueError, "game_pk"):
            recovery.join_recovery_targets(manifest, targets)

    def test_e8_builder_reports_recovery_and_preserves_original_failure(self):
        builder_path = ROOT / "scripts/build_e8_notebook.py"
        spec = importlib.util.spec_from_file_location("build_e8_notebook", builder_path)
        builder = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(builder)

        notebook = builder.build_notebook_payload()
        source = "\n".join(
            "".join(cell.get("source", [])) for cell in notebook["cells"]
        )

        self.assertIn("e7_metrics.csv", source)
        self.assertIn("e7_paired_comparisons.csv", source)
        self.assertIn("e7_confusion_matrices.csv", source)
        self.assertIn("matplotlib.pyplot", source)
        self.assertGreaterEqual(source.count("plt.subplots"), 3)
        self.assertIn("bootstrap_macro_f1_ci_low", source)
        self.assertIn("macro_f1", source)
        self.assertIn("e7_post_target_failure_amendment.json", source)
        self.assertIn("technical rescoring", source)
        self.assertIn("lineterminator", source)
        self.assertNotIn("outputs/e7_test_predictions.csv", source)
        self.assertNotIn("labels_context.csv", source)
        for index, cell in enumerate(notebook["cells"]):
            if cell["cell_type"] == "code":
                compile("".join(cell["source"]), f"e8_cell_{index}", "exec")

    def test_fixed_label_metrics_keep_absent_zone_classes_at_zero_support(self):
        recovery = _recovery_module()
        probabilities = np.full(13, 1 / 13)
        condition = ("E1", "B1", "NONE", "zone_id")
        selected = [
            {"pitch_uid": "p1", "game_pk": "g1", "predicted_label": 0,
             "probabilities": probabilities, "probabilities_available": True},
            {"pitch_uid": "p2", "game_pk": "g2", "predicted_label": 1,
             "probabilities": probabilities, "probabilities_available": True},
        ]
        validated = {"fs_prefix_ids": ["p1", "p2"], "by_condition": {condition: selected}}
        targets = {"p1": {"zone_id": 0}, "p2": {"zone_id": 1}}

        metrics, confusion, _ = recovery._metric_rows(validated, targets)

        self.assertEqual(len(metrics), 2)
        self.assertTrue(all(row["class_support_12"] == 0 for row in metrics))
        self.assertTrue(all(row["class_recall_12"] == 0 for row in metrics))
        self.assertEqual(len(confusion), 26)
        self.assertTrue(all(row["true_class_id"] == 12 and row["true_class_support"] == 0
                            for row in confusion if row["true_class_id"] == 12))

    def test_paired_bootstrap_receives_identical_pitch_game_rows(self):
        recovery = _recovery_module()
        pitches = ["p1", "p2", "p3", "p4"]
        games = {"p1": "g1", "p2": "g1", "p3": "g2", "p4": "g2"}
        pairs = []
        normalized = {}
        specs = (
            ("P05", "E3", "Q06", "D", "D+", "zone_id"),
            ("P05", "E3", "Q08", "D", "D+", "outside"),
            ("P06", "E4", "Q06", "D_matched", "R_time", "zone_id"),
            ("P06", "E4", "Q08", "D_matched", "R_time", "outside"),
            ("P07", "E5", "Q07", "R_time", "K_time", "zone_id"),
            ("P07", "E5", "Q06", "R_time", "K_time", "outside"),
        )
        for pair_id, stage, model, left_input, right_input, target in specs:
            left = {"stage": stage, "model_id": model, "input_code": left_input, "target": target}
            right = {"stage": stage, "model_id": model, "input_code": right_input, "target": target}
            pairs.append({
                "comparison_id": pair_id, "stage": stage, "model_id": model, "target": target,
                "left_input": left_input, "right_input": right_input,
                "left_candidate": left, "right_candidate": right,
            })
            truth = {pitch: (index % 2) if target == "outside" else index for index, pitch in enumerate(pitches)}
            for side, condition in (("left", left), ("right", right)):
                normalized[tuple(condition[key] for key in ("stage", "model_id", "input_code", "target"))] = {
                    pitch: {
                        "stage": stage, "model_id": model, "input_code": condition["input_code"],
                        "target": target, "pitch_uid": pitch, "game_pk": games[pitch],
                        "y_true": truth[pitch], "y_pred": truth[pitch], "probabilities": None,
                        "probabilities_available": False, "split": "test",
                    } for pitch in pitches
                }

        result = recovery._paired_rows({"fs_prefix_ids": pitches}, pairs, normalized, replicates=100)

        self.assertEqual(len(result), 6)
        self.assertTrue(all(row["n_common_pitches"] == 4 and row["n_test_games"] == 2 for row in result))

    def test_missing_recovery_authorization_is_rejected_before_target_loader(self):
        recovery = _recovery_module()
        loaded = []

        def target_loader():
            loaded.append(True)
            raise AssertionError("target loader must not run without recovery authorization")

        with tempfile.TemporaryDirectory() as temp_dir:
            missing_auth = Path(temp_dir) / "missing_authorization.json"
            with self.assertRaisesRegex(RuntimeError, "authorization"):
                recovery.execute_authorized_recovery(
                    authorization_path=missing_auth,
                    expected_authorization={},
                    target_loader=target_loader,
                )

        self.assertEqual(loaded, [])

    def test_stale_recovery_authorization_is_rejected_before_target_loader(self):
        recovery = _recovery_module()
        loaded = []
        expected = {
            "authorization_type": "E7_EXISTING_PREDICTION_RECOVERY",
            "recovery_scoring_authorized": True,
            "preflight_sha256": "current-preflight",
        }
        with tempfile.TemporaryDirectory() as temp_dir:
            stale_auth = Path(temp_dir) / "authorization.json"
            stale_auth.write_text(json.dumps(expected | {"preflight_sha256": "stale-preflight"}))
            with self.assertRaisesRegex(RuntimeError, "preflight_sha256"):
                recovery.execute_authorized_recovery(
                    authorization_path=stale_auth,
                    expected_authorization=expected,
                    target_loader=lambda: loaded.append(True),
                )
        self.assertEqual(loaded, [])

    def test_selection_lock_file_and_payload_hashes_are_bound_to_amendment(self):
        recovery = _recovery_module()
        with tempfile.TemporaryDirectory() as temp_dir:
            lock_path = Path(temp_dir) / "selection_lock.json"
            lock_path.write_text('{"lock_sha256":"payload-a"}')
            digest = recovery.sha256_file(lock_path)
            amendment = {
                "reviewed_lock_file_sha256": digest,
                "selection_lock_current_file_sha256": digest,
                "reviewed_lock_payload_sha256": "payload-a",
            }
            self.assertEqual(recovery._verify_selection_lock_hashes(
                lock_path, {"lock_sha256": "payload-a"}, amendment,
            ), digest)

            with self.assertRaisesRegex(ValueError, "file hash"):
                recovery._verify_selection_lock_hashes(
                    lock_path, {"lock_sha256": "payload-a"}, amendment | {"reviewed_lock_file_sha256": "wrong"},
                )
            with self.assertRaisesRegex(ValueError, "payload hash"):
                recovery._verify_selection_lock_hashes(
                    lock_path, {"lock_sha256": "payload-a"}, amendment | {"reviewed_lock_payload_sha256": "wrong"},
                )

    def test_empty_delivery_root_is_rejected_before_path_conversion(self):
        recovery = _recovery_module()
        with self.assertRaisesRegex(RuntimeError, "delivery-root"):
            recovery.resolve_delivery_root(None, "")
        with self.assertRaisesRegex(RuntimeError, "delivery-root"):
            recovery.resolve_delivery_root("", None)

    def test_audit_hashes_exclude_the_audit_file_from_its_output_hash_map(self):
        recovery = _recovery_module()
        with tempfile.TemporaryDirectory() as temp_dir:
            output = Path(temp_dir) / "e7_metrics.csv"
            output.write_text("metric\n")
            audit = recovery._finalize_audit_hashes({"status": "test"}, [output])

        self.assertEqual(set(audit["output_sha256"]), {"e7_metrics.csv"})
        digest = audit.pop("audit_payload_sha256_excluding_digest")
        self.assertEqual(digest, recovery._canonical_sha256(audit))


if __name__ == "__main__":
    unittest.main()
