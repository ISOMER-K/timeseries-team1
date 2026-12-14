"""The standalone queue gate validates raw heatmap peaks, not probabilities."""

import csv
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import pytest

from timeseriesdataset import timeseriesdataset as extractor
from timeseriesdataset.tests.test_qc_image_sampling import clip


@pytest.fixture
def verifier_dataset(clip, monkeypatch):
    import pyarrow as pa
    import pyarrow.parquet as pq

    path = Path(__file__).resolve().parents[2] / "reports/cole_validation_recovery_20261105/verify_pitch_extraction.py"
    spec = importlib.util.spec_from_file_location("queue_verifier", path)
    verifier = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(verifier)
    row, video, root = clip
    monkeypatch.setattr(extractor, "MODEL_REVISIONS", {
        "detector_model": verifier.DETECTOR_REVISION, "detector_processor": verifier.DETECTOR_REVISION,
        "pose_model": verifier.POSE_REVISION, "pose_processor": verifier.POSE_REVISION,
    })

    def pose(frames):
        points = np.column_stack((np.arange(17) + 30, np.arange(17) + 40)).astype(np.float32)
        scores = np.full(17, .9, np.float32)
        scores[0] = 1.2
        return [(points.copy(), scores.copy()) for _ in frames]

    monkeypatch.setattr(extractor, "run_vitpose_batch", pose)
    rows = [extractor.process_one_clip({**row, "video_id": "clip-" + pitch, "pitch": pitch,
                                      "pitcher": "Gerrit Cole"}, video_path=video)
            for pitch in ("FF", "SI")]
    with (root / "raw/manifest.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (root / "catalog").mkdir()
    pq.write_table(pa.Table.from_pylist([{"pitch_type_normalized": pitch, "p_throws": "R",
                                        "pitcher_name_source": "Gerrit Cole"} for pitch in ("FF", "SI")]),
                   root / "catalog/pitches.parquet")
    (root / "configs").mkdir()
    (root / "configs/active_run.json").write_text(json.dumps({
        "backend": "cuda:0", "pitcher_selector_version": "v2",
        "detector_model_revision": verifier.DETECTOR_REVISION,
        "vitpose_model_revision": verifier.POSE_REVISION, "precision": {"pose_forward": "fp16"},
    }))
    monkeypatch.setattr(sys, "argv", [str(path), "--dataset-root", str(root), "--expected-rows", "2",
                                    "--expected-ff", "1", "--expected-si", "1",
                                    "--expected-pitcher", "Gerrit Cole", "--expected-hand", "R"])
    return verifier, rows


def test_queue_verifier_accepts_finite_heatmap_peaks_above_one(verifier_dataset, capsys):
    verifier, rows = verifier_dataset
    before = {Path(row[key]): Path(row[key]).read_bytes() for row in rows for key in ("keypoint_file", "detection_file")}
    assert verifier.main() == 0
    report = json.loads(capsys.readouterr().out)
    assert report["valid"] is True
    assert report["verified_npz_rows"] == 2
    assert {path: path.read_bytes() for path in before} == before


@pytest.mark.parametrize("corruption", ["infinity", "nan_alignment", "duplicate_pts", "fingerprint", "trace_pts"])
def test_queue_verifier_keeps_structural_and_provenance_gates(verifier_dataset, capsys, corruption):
    verifier, rows = verifier_dataset
    path = Path(rows[0]["detection_file" if corruption == "trace_pts" else "keypoint_file"])
    with np.load(path, allow_pickle=False) as source:
        payload = {key: source[key].copy() for key in source.files}
    if corruption == "infinity":
        payload["keypoint_scores"][0, 0] = np.inf
    elif corruption == "nan_alignment":
        payload["keypoint_scores"][0, 0] = np.nan
    elif corruption == "duplicate_pts":
        payload["pts"][1] = payload["pts"][0]
    elif corruption == "fingerprint":
        payload["extraction_fingerprint"] = np.asarray("0" * 64)
    else:
        payload["pts"][0] += 1
    np.savez_compressed(path, **payload)
    assert verifier.main() == 2
    report = json.loads(capsys.readouterr().out)
    assert report["valid"] is False
    assert report["problems"]
    assert all("outside [0,1]" not in problem for problem in report["problems"])
