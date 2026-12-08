"""Execute the generated viewer JavaScript with controlled media/DOM events."""

from __future__ import annotations

import json
import re
import shutil
import subprocess

import pytest

from timeseriesdataset.pilot_validation import render_qc_viewer


def _run_viewer(tmp_path, clips, assertions):
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is required to execute offline QC viewer behavior tests")
    page = render_qc_viewer(tmp_path / "index.html", clips).read_text(encoding="utf-8")
    # Use the real form's options so defaults and exported answers are exercised.
    options = {}
    for select_id, body in re.findall(r'<select id="([^"]+)"[^>]*>(.*?)</select>', page, re.S):
        options[select_id] = [
            value if value is not None else text
            for value, text in (
                (match.group(1), match.group(2))
                for match in re.finditer(r'<option(?: value="([^"]*)")?[^>]*>(.*?)</option>', body)
            )
        ]
    script = page.split("<script>", 1)[1].split("</script>", 1)[0]
    harness = r"""
const assert = require('node:assert/strict');
const selectOptions = __OPTIONS__;
const elements = new Map();
const context = new Proxy({}, {get: (target, key) => target[key] ?? (() => {})});
function element(id) {
  if (!elements.has(id)) {
    const values = selectOptions[id] || [];
    elements.set(id, {value: values[0] || '', options: values.map(value => ({value})),
      style: {}, checked: false, textContent: '', innerHTML: '', clientWidth: 1280,
      width: 1280, height: 720, handlers: {},
      getContext: () => context,
      addEventListener(name, handler) {this.handlers[name] = handler},
      appendChild(child) {this.options.push(child)},
    });
  }
  return elements.get(id);
}
const media = element('video');
Object.assign(media, {paused: true, seeking: false, readyState: 2,
  videoWidth: 1280, videoHeight: 720, _currentTime: 0,
  pause() {this.paused = true},
  load() {this._currentTime = 0; this.seeking = false},
  requestVideoFrameCallback() {},
});
Object.defineProperty(media, 'currentTime', {
  get() {return this._currentTime},
  set(value) {this._currentTime = value; this.seeking = true; this.handlers.seeking?.()},
});
const document = {getElementById: element, createElement: () => ({})};
const requestAnimationFrame = () => {};
element('threshold').value = '0.3';
function present(time) {
  media._currentTime = time;
  media.seeking = false;
  onVideoFrame(0, {mediaTime: time});
}
""".replace("__OPTIONS__", json.dumps(options))
    completed = subprocess.run(
        [node, "-e", harness + script + "\n" + assertions],
        capture_output=True, text=True, check=False,
    )
    assert completed.returncode == 0, completed.stderr


def _clip(**overrides):
    return {
        "video_asset_id": "asset-a", "video_id": "video-a", "pitch_uid": "pitch-a",
        "frame_indices": [170, 171], "pts": [258948, 260451],
        "timestamps_sec": [2.8772, 2.8939], "source_time_origin_sec": 0.0,
        "fps": 59.94, "annotation": {"review_status": "unreviewed"},
        **overrides,
    }


def test_generated_viewer_starts_and_displays_metadata_without_a_pose_frame(tmp_path):
    _run_viewer(tmp_path, [_clip()], r"""
assert.equal(framePosition, null);
assert.ok(element('metrics').innerHTML.includes('59.94'));
assert.ok(element('metrics').innerHTML.includes('unavailable'));
assert.ok(element('jointTable').innerHTML.includes('left_wrist'));
""")


def test_switching_clips_does_not_export_previous_positive_review(tmp_path):
    reviewed = {
        "reviewer": "reviewer-one", "review_status": "reviewed",
        "camera_view": "center_field", "playback_sync_correct": "yes",
        "pitcher_selection_correct": "yes", "pose_belongs_to_selected_person": "yes",
        "pitcher_track_continuous": "yes", "left_right_joint_mapping_correct": "yes",
        "critical_joint_localization_acceptable": "yes", "shot_boundary_correct": "yes",
        "pitch_coverage_complete": "yes", "tracking_risk": "low",
        "pose_quality": "usable", "qc_status": "pass",
    }
    _run_viewer(tmp_path, [_clip(annotation=reviewed), _clip(video_asset_id="asset-b")], r"""
selectClip(1);
element('reviewer').value = 'reviewer-two';
const exported = collectAnnotation();
assert.equal(exported.review_status, 'unreviewed');
assert.equal(exported.playback_sync_correct, null);
assert.equal(exported.pitcher_selection_correct, null);
assert.equal(exported.camera_view, null);
assert.equal(exported.tracking_risk, 'unknown');
assert.equal(exported.pose_quality, 'unknown');
assert.equal(exported.qc_status, 'review');
selectClip(0);
assert.equal(collectAnnotation().pitcher_selection_correct, 'yes');
""")


def test_seek_hides_stale_pose_and_blocks_landmarks_until_frame_is_presented(tmp_path):
    _run_viewer(tmp_path, [_clip()], r"""
present(2.8772);
assert.equal(framePosition, 0);
element('frame').value = '1';
element('frame').oninput();
assert.equal(framePosition, null, 'seek target is not yet the displayed video frame');
assert.equal(storeGroundTruth(9, 2, 100, 200), false);
assert.equal((currentClip().annotation.keypoint_ground_truth || []).length, 0);
media.seeking = false;
media.handlers.seeked();
assert.equal(framePosition, null, 'seeked alone does not establish presented-frame PTS');
present(2.8939);
assert.equal(framePosition, 1);
// currentTime can differ from the frame timestamp supplied by the compositor.
media._currentTime = 2.8772;
assert.equal(storeGroundTruth(9, 2, 100, 200), true);
assert.equal(currentClip().annotation.keypoint_ground_truth[0].frame_index, 171);
assert.equal(currentClip().annotation.keypoint_ground_truth[0].pts, 260451);
""")


def test_presented_frame_mapping_keeps_origin_offsets_and_hides_internal_gaps(tmp_path):
    _run_viewer(tmp_path, [_clip(
        frame_indices=[238, 239, 280], timestamps_sec=[4.2206, 4.2373, 4.9206],
        source_time_origin_sec=0.25,
    )], r"""
present(0);
assert.equal(framePosition, null);
present(3.9706);
assert.equal(framePosition, 0);
present(3.9873);
assert.equal(framePosition, 1);
present(4.3);
assert.equal(framePosition, null);
present(4.6706);
assert.equal(framePosition, 2);
present(4.8);
assert.equal(framePosition, null);
""")


@pytest.mark.parametrize("first_frame,times,pts,fps", [
    # Source values copied read-only from verified/optimized_1 raw and trace NPZ.
    (170, [2.877188888888889, 2.893866666666667], [258947, 260448], 59.56451719649672),
    (238, [3.9706333333333332, 3.987311111111111], [357357, 358858], 59.92014346312538),
], ids=["brubaker", "quintana"])
def test_reported_clips_use_exact_source_times_without_segment_relative_offset(
    tmp_path, first_frame, times, pts, fps,
):
    _run_viewer(tmp_path, [_clip(
        frame_indices=[first_frame, first_frame + 1], timestamps_sec=times, pts=pts, fps=fps,
    )], """
present(0);
assert.equal(framePosition, null);
present(clips[0].timestamps_sec[0]);
assert.equal(framePosition, 0);
element('frame').value = '1';
element('frame').oninput();
assert.equal(media.currentTime, clips[0].timestamps_sec[1]);
assert.equal(framePosition, null);
present(clips[0].timestamps_sec[1]);
assert.equal(framePosition, 1);
assert.equal(storeGroundTruth(9, 2, 100, 200), true);
assert.equal(currentClip().annotation.keypoint_ground_truth[0].frame_index, %d);
assert.equal(currentClip().annotation.keypoint_ground_truth[0].pts, %d);
""" % (first_frame + 1, pts[1]))


def test_native_seek_and_clip_switch_clear_the_last_presented_frame(tmp_path):
    _run_viewer(tmp_path, [_clip(), _clip(video_asset_id="asset-b")], r"""
present(2.8772);
assert.equal(framePosition, 0);
media.currentTime = 2.8939;
assert.equal(framePosition, null);
assert.equal(storeGroundTruth(9, 2, 100, 200), false);
present(2.8939);
selectClip(1);
media._currentTime = 2.8772;
draw();
assert.equal(framePosition, null, 'a different clip needs its own presented-frame timestamp');
assert.equal(storeGroundTruth(9, 2, 100, 200), false);
""")


def test_fallback_playback_does_not_draw_seek_target_before_decode(tmp_path):
    _run_viewer(tmp_path, [_clip()], r"""
delete media.requestVideoFrameCallback;
media.paused = false;
media.currentTime = 2.8939;
animateFallback();
assert.equal(framePosition, null);
media.seeking = false;
animateFallback();
assert.equal(framePosition, 1);
""")


def test_selector_qc_and_all_detector_boxes_are_visible_as_opt_in_overlays(tmp_path):
    clip = _clip(
        selector_frame_qc=[{
            "frame_index": 170, "status": "REVIEW", "track_id": -1,
            "pitcher_score": 0.812, "position_score": 0.91,
            "temporal_track_score": 0.84, "pose_consistency_score": 0.42,
            "reason_codes": ["pitcher_candidate_ambiguous"],
        }],
        selector_all_person_boxes=[[{
            "box": [10, 10, 30, 70], "track_id": 2, "confidence": 0.91,
        }]],
        selector_joint_valid_mask=[[True] * 17],
        keypoint_scores=[[0.9] * 17, [0.9] * 17],
        keypoints_xy=[[[640, 360]] * 17, [[640, 360]] * 17],
    )
    _run_viewer(tmp_path, [clip], r"""
present(2.8772);
assert.ok(element('metrics').innerHTML.includes('pitcher_candidate_ambiguous'));
assert.ok(element('metrics').innerHTML.includes('0.812'));
assert.ok(element('frameReadout').textContent.includes('Selector REVIEW'));
element('showAllDetections').checked = true;
element('showAllDetections').onchange();
element('showJointMask').checked = true;
element('showJointMask').onchange();
assert.ok(element('metrics').innerHTML.includes('Selected track ID'));
""")
