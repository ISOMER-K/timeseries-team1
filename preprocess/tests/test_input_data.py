"""Input-boundary tests; never execute preprocessing or modify shared data."""
from pathlib import Path
import sys
import tempfile
import unittest
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from input_data import (COCO17, InputDataError, load_raw_pose, manifest_path,
                        preserve_metadata, read_manifest)


class InputDataTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        (self.root / 'keypoints').mkdir()
        n = 6
        self.pose = dict(keypoints_xy=np.ones((n, 17, 2)), keypoint_scores=np.ones((n, 17)),
            timestamps_sec=np.arange(n)/30, pitcher_boxes_xyxy=np.ones((n, 4)),
            scene_cut_score=np.zeros(n), frame_indices=np.arange(n),
            keypoint_names=np.array(COCO17), future_embedding=np.ones((n, 3)))
        self.path = self.root/'keypoints'/'abc.npz'
        np.savez(self.path, **self.pose)
        self.row = dict(video_id='abc', pitcher='Example(R)', date='2022-05-01', pitch='FF',
            fps=30, status='success', keypoint_file='keypoints/abc.npz', source_frame_count=10,
            processed_frame_count=n, segment_start_frame=0, segment_end_frame=5,
            segment_duration_seconds=5/30, segment_quality_score=1, scene_cut_count=0,
            segment_competing_quality_score=np.nan, target_zone_class='left', future_metric=42)

    def tearDown(self):
        self.temp.cleanup()

    def save_manifest(self, rows=None, name='clip_manifest.csv'):
        path = self.root/name
        pd.DataFrame(rows if rows is not None else [self.row]).to_csv(path, index=False)
        return path

    def test_clip_schema_aliases_and_extra_columns(self):
        self.save_manifest()
        out = read_manifest(self.root, profile='triage')
        self.assertEqual(out.loc[0, 'season'], 2022)
        self.assertEqual(out.loc[0, 'play_id'], 'abc')
        self.assertEqual(out.loc[0, 'original_frame_count'], 10)
        self.assertEqual(out.loc[0, 'raw_frame_count'], 6)
        self.assertEqual(out.loc[0, 'throwing_hand'], 'R')
        self.assertEqual(out.loc[0, 'target_zone_class'], 'left')
        self.assertEqual(out.loc[0, 'future_metric'], 42)
        self.assertEqual(out.loc[0, 'pose_quality_status'], 'unknown')
        self.assertTrue(pd.isna(out.loc[0, 'competitor_segment_quality_score']))
        self.assertIn('pose_quality_status', out.loc[0, 'input_metadata_missing'])

    def test_legacy_schema_keeps_ids_and_existing_values(self):
        row = dict(self.row, video_id='play-abc', play_id='abc', season=2022,
                   pose_quality_status='valid', original_frame_count=10, raw_frame_count=6)
        row.pop('source_frame_count');row.pop('processed_frame_count')
        self.save_manifest([row], name='manifest.csv')
        out = read_manifest(self.root)
        self.assertEqual(out.loc[0, 'video_id'], 'play-abc')
        self.assertEqual(out.loc[0, 'play_id'], 'abc')
        self.assertEqual(out.loc[0, 'pose_quality_status'], 'valid')

    def test_pose_content_unchanged_including_extra_fields_and_missing_values(self):
        self.pose['keypoints_xy'][2, 3] = np.nan
        np.savez(self.path, **self.pose)
        self.save_manifest()
        loaded = load_raw_pose(self.root, self.row['keypoint_file'])
        self.assertEqual(set(loaded), set(self.pose))
        for k in loaded:
            if np.issubdtype(loaded[k].dtype, np.number):
                self.assertTrue(np.array_equal(loaded[k], self.pose[k], equal_nan=True), k)
            else:
                self.assertTrue(np.array_equal(loaded[k], self.pose[k]), k)
        self.assertEqual(loaded['keypoint_scores'][2, 3], 1)  # No cleaning performed.

    def test_ambiguous_manifest_requires_explicit_path(self):
        path = self.save_manifest()
        self.save_manifest(name='manifest.csv')
        with self.assertRaisesRegex(InputDataError, 'Both'):
            manifest_path(self.root)
        self.assertEqual(len(read_manifest(path)), 1)

    def test_left_unknown_and_conflicting_handedness_rejected(self):
        for pitcher, explicit in [('Example(L)', None), ('Example', None), ('Example(R)', 'L')]:
            row = dict(self.row, pitcher=pitcher)
            if explicit is not None:row['throws'] = explicit
            self.save_manifest([row])
            with self.assertRaises(InputDataError):read_manifest(self.root)

    def test_right_handedness_can_be_explicit(self):
        self.save_manifest([dict(self.row, pitcher='Example', throwing_hand='right')])
        self.assertEqual(read_manifest(self.root).loc[0, 'throwing_hand'], 'R')

    def test_duplicate_ids_rejected(self):
        self.save_manifest([self.row, self.row])
        with self.assertRaisesRegex(InputDataError, 'unique'):read_manifest(self.root)

    def test_conflicting_alias_and_season_rejected(self):
        for row in [dict(self.row, original_frame_count=99), dict(self.row, season=2023)]:
            self.save_manifest([row])
            with self.assertRaises(InputDataError):read_manifest(self.root)

    def test_missing_required_metadata_is_not_fabricated(self):
        row = self.row.copy();row.pop('fps');self.save_manifest([row])
        with self.assertRaisesRegex(InputDataError, 'fps'):read_manifest(self.root)
        row = self.row.copy();row.pop('scene_cut_count');self.save_manifest([row])
        with self.assertRaisesRegex(InputDataError, 'scene_cut_count'):read_manifest(self.root, profile='triage')

    def test_unknown_quality_remains_unknown_after_rereading(self):
        path = self.save_manifest()
        normalized = read_manifest(self.root)
        normalized.to_csv(path, index=False)
        again = read_manifest(self.root)
        self.assertIn('pose_quality_status', again.loc[0, 'input_metadata_missing'])

    def test_required_numeric_missing_value_is_not_fabricated(self):
        self.save_manifest([dict(self.row, scene_cut_count=np.nan)])
        with self.assertRaisesRegex(InputDataError, 'scene_cut_count'):read_manifest(self.root, profile='triage')

    def test_missing_file_is_explicit_and_metadata_only_is_opt_in(self):
        self.save_manifest([dict(self.row, keypoint_file='absent.npz')])
        with self.assertRaisesRegex(InputDataError, 'missing'):read_manifest(self.root)
        self.assertEqual(len(read_manifest(self.root, check_files=False)), 1)

    def test_pose_shapes_joint_order_and_timestamps_rejected(self):
        bad = []
        x = dict(self.pose);x['keypoint_scores'] = np.ones((5, 17));bad.append(x)
        x = dict(self.pose);x['keypoint_names'] = np.array(COCO17[::-1]);bad.append(x)
        x = dict(self.pose);x['timestamps_sec'] = np.zeros(6);bad.append(x)
        x = dict(self.pose);x.pop('scene_cut_score');bad.append(x)
        for pose in bad:
            np.savez(self.path, **pose)
            with self.assertRaises(InputDataError):load_raw_pose(self.root, 'keypoints/abc.npz')

    def test_metadata_join_preserves_order_values_and_new_fields(self):
        source = pd.DataFrame([dict(video_id='b', zone=2), dict(video_id='a', zone=1)])
        result = pd.DataFrame([dict(video_id='a', value=3), dict(video_id='b', value=4)])
        out = preserve_metadata(result, source)
        self.assertEqual(out.video_id.tolist(), ['a', 'b'])
        self.assertEqual(out.zone.tolist(), [1, 2])
        self.assertEqual(out.value.tolist(), [3, 4])


if __name__ == '__main__':
    unittest.main(verbosity=2)
