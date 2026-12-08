# CLIP scene filter pilot — 2026-10-31

## What was tested

This pilot checks whether a broad scene filter can prevent a pose detected on a studio commentator from being treated as part of a pitch candidate. The filter runs after the catalog has selected a video and after the first-pass detector has proposed a person-containing shot. It scores no-person shots zero CLIP frames. For each proposed shot it scores up to five representative source frames. It removes a shot only when at least 60% of scored frames are confidently classified and at least 70% agree that the scene is a studio. Uncertain or mixed scenes remain candidates for review.

The OpenAI CLIP ViT-B/32 checkpoint was loaded locally from `~/.cache/clip/ViT-B-32.pt`; no download was attempted. The model compared four studio prompts and four field prompts, averaging the top two cosine similarities in each category. A field label is only a broad scene label: it does not mean a pitch is in progress or identify the pitcher.

Three already-selected, cached Baseball Savant videos were sampled every 15 source frames (about 4 frames/second), giving 129 actual image frames. The existing full-video RT-DETR trace supplied first-stage candidate evidence and scene-cut scores; RT-DETR and ViTPose were not rerun. The new production path's ordering was separately exercised with a synthetic detector/scorer integration test that verifies CLIP receives candidate shots only and confident studio shots are removed before dense detection.

## Results on the existing clips

| Clip | Low-threshold scene interval | CLIP result | Sampled frames | Existing raw pose interval | Result if re-extracted with the filter |
|---|---:|---|---:|---:|---|
| Brubaker, JT (R), SI, 2020 | 0–169 | field, 12/12 confident samples | 12 | 170–389 | keep all 220 pose frames |
| Brubaker, JT (R), SI, 2020 | 170–389 | field, 14/14 confident samples | 14 | 170–389 | keep all 220 pose frames |
| Quintana, José (L), FF, 2018 | 0–237 | field, 15/15 classified samples | 16 | 238–521 | keep all 284 pose frames |
| Quintana, José (L), FF, 2018 | 238–521 | field, 19/19 confident samples | 19 | 238–521 | keep all 284 pose frames |
| Quintana, José (L), FF, 2018 | 522–1045 | review; only 5/35 samples were confidently classified | 35 | 238–521 | keep as review candidate; outside the existing raw pose interval |
| Quintana, José (L), FF, 2018 | 1046–1079 | field, 2/2 classified samples | 2 | 238–521 | keep as a candidate; outside the existing raw pose interval |
| Farmer, Buck (R), unknown, 2022 | 0–168 | studio, 12/12 confident samples | 12 | 25–384 | exclude 144 studio frames |
| Farmer, Buck (R), unknown, 2022 | 169–384 | field, 14/14 confident samples | 14 | 25–384 | keep 216 field frames |
| Farmer, Buck (R), unknown, 2022 | 385–451 | field, 5/5 confident samples | 5 | 25–384 | keep as a candidate; outside the existing raw pose interval |

The 9 scene intervals all contained a person in the saved full-video detector trace. The source clips contributed 26 Brubaker, 72 Quintana, and 31 Farmer sampled images (129 total). On Quintana's long interval 522–1045, five sampled frames had a confident field label while 30 were near the studio/field margin; the conservative rule therefore returned `review` and kept it. It did not guess.

## Effect on the reported errors

- **Farmer studio pose:** the old NPZ starts at frame 25 and includes source frames 25–168 (144 frames) from the studio shot. The frame-169 cut begins the field scene; the existing raw interval also contains the actual pitcher at frame 205. With the new filter, the commentator shot is classified as studio and is not sent to dense detection, while frames 169–384 remain eligible. This removes the source of the early overlay in a new extraction.
- **Brubaker and Quintana:** their existing raw intervals start at frames 170 and 238, respectively, exactly at the retained field-scene boundaries. CLIP labels both as field and does not remove them. Their earlier symptom was a video/pose viewer time-axis offset; scene screening does not fix a time-axis bug. The source-frame indices and PTS already agree for these raw files, so they should remain aligned in the corrected viewer.
- **Existing files:** no Raw NPZ, checkpoint, cached video, or original metadata was rewritten. The existing Viewer continues to display its existing Farmer NPZ until a new isolated extraction writes a filtered result. Thus the screening decision is validated, but a newly generated GPU pose file and its rendered Viewer have not yet been verified on this host.

Farmer frame preview: the center panel shows the existing frame with the CLIP studio-gate decision applied for illustration; it is not a replacement NPZ or a newly extracted Viewer result.

![Farmer CLIP scene-gate preview](../timeseriesdataset/output/mlb_pitch_dataset_v2_2d_pilot_20261031/qc_examples/clip_filter_preview/farmer_clip_scene_gate_preview.jpg)

## Execution environment and limits

- Local environment: project `ts_env`, Python 3.12, PyTorch 2.15.0 CPU build, OpenAI CLIP package 1.0.
- Real CLIP scoring was run on the 129 cached source frames using CPU. One-frame production scorer smoke test independently returned a field label for the first Brubaker frame.
- Local CUDA was unavailable. The Tailscale CLI could not load its preferences, so the RTX 5070 Ti host could not be reached. No GPU extraction was started.
- The per-shot counts above are a post-hoc pilot on 15-frame-spaced source samples. The live extraction code uses the first-pass shot probes (at most five representative frames) and has a passing synthetic test for the candidate-only ordering. Actual sparse RT-DETR plus CLIP plus dense RT-DETR/ViTPose execution remains to be run on the CUDA host.

## Isolated CUDA pilot command

Copy the catalogs into a new dataset root first so no existing raw NPZ can be replaced. The video cache is read from the original pilot root. On the CUDA host, from the project checkout:

```bash
mkdir -p /data/mlb_clip_filter_pilot
cp -a /data/mlb_pitch_dataset_v2_pilot/catalog /data/mlb_clip_filter_pilot/
PICKLEBOT_EXTRACTION_MODE=shot_first \
PICKLEBOT_CLIP_SCENE_FILTER=1 \
PICKLEBOT_CLIP_CHECKPOINT="$HOME/.cache/clip/ViT-B-32.pt" \
PICKLEBOT_VIDEO_CACHE_DIR=/data/mlb_pitch_dataset_v2_pilot/video_cache \
PICKLEBOT_KEEP_VIDEO_CACHE=1 PICKLEBOT_REQUIRE_CACHED_VIDEO=1 \
python -m timeseriesdataset.v2 extract \
  --dataset-root /data/mlb_clip_filter_pilot \
  --pitcher-ids 664141,500779,571656 --seed 2026
```

This uses the catalog and the three pitcher IDs from this pilot, runs into an isolated raw output directory, and requires the cached MP4s. Review its new Viewer for Farmer frames before accepting the filter for larger extraction. A confident field scene is still not proof of a pitch or pitcher identity.
