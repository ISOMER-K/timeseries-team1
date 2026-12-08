# On-demand QC images, 2026-11-04

## Current policy: `on_demand_v1`

Extraction saves numeric QC, review decisions/reasons, source provenance, raw
pose NPZ, and detection traces for every clip. The durable review queue is the
set of `needs_review`/`failed` rows or `review`/`reject` QC decisions in
`raw/manifest.csv`; the catalog's existing `qc/review_queue.parquet` is untouched.

Automatic images are disabled, including routine samples, manual overrides,
anomalies, and failures. Source MP4 and provenance JSON are always retained for
deferred review. No pose frames are buffered for rendering during normal
extraction. No numeric thresholds, model inputs, source PTS, labels, review
flags/reasons, or inference fingerprints change. A direct library caller can
still explicitly request a clip's existing QC images with `save_qc=True`.

This replaces the earlier sample-plus-actionable-review policy. At 08:34 KST,
the active original Cole code had generated 2,072 timelines and 6,216 each of
source/overlay JPEGs (about 4.17 GB). Every completed clip was in provisional
identity review. Cole continues using its already loaded original code; only
fresh processes for queued pitchers receive this change.

## Requested review or still-image export

Run these commands from the code folder. `DATASET` names the dataset root.
`VIDEO_ID` is the exact `video_id` from the review queue, typically `play-...`.

```bash
python -m timeseriesdataset.qc_review --dataset-root "$DATASET" --list-review
python -m timeseriesdataset.qc_review --dataset-root "$DATASET" --video-id "$VIDEO_ID" --output "$DATASET/derived/qc_review_v1/request-001"
```

The second command creates a synchronized `index.html` viewer and
`provenance.json`. It reuses the existing offline viewer; open the HTML on the
same host as the retained dataset so the relative cached-MP4 link remains valid.
It imports no models, CUDA, network client, or decoder. The browser draws
overlays from saved coordinates only while viewing.

Add `--images` to explicitly export the existing still-image set:

```bash
python -m timeseriesdataset.qc_review --dataset-root "$DATASET" --video-id "$VIDEO_ID" --output "$DATASET/derived/qc_review_v1/request-002" --images
```

This CPU-only operation decodes the retained MP4 and writes three source/overlay
JPEG pairs (20%, 50%, 80% of the stored pose interval) and a detector-timeline
PNG. It needs PyAV, OpenCV and Matplotlib; the viewer alone needs NumPy and a
browser. It never downloads, loads checkpoints, initializes CUDA, or runs model
inference. It refuses existing output directories and publishes only a new
requested output folder. Inputs and existing images are never rewritten.

The renderer requires one unambiguous manifest row, a completed stored pose,
a valid raw/detection pair with matching source PTS and fingerprint, and an MP4
whose actual SHA-256/byte count matches the provenance. Missing/unreadable pose,
missing cache, changed video, or invalid PTS remains a review item; no identity,
pixel data, or missing pose is invented. Failed rows remain in the queue even
when their unavailable pose prevents an overlay. Raw poses cover only their
stored interval; no pose is fabricated outside it.

Keep manifest identity mappings, cache MP4+JSON, NPZ source-frame indices,
integer PTS/time base, source frame-zero origin, resolution, segment bounds,
coordinates/confidence/bboxes, full detection coverage/evidence, QC versions,
and all source/inference fingerprints. Requested output provenance snapshots
the manifest row, input hashes, rendered source indices/PTS and renderer version.
Rendering does not verify pitcher identity or promote a review decision to pass.

## Deployment and verification

Before atomic deployment, confirm Cole has already loaded the extractor, there
is no self-reload path, and the waiting launcher starts a fresh Python process
for each future pitcher. Preserve the previous staged script in a new backup
folder and record original/deployed hashes, PIDs and timestamps. Do not restart
Cole or its waiter, change their configuration, or remove generated artifacts.

Offline fixtures cover default suppression for ordinary/manual/anomalous/failed
clips, numeric/raw invariance, explicit image output, cached provenance and
PTS rejection, overwrite refusal, review-queue listing, and forbidden imports.
Compileall, the complete test suite and whitespace checks are required. This
workspace has no `.git`, so `git diff --check` needs a documented `--no-index`
fallback against saved originals. Real codec/plot integration is environment
dependent; no GPU/model inference is part of verification.

Deployment completed at 09:37:26 KST. Previous staged source is preserved under
`$RUN/code_backups/qc_on_demand_20261104/timeseriesdataset.py` and the record is
`$RUN/qc_on_demand_deployment_20261104.json`. The active Cole PID 2063607 and
waiting launcher PID 2759105 retained their original start ticks. Local
verification passed compileall and 178 tests; one synthetic PyAV integration
test was skipped because `av` is absent. Local image backends (OpenCV and
Matplotlib) were replaced only at the test boundary; real codec/plot integration
was not run. The deployed queue CLI also ran successfully under explicit blocked
imports for torch, transformers, requests, av, cv2 and matplotlib, without
creating review images or touching existing dataset artifacts.
