import json

import pytest


@pytest.mark.parametrize(
    ("setting", "expected"),
    [(None, False), ("0", False), ("1", True)],
)
def test_video_cache_retention_is_off_unless_explicitly_enabled(setting, expected):
    from timeseriesdataset.timeseriesdataset import _keep_video_cache

    assert _keep_video_cache(setting) is expected


def test_require_cached_video_fails_without_network_on_cache_miss(monkeypatch, tmp_path):
    from timeseriesdataset import timeseriesdataset as extractor

    monkeypatch.setattr(extractor, "VIDEO_CACHE_DIR", tmp_path / "video_cache")
    monkeypatch.setattr(extractor, "REQUIRE_CACHED_VIDEO", True, raising=False)
    monkeypatch.setattr(
        extractor,
        "new_http_session",
        lambda: pytest.fail("cache-only extraction must not create a network session"),
    )

    with pytest.raises(FileNotFoundError, match="cache-only"):
        extractor.download_video({"video_id": "missing", "video_link": "https://example.test/video"})


def test_verified_video_cache_is_reused_without_network(monkeypatch, tmp_path):
    from timeseriesdataset import timeseriesdataset as extractor

    cache_dir = tmp_path / "video_cache"
    cache_dir.mkdir()
    path = cache_dir / "cached.mp4"
    path.write_bytes(b"verified test payload" * 128)
    source_url = "https://cdn.example.test/cached.mp4"
    provenance = extractor.source_file_provenance(path, resolved_url=source_url)
    path.with_suffix(".json").write_text(json.dumps(provenance), encoding="utf-8")
    monkeypatch.setattr(extractor, "VIDEO_CACHE_DIR", cache_dir)
    monkeypatch.setattr(extractor, "REQUIRE_CACHED_VIDEO", True)
    monkeypatch.setattr(extractor, "new_http_session", lambda: pytest.fail("unexpected network access"))

    result = extractor.download_video({"video_id": "cached", "video_link": "https://example.test/page"})

    assert result == path
    assert extractor.VIDEO_DOWNLOAD_INFO["cached"]["video_sha256"] == provenance["video_sha256"]
