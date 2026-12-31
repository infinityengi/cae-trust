import json
import zipfile

import pytest

from caetrust.data import airfrans_manifest


def test_official_archive_must_match_before_extraction(tmp_path):
    archive = tmp_path / "Dataset.zip"
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr("Dataset/manifest.json", "{}")

    with pytest.raises(RuntimeError, match="sha256"):
        airfrans_manifest.fetch(tmp_path, expected_bytes=archive.stat().st_size)

    assert archive.is_file()
    assert not (tmp_path / "Dataset").exists()
    assert not (tmp_path / "fetch.json").exists()


def test_official_fetch_rejects_unverified_cached_record(tmp_path):
    (tmp_path / "Dataset").mkdir()
    (tmp_path / "Dataset/manifest.json").write_text("{}")
    (tmp_path / "fetch.json").write_text(
        json.dumps({"url": airfrans_manifest.URL, "bytes": airfrans_manifest.ZIP_BYTES, "sha256": "0" * 64})
    )

    with pytest.raises(RuntimeError, match="sha256"):
        airfrans_manifest.fetch(tmp_path)
