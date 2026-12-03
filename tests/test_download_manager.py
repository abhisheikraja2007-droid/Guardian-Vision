import zipfile

import pytest

from scripts.download_datasets import safe_extract_zip


def test_safe_extract_zip_blocks_traversal(tmp_path):
    zip_path = tmp_path / "bad.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr("../../evil.txt", "bad")

    with pytest.raises(ValueError, match="Unsafe ZIP path traversal"):
        safe_extract_zip(zip_path, tmp_path / "out")
