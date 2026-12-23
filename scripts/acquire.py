"""Install only the original Kaggle CSV, without extracting arbitrary paths."""

import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
import subprocess
import zipfile

dest = Path("data/raw/online_retail_ii/online_retail_II.csv")
expected = "32569a66f3842a82b0d8c4d63b263c5d98a76bde5d1f65c6c01bf457e541d3a9"
if not dest.exists():
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "source.zip"
        subprocess.run(
            [
                "curl",
                "-fsSL",
                "--retry",
                "3",
                "https://www.kaggle.com/api/v1/datasets/download/mashlyn/online-retail-ii-uci",
                "-o",
                path,
            ],
            check=True,
        )
        with zipfile.ZipFile(path) as archive:
            if archive.getinfo(dest.name).file_size != 94850204:
                raise ValueError("Unexpected CSV size")
            data = archive.read(dest.name)
            if hashlib.sha256(data).hexdigest() != expected:
                raise ValueError("CSV changed")
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.open("xb").write(data)
if hashlib.sha256(dest.read_bytes()).hexdigest() != expected:
    raise ValueError("Existing CSV differs")
print("Verified Kaggle CSV", expected)
