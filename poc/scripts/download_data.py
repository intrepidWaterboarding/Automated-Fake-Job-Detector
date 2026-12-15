"""Download the dataset used by the proof of concept and check its hash.

Source: OpenML dataset 46655 (fake_job_postings2), a subset of EMSCAD (Vidros et al., 2017)
taken from the Kaggle copy by Bansal (2020, CC0). Raw data is not committed to Git.
"""
import hashlib
import urllib.request
from pathlib import Path

URL = "https://data.openml.org/datasets/0004/46655/dataset_46655.pq"
SHA256 = "de6a8578ec4348802b3b2a5bb4ad01f200bf31efa46a63a576b1c52ce4a2280c"
TARGET = Path(__file__).resolve().parents[1] / "data" / "raw" / "dataset_46655.pq"


def main():
    TARGET.parent.mkdir(parents=True, exist_ok=True)
    if not TARGET.exists():
        urllib.request.urlretrieve(URL, TARGET)
    digest = hashlib.sha256(TARGET.read_bytes()).hexdigest()
    if digest != SHA256:
        raise SystemExit(f"Hash mismatch for {TARGET}: {digest}")
    print(f"OK {TARGET} ({TARGET.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
