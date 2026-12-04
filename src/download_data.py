"""Download and verify the four official Parquet files used by the project."""
from __future__ import annotations

import argparse
import hashlib
import urllib.request
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
FILES = {
    "data/qevasion/train.parquet": (
        "datasets/ailsntua/QEvasion/resolve/main/data/train-00000-of-00001.parquet",
        "eca7855ada118a526cc0361d745b0a55534ca35b8b604d2f9cec4257c5f9fcb3",
    ),
    "data/qevasion/test.parquet": (
        "datasets/ailsntua/QEvasion/resolve/main/data/test-00000-of-00001.parquet",
        "d1de67bd7b7ea68b7f49fcd1f468fd434bc2de3d84146c9217d36713c0546298",
    ),
    "data/qnli/train.parquet": (
        "datasets/nyu-mll/glue/resolve/main/qnli/train-00000-of-00001.parquet",
        "ebc7cb70a5bbde0b0336c3d51f31bb4df4673e908e8874b090b52169b1365c6c",
    ),
    "data/qnli/validation.parquet": (
        "datasets/nyu-mll/glue/resolve/main/qnli/validation-00000-of-00001.parquet",
        "e69311b81dc65589286091d9905a27617a90436dd215c7a59832fa8f4f336169",
    ),
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--endpoint", default="https://huggingface.co",
                        help="Use https://hf-mirror.com if the official endpoint is blocked")
    args = parser.parse_args()
    for relative, (remote, expected) in FILES.items():
        target = PROJECT / relative; target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists() and sha256(target) == expected:
            print(f"verified: {relative}"); continue
        part = target.with_suffix(target.suffix + ".part")
        url = args.endpoint.rstrip("/") + "/" + remote
        print(f"downloading: {url}")
        urllib.request.urlretrieve(url, part)
        actual = sha256(part)
        if actual != expected:
            part.unlink(missing_ok=True)
            raise RuntimeError(f"checksum mismatch for {relative}: {actual}")
        part.replace(target); print(f"saved: {relative}")


if __name__ == "__main__":
    main()
