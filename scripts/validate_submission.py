from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path


EXPECTED_FILES = [
    "README.md",
    "SUBMISSION_MANIFEST.json",
    "ranked_new_clips.csv",
    "ranked_new_clips_worker_id.csv",
]


def validate_submission(root: Path) -> dict[str, object]:
    manifest_path = root / "SUBMISSION_MANIFEST.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    actual_files = sorted(path.name for path in root.iterdir() if path.is_file())
    if actual_files != EXPECTED_FILES:
        raise AssertionError(f"Unexpected submission files: {actual_files}")
    for relpath, expected in manifest["files"].items():
        data = (root / relpath).read_bytes()
        if len(data) != expected["size_bytes"]:
            raise AssertionError(f"{relpath} size mismatch")
        if hashlib.sha256(data).hexdigest() != expected["sha256"]:
            raise AssertionError(f"{relpath} sha256 mismatch")
    with (root / "ranked_new_clips.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    ranks = [int(row["rank"]) for row in rows]
    ids = [row["new_worker_id"] for row in rows]
    if len(rows) != int(manifest["row_count"]):
        raise AssertionError(f"Expected {manifest['row_count']} rows, found {len(rows)}")
    if ranks != list(range(1, len(rows) + 1)):
        raise AssertionError("Ranks must be contiguous 1..N in file order")
    if len(set(ids)) != len(ids):
        raise AssertionError("new_worker_id values must be unique")
    return {
        "status": "ready",
        "row_count": len(rows),
        "primary_submission": str(root / "ranked_new_clips.csv"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate the public submission folder.")
    parser.add_argument("--submission-dir", default="submission")
    args = parser.parse_args()
    result = validate_submission(Path(args.submission_dir))
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
