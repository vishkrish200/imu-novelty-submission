import csv
import hashlib
import json
import unittest
from pathlib import Path


class SubmissionPackageTests(unittest.TestCase):
    def test_submission_manifest_matches_ranked_public_output(self):
        root = Path("submission")
        manifest = json.loads((root / "SUBMISSION_MANIFEST.json").read_text(encoding="utf-8"))
        self.assertEqual(
            sorted(path.name for path in root.iterdir() if path.is_file()),
            ["README.md", "SUBMISSION_MANIFEST.json", "ranked_new_clips.csv", "ranked_new_clips_worker_id.csv"],
        )
        for relpath, expected in manifest["files"].items():
            path = root / relpath
            self.assertTrue(path.exists(), relpath)
            data = path.read_bytes()
            self.assertEqual(len(data), expected["size_bytes"], relpath)
            self.assertEqual(hashlib.sha256(data).hexdigest(), expected["sha256"], relpath)

        with (root / "ranked_new_clips.csv").open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual(len(rows), 2000)
        self.assertEqual([int(row["rank"]) for row in rows], list(range(1, 2001)))
        self.assertEqual(len({row["new_worker_id"] for row in rows}), 2000)
        self.assertEqual(set(rows[0]), {"rank", "score", "new_worker_id"})


if __name__ == "__main__":
    unittest.main()
