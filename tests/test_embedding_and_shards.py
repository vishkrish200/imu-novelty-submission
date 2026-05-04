import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from marginal_value.active.embedding_precompute import run_active_embedding_precompute, validate_active_embedding_precompute_config
from marginal_value.data.build_full_support_shards import run_build_full_support_shards, validate_build_full_support_shards_config
from marginal_value.data.split_manifest import hash_manifest_url


class EmbeddingAndShardTests(unittest.TestCase):
    def test_build_full_support_shards_writes_window_representation(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_fixture(root)
            config = _shard_config(root)

            validate_build_full_support_shards_config(config)
            result = run_build_full_support_shards(config, smoke=True)
            report = json.loads(Path(result["report_path"]).read_text(encoding="utf-8"))
            manifest = json.loads(Path(result["manifest_path"]).read_text(encoding="utf-8"))

        self.assertEqual(result["n_clips"], 4)
        self.assertEqual(result["n_shards"], 2)
        self.assertEqual(report["coverage"]["pretrain"]["selected_count"], 2)
        self.assertEqual(report["coverage"]["new"]["selected_count"], 2)
        self.assertEqual(manifest["metadata"]["representations"], ["window_mean_std_pool"])

    def test_embedding_precompute_for_configured_split_writes_shards(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_fixture(root)
            config = {
                "execution": {
                    "provider": "modal",
                    "allow_local_paths_for_tests": True,
                    "smoke_max_clips_per_split": 2,
                },
                "data": _data_config(root),
                "embeddings": {
                    "cache_dir": str(root / "embedding_cache"),
                    "workers": 1,
                },
                "precompute": {
                    "clip_splits": ["new"],
                    "representations": ["window_mean_std_pool"],
                    "shard_size": 1,
                },
            }

            validate_active_embedding_precompute_config(config)
            result = run_active_embedding_precompute(config, smoke=True)

        self.assertEqual(result["selection_mode"], "splits")
        self.assertEqual(result["n_clips"], 2)
        self.assertEqual(result["n_shards"], 2)


def _write_fixture(root: Path) -> None:
    urls = [
        "https://storage.googleapis.com/unit/pretrain/worker00000/clip-old-a.jsonl",
        "https://storage.googleapis.com/unit/pretrain/worker00001/clip-old-b.jsonl",
        "https://storage.googleapis.com/unit/new/worker10000/clip-new-a.jsonl",
        "https://storage.googleapis.com/unit/new/worker10001/clip-new-b.jsonl",
    ]
    for idx, url in enumerate(urls):
        _write_cached_clip(root, url, center=np.asarray([float(idx), 0.0, 0.0, 0.0], dtype=float))
    _write_manifest(root, "cache/manifests/pretrain_full_cached_urls.txt", urls[:2])
    _write_manifest(root, "cache/manifests/new_urls.txt", urls[2:])


def _data_config(root: Path) -> dict:
    return {
        "root": str(root),
        "feature_glob": "cache/features/*.npz",
        "raw_glob": "cache/raw/*.jsonl",
        "manifests": {
            "pretrain": "cache/manifests/pretrain_full_cached_urls.txt",
            "new": "cache/manifests/new_urls.txt",
        },
    }


def _shard_config(root: Path) -> dict:
    return {
        "execution": {"provider": "modal", "allow_local_paths_for_tests": True, "smoke_max_clips_per_split": 2},
        "data": _data_config(root),
        "shards": {
            "output_dir": str(root / "window_shards"),
            "clip_splits": ["pretrain", "new"],
            "representations": ["window_mean_std_pool"],
            "shard_size": 2,
            "workers": 1,
        },
    }


def _write_cached_clip(root: Path, url: str, *, center: np.ndarray) -> None:
    sample_id = hash_manifest_url(url)
    raw_dir = root / "cache" / "raw"
    feature_dir = root / "cache" / "features"
    raw_dir.mkdir(parents=True, exist_ok=True)
    feature_dir.mkdir(parents=True, exist_ok=True)
    window_features = np.vstack([center, center + 0.1, center + 0.2]).astype("float32")
    np.savez(feature_dir / f"{sample_id}.npz", window_features=window_features)
    rows = []
    for idx in range(90):
        rows.append(json.dumps({"t_us": idx * 33333, "acc": [1.0, 0.0, 9.81], "gyro": [0.0, 0.0, 0.0]}))
    (raw_dir / f"{sample_id}.jsonl").write_text("\n".join(rows) + "\n", encoding="utf-8")


def _write_manifest(root: Path, relpath: str, urls: list[str]) -> None:
    path = root / relpath
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(urls) + "\n", encoding="utf-8")


if __name__ == "__main__":
    unittest.main()
