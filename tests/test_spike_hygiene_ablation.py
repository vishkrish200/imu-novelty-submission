import csv
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from marginal_value.active.spike_hygiene_ablation import run_spike_hygiene_ablation, validate_spike_hygiene_ablation_config


class SpikeHygieneAblationTests(unittest.TestCase):
    def test_artifact_gate_writes_clean_ranked_output(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            source_dir = root / "source"
            output_dir = root / "out"
            source_dir.mkdir()
            _write_source_artifacts(source_dir)
            config = {
                "execution": {"provider": "modal", "allow_local_paths_for_tests": True},
                "data": {
                    "root": str(root),
                    "raw_glob": "cache/raw/*.jsonl",
                    "manifests": {"new": "cache/manifests/new_urls.txt"},
                },
                "ablation": {"generate_submissions": False, "top_k_values": [1, 2]},
                "artifacts": {
                    "exact_diagnostics_path": str(source_dir / "diagnostics.csv"),
                    "output_dir": str(output_dir),
                },
            }

            validate_spike_hygiene_ablation_config(config)
            result = run_spike_hygiene_ablation(config, smoke=False)
            report = json.loads(Path(result["report_path"]).read_text(encoding="utf-8"))
            with Path(report["artifacts"]["artifact_gate_diagnostics"]).open(newline="", encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))

        self.assertEqual([row["new_worker_id"] for row in rows], ["clean", "artifact"])
        self.assertEqual(report["summary"]["artifact_gate"]["topk"]["1"]["trace_artifact_fail_rate"], 0.0)


def _write_source_artifacts(source_dir: Path) -> None:
    diagnostics = [
        {
            "rank": "1",
            "score": "0.99",
            "sample_id": "artifact-id",
            "new_worker_id": "artifact",
            "worker_id": "artifact-worker",
            "quality_score": "0.99",
            "stationary_fraction": "0.1",
            "max_abs_value": "10.0",
            "quality__spike_rate": "0.05",
            "trace__verdict": "likely_artifact",
            "new_cluster_id": "a",
        },
        {
            "rank": "2",
            "score": "0.80",
            "sample_id": "clean-id",
            "new_worker_id": "clean",
            "worker_id": "clean-worker",
            "quality_score": "0.98",
            "stationary_fraction": "0.1",
            "max_abs_value": "10.0",
            "quality__spike_rate": "0.00",
            "trace__verdict": "plausible_motion",
            "new_cluster_id": "b",
        },
    ]
    for name in ["diagnostics.csv"]:
        with (source_dir / name).open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(diagnostics[0]))
            writer.writeheader()
            writer.writerows(diagnostics)
    submissions = [
        {"rank": "1", "score": "0.99", "new_worker_id": "artifact"},
        {"rank": "2", "score": "0.80", "new_worker_id": "clean"},
    ]
    for name, id_key in [("submission_new_worker_id.csv", "new_worker_id"), ("submission_worker_id.csv", "worker_id")]:
        with (source_dir / name).open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=["rank", "score", id_key])
            writer.writeheader()
            for row in submissions:
                writer.writerow({"rank": row["rank"], "score": row["score"], id_key: row["new_worker_id"]})


if __name__ == "__main__":
    unittest.main()
