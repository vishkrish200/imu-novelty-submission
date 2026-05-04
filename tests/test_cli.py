import contextlib
import io
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from marginal_value.cli import main


class CliTests(unittest.TestCase):
    def test_prepare_and_validate_hidden_test_subcommands(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            old_manifest = root / "old_urls.txt"
            new_manifest = root / "new_urls.txt"
            run_dir = root / "hidden_run"
            old_manifest.write_text("https://storage.googleapis.com/unit/pretrain/worker00000/clip-a.jsonl\n", encoding="utf-8")
            new_manifest.write_text("https://storage.googleapis.com/unit/new/worker10000/clip-a.jsonl\n", encoding="utf-8")

            prepare_output = _run_cli(
                [
                    "prepare-hidden-test",
                    "--old-manifest",
                    str(old_manifest),
                    "--new-manifest",
                    str(new_manifest),
                    "--run-dir",
                    str(run_dir),
                ]
            )
            validate_output = _run_cli(["validate-hidden-test", "--run-dir", str(run_dir)])

        self.assertEqual(prepare_output["status"], "prepared")
        self.assertEqual(validate_output["status"], "prepared")

    def test_package_and_validate_final_subcommands(self):
        with TemporaryDirectory() as tmp:
            output_dir = Path(tmp) / "final_package"
            package_output = _run_cli(
                [
                    "package-final",
                    "--config-path",
                    "configs/final_package_exact_full_ts2vec_artifact_gate.json",
                    "--output-dir",
                    str(output_dir),
                ]
            )
            validate_output = _run_cli(["validate-final", "--package-dir", str(output_dir)])

        self.assertEqual(package_output["status"], "ready")
        self.assertEqual(package_output["n_rows"], 2000)
        self.assertEqual(validate_output["status"], "ready")


def _run_cli(argv: list[str]) -> dict:
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        exit_code = main(argv)
    if exit_code != 0:
        raise AssertionError(f"CLI exited with {exit_code}: {argv}")
    payloads = []
    decoder = json.JSONDecoder()
    text = buffer.getvalue()
    offset = 0
    while True:
        start = text.find("{", offset)
        if start < 0:
            break
        try:
            payload, end = decoder.raw_decode(text[start:])
        except json.JSONDecodeError:
            offset = start + 1
            continue
        payloads.append(payload)
        offset = start + end
    if not payloads:
        raise AssertionError(f"CLI did not emit JSON: {argv}")
    return payloads[-1]


if __name__ == "__main__":
    unittest.main()
