from __future__ import annotations

import argparse
import json
from typing import Any, Sequence

from marginal_value.active.run_final import (
    load_final_package_config,
    package_final_submission,
    validate_final_package,
)
from marginal_value.active.run_hidden_test import (
    DEFAULT_RUN_ID,
    load_hidden_test_config,
    prepare_hidden_test_run,
    validate_hidden_test_run_package,
)


def main(argv: Sequence[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    if not hasattr(args, "handler"):
        parser.print_help()
        return 2
    result = args.handler(args)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


def _prepare_hidden_test(args: argparse.Namespace) -> dict[str, Any]:
    if args.config_path:
        config = load_hidden_test_config(args.config_path)
    else:
        if not (args.old_manifest and args.new_manifest and args.run_dir):
            raise SystemExit(
                "prepare-hidden-test requires --old-manifest, --new-manifest, and --run-dir "
                "unless --config-path is provided."
            )
        config = {
            "inputs": {
                "old_manifest": args.old_manifest,
                "new_manifest": args.new_manifest,
            },
            "artifacts": {
                "run_dir": args.run_dir,
                "run_id": args.run_id,
            },
        }
    if args.remote_manifest_dir:
        config.setdefault("modal", {})["remote_manifest_dir"] = args.remote_manifest_dir
    if args.remote_artifact_dir:
        config.setdefault("modal", {})["remote_artifact_dir"] = args.remote_artifact_dir
    return prepare_hidden_test_run(config)


def _validate_hidden_test(args: argparse.Namespace) -> dict[str, Any]:
    return validate_hidden_test_run_package(args.run_dir)


def _package_final(args: argparse.Namespace) -> dict[str, Any]:
    config = load_final_package_config(args.config_path)
    if args.source_dir:
        config.setdefault("source_artifacts", {})["source_dir"] = args.source_dir
    if args.output_dir:
        config.setdefault("artifacts", {})["output_dir"] = args.output_dir
    if args.expected_count is not None:
        config.setdefault("validation", {})["expected_count"] = args.expected_count
    return package_final_submission(config)


def _validate_final(args: argparse.Namespace) -> dict[str, Any]:
    return validate_final_package(args.package_dir, expected_count=args.expected_count)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="imu-novelty",
        description="Submission-facing commands for the IMU novelty ranking project.",
    )
    subparsers = parser.add_subparsers(dest="command")

    prepare = subparsers.add_parser("prepare-hidden-test", help="Prepare a held-out-new run package.")
    prepare.add_argument("--config-path")
    prepare.add_argument("--old-manifest")
    prepare.add_argument("--new-manifest")
    prepare.add_argument("--run-dir")
    prepare.add_argument("--run-id", default=DEFAULT_RUN_ID)
    prepare.add_argument("--remote-manifest-dir")
    prepare.add_argument("--remote-artifact-dir")
    prepare.set_defaults(handler=_prepare_hidden_test)

    validate_hidden = subparsers.add_parser("validate-hidden-test", help="Validate a prepared held-out-new run package.")
    validate_hidden.add_argument("--run-dir", required=True)
    validate_hidden.set_defaults(handler=_validate_hidden_test)

    package = subparsers.add_parser("package-final", help="Package the promoted public submission artifacts.")
    package.add_argument("--config-path", required=True)
    package.add_argument("--source-dir")
    package.add_argument("--output-dir")
    package.add_argument("--expected-count", type=int)
    package.set_defaults(handler=_package_final)

    validate_final = subparsers.add_parser("validate-final", help="Validate a final package directory.")
    validate_final.add_argument("--package-dir", required=True)
    validate_final.add_argument("--expected-count", type=int, default=2000)
    validate_final.set_defaults(handler=_validate_final)
    return parser


if __name__ == "__main__":
    raise SystemExit(main())
