#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run the paid SM90 compile locally, publish its wheel carrier, and optionally package."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

BUILD_CONTROL_REPOSITORY = "tryambak2019/tensorrt-llm-builds"
BUILD_PROTOCOL_VERSION = "2"
CUDA_ARCHITECTURES = "90"
MODAL_VOLUME = "tensortllm-wide-ep-build-cache-v2"
SOURCE_REPOSITORIES = frozenset({"NVIDIA/TensorRT-LLM", "tryambak2019/TensorRT-LLM"})
SHA256_RE = re.compile(r"[0-9a-f]{64}")
SOURCE_REF_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._/-]{0,199}")
SOURCE_SHA_RE = re.compile(r"[0-9a-f]{40}")


def _read_env(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    for number, raw_line in enumerate(path.read_text().splitlines(), 1):
        if not raw_line or raw_line.startswith("#"):
            continue
        if "=" not in raw_line:
            raise ValueError(f"{path}:{number}: expected key=value")
        key, value = raw_line.split("=", 1)
        if not re.fullmatch(r"[a-z][a-z0-9_]*", key) or key in values:
            raise ValueError(f"{path}:{number}: invalid or duplicate key {key!r}")
        if not value or "\n" in value or "\r" in value:
            raise ValueError(f"{path}:{number}: empty or multiline value for {key!r}")
        values[key] = value
    return values


def _required(values: dict[str, str], key: str) -> str:
    try:
        return values[key]
    except KeyError as error:
        raise ValueError(f"Manifest is missing {key}") from error


def _run(command: list[str], *, env: dict[str, str] | None = None) -> None:
    printable = " ".join(command)
    print(f"+ {printable}", flush=True)
    subprocess.run(command, env=env, check=True)


def _run_logged(command: list[str], log_path: Path, *, env: dict[str, str]) -> None:
    print(f"+ {' '.join(command)}", flush=True)
    with log_path.open("w") as log:
        process = subprocess.Popen(
            command,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        assert process.stdout is not None
        for line in process.stdout:
            sys.stdout.write(line)
            log.write(line)
        return_code = process.wait()
    if return_code:
        raise subprocess.CalledProcessError(return_code, command)


def _one_file(root: Path, pattern: str) -> Path:
    matches = list(root.rglob(pattern))
    if len(matches) != 1:
        raise RuntimeError(f"Expected one {pattern} below {root}, found {len(matches)}")
    return matches[0]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _validate_prepare(manifest: dict[str, str], repository_root: Path) -> None:
    source_repository = _required(manifest, "source_repository")
    source_ref = _required(manifest, "source_ref")
    source_sha = _required(manifest, "source_sha")
    build_key = _required(manifest, "build_key")
    devel_image = _required(manifest, "devel_image")
    wheel_repository = _required(manifest, "wheel_image_repository")

    if manifest.get("build_protocol_version") != BUILD_PROTOCOL_VERSION:
        raise ValueError("Unsupported build protocol version")
    if manifest.get("platform") != "linux/amd64":
        raise ValueError("Prepare manifest is not for linux/amd64")
    if manifest.get("cuda_architectures") != CUDA_ARCHITECTURES:
        raise ValueError("Prepare manifest is not for SM90")
    if source_repository not in SOURCE_REPOSITORIES:
        raise ValueError("Source repository is outside the trust boundary")
    if not SOURCE_REF_RE.fullmatch(source_ref) or ".." in source_ref:
        raise ValueError("Invalid source ref")
    if not SOURCE_SHA_RE.fullmatch(source_sha):
        raise ValueError("Invalid source SHA")
    if not re.fullmatch(r"sm90-amd64-[0-9a-f]{64}", build_key):
        raise ValueError("Invalid build key")
    if not re.fullmatch(
        r"ghcr\.io/tryambak2019/tensorrt-llm-devel-amd64:[A-Za-z0-9._-]+@sha256:[0-9a-f]{64}",
        devel_image,
    ):
        raise ValueError("Development image is outside the digest-pinned trust boundary")
    if wheel_repository != "ghcr.io/tryambak2019/tensorrt-llm-wheel-sm90-amd64":
        raise ValueError("Wheel image repository is outside the trust boundary")

    devel_digest = devel_image.rsplit("@", 1)[1]
    identity = "\n".join(
        (
            f"protocol={BUILD_PROTOCOL_VERSION}",
            f"repository={source_repository}",
            f"source={source_sha}",
            "platform=linux/amd64",
            f"cuda={CUDA_ARCHITECTURES}",
            f"devel={devel_digest}",
        )
    )
    expected_key = f"sm90-amd64-{hashlib.sha256(identity.encode()).hexdigest()}"
    if build_key != expected_key:
        raise ValueError("Build key does not match the manifest inputs")

    head = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=repository_root,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    if head != _required(manifest, "build_control_sha"):
        raise ValueError(
            "Local build-control checkout does not match prepare.env; check out "
            f"{manifest['build_control_sha']} first"
        )
    status = subprocess.run(
        ["git", "status", "--short"],
        cwd=repository_root,
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    if status:
        raise ValueError("Local build-control checkout must be clean")


def _validate_wheel(root: Path, manifest: dict[str, str]) -> tuple[Path, Path]:
    provenance_path = _one_file(root, "provenance.env")
    wheel_path = _one_file(root, "tensorrt_llm*.whl")
    _one_file(root, "COMPLETE")
    provenance = _read_env(provenance_path)
    expected = {
        "build_key": manifest["build_key"],
        "build_protocol_version": BUILD_PROTOCOL_VERSION,
        "source_repository": manifest["source_repository"],
        "source_ref": manifest["source_ref"],
        "source_sha": manifest["source_sha"],
        "devel_image": manifest["devel_image"],
        "platform": "linux/amd64",
        "cuda_architectures": CUDA_ARCHITECTURES,
        "tensorrt_llm_version": manifest["tensorrt_llm_version"],
        "wheel_name": wheel_path.name,
    }
    for key, value in expected.items():
        if provenance.get(key) != value:
            raise ValueError(f"Wheel provenance mismatch for {key}")
    actual_sha = _sha256(wheel_path)
    if provenance.get("wheel_sha256") != actual_sha:
        raise ValueError("Wheel SHA-256 does not match provenance")
    return wheel_path, provenance_path


def _write_package_manifest(
    destination: Path,
    prepare: dict[str, str],
    wheel_image: str,
    wheel_sha256: str,
) -> None:
    lines = [
        f"source_repository={prepare['source_repository']}",
        f"source_ref={prepare['source_ref']}",
        f"source_sha={prepare['source_sha']}",
        f"devel_image={prepare['devel_image']}",
        f"build_key={prepare['build_key']}",
        f"wheel_image={wheel_image}",
        f"wheel_sha256={wheel_sha256}",
        "platform=linux/amd64",
        f"cuda_architectures={CUDA_ARCHITECTURES}",
        "modal_gpu=none",
    ]
    destination.write_text("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare-manifest", required=True, type=Path)
    parser.add_argument(
        "--confirm",
        default="DO_NOT_RUN",
        help="Required literal RUN_MODAL_CPU if no verified local wheel exists",
    )
    parser.add_argument(
        "--dispatch-package",
        action="store_true",
        help="Dispatch the free GitHub package/test workflow after publishing the carrier",
    )
    args = parser.parse_args()

    repository_root = Path(__file__).resolve().parent.parent
    prepare_path = args.prepare_manifest.resolve()
    prepare = _read_env(prepare_path)
    _validate_prepare(prepare, repository_root)

    build_key = prepare["build_key"]
    artifact_root = repository_root / "artifacts" / build_key
    wheel_root = artifact_root / "modal-wheel"
    artifact_root.mkdir(parents=True, exist_ok=True)

    try:
        wheel_path, provenance_path = _validate_wheel(wheel_root, prepare)
        print(f"Reusing verified local wheel {wheel_path}")
    except (FileNotFoundError, RuntimeError, ValueError):
        if wheel_root.exists():
            raise RuntimeError(
                f"Unverified local artifact exists at {wheel_root}; move it aside before retrying"
            )
        if args.confirm != "RUN_MODAL_CPU":
            raise RuntimeError(
                "Paid Modal CPU was not authorized; rerun with --confirm RUN_MODAL_CPU"
            )
        for executable in ("modal", "docker"):
            if shutil.which(executable) is None:
                raise RuntimeError(f"Required executable {executable!r} is not on PATH")

        environment = os.environ.copy()
        environment.pop("MODAL_TOKEN_ID", None)
        environment.pop("MODAL_TOKEN_SECRET", None)
        environment["DEVEL_IMAGE"] = prepare["devel_image"]
        compile_log = artifact_root / "modal-compile.log"
        _run_logged(
            [
                "modal",
                "run",
                str(repository_root / "scripts/build_sm90_wheel_modal.py"),
                "--source-repository",
                prepare["source_repository"],
                "--source-sha",
                prepare["source_sha"],
                "--source-ref",
                prepare["source_ref"],
                "--build-key",
                build_key,
            ],
            compile_log,
            env=environment,
        )
        _run(
            [
                "modal",
                "volume",
                "get",
                MODAL_VOLUME,
                f"artifacts/{build_key}",
                str(wheel_root),
            ],
            env=environment,
        )
        wheel_path, provenance_path = _validate_wheel(wheel_root, prepare)

    carrier_context = artifact_root / "carrier-context"
    context_wheel = carrier_context / "wheel"
    context_wheel.mkdir(parents=True, exist_ok=True)
    for existing in context_wheel.iterdir():
        if existing.is_file():
            existing.unlink()
        else:
            raise RuntimeError(f"Unexpected directory in carrier context: {existing}")
    shutil.copy2(wheel_path, context_wheel / wheel_path.name)
    shutil.copy2(provenance_path, context_wheel / provenance_path.name)

    short_sha = prepare["source_sha"][:12]
    wheel_tag = (
        f"{prepare['wheel_image_repository']}:source-{short_sha}-key-{build_key[-12:]}"
    )
    metadata_path = artifact_root / "wheel-build-metadata.json"
    _run(
        [
            "docker",
            "buildx",
            "build",
            "--platform",
            "linux/amd64",
            "--file",
            str(repository_root / "docker/Dockerfile.wheel-artifact"),
            "--tag",
            wheel_tag,
            "--push",
            "--metadata-file",
            str(metadata_path),
            "--build-arg",
            f"CUDA_ARCHITECTURES={CUDA_ARCHITECTURES}",
            "--build-arg",
            f"DEVEL_IMAGE_DIGEST={prepare['devel_image'].rsplit('@', 1)[1]}",
            "--build-arg",
            f"SOURCE_REPOSITORY={prepare['source_repository']}",
            "--build-arg",
            f"SOURCE_SHA={prepare['source_sha']}",
            "--build-arg",
            f"TRT_LLM_VER={prepare['tensorrt_llm_version']}",
            str(carrier_context),
        ]
    )
    metadata = json.loads(metadata_path.read_text())
    carrier_digest = metadata.get("containerimage.digest")
    if not isinstance(carrier_digest, str) or not re.fullmatch(
        r"sha256:[0-9a-f]{64}", carrier_digest
    ):
        raise RuntimeError("Docker did not report a valid wheel carrier digest")
    wheel_image = f"{wheel_tag}@{carrier_digest}"
    package_manifest = artifact_root / "package.env"
    _write_package_manifest(package_manifest, prepare, wheel_image, _sha256(wheel_path))
    print(f"Wrote {package_manifest}")
    print(f"WHEEL_IMAGE={wheel_image}")

    if args.dispatch_package:
        if shutil.which("gh") is None:
            raise RuntimeError("Required executable 'gh' is not on PATH")
        _run(
            [
                "gh",
                "workflow",
                "run",
                "package-sm90.yml",
                "--repo",
                BUILD_CONTROL_REPOSITORY,
                "-f",
                f"source_repository={prepare['source_repository']}",
                "-f",
                f"source_ref={prepare['source_ref']}",
                "-f",
                f"source_sha={prepare['source_sha']}",
                "-f",
                f"devel_image={prepare['devel_image']}",
                "-f",
                f"build_key={build_key}",
                "-f",
                f"wheel_image={wheel_image}",
            ]
        )
    else:
        print("Package workflow was not dispatched; inspect package.env first.")


if __name__ == "__main__":
    main()
