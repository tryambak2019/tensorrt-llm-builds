#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Add an external wheel source to an ephemeral TensorRT-LLM Dockerfile."""

from __future__ import annotations

import argparse
from pathlib import Path


def _replace_once(content: str, old: str, new: str, description: str) -> str:
    count = content.count(old)
    if count != 1:
        raise RuntimeError(f"Expected one {description} anchor, found {count}")
    return content.replace(old, new, 1)


def transform(dockerfile: Path) -> None:
    """Transform a pinned product Dockerfile without touching product history."""
    content = dockerfile.read_text()
    if "ARG WHEEL_IMAGE=" in content or " AS wheel_source" in content:
        raise RuntimeError("Dockerfile already contains an external wheel stage")

    content = _replace_once(
        content,
        "ARG DEVEL_IMAGE=devel\n",
        "ARG DEVEL_IMAGE=devel\nARG WHEEL_IMAGE=wheel\n",
        "development-image argument",
    )
    content = _replace_once(
        content,
        '    python3 ${BUILD_WHEEL_SCRIPT} "$@"\n\nFROM ${DEVEL_IMAGE} AS release',
        '    python3 ${BUILD_WHEEL_SCRIPT} "$@"\n\n'
        "FROM ${WHEEL_IMAGE} AS wheel_source\n\n"
        "FROM ${DEVEL_IMAGE} AS release",
        "wheel-to-release stage boundary",
    )

    mount = "from=wheel,source=/src/tensorrt_llm/build"
    mount_count = content.count(mount)
    if mount_count != 2:
        raise RuntimeError(f"Expected two internal wheel mounts, found {mount_count}")
    content = content.replace(mount, "from=wheel_source,source=/src/tensorrt_llm/build")
    dockerfile.write_text(content)


def main() -> None:
    """Parse arguments and transform the requested Dockerfile."""
    parser = argparse.ArgumentParser()
    parser.add_argument("dockerfile", type=Path)
    args = parser.parse_args()
    transform(args.dockerfile)


if __name__ == "__main__":
    main()
