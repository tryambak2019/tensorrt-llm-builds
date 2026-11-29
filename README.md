# TensorRT-LLM external build control

This repository owns personal validation infrastructure for pinned public
TensorRT-LLM source revisions. It is intentionally separate from the product
repository so provider-specific workflows, cost controls, and packaging
transformations never enter an upstream product diff.

This is experimental validation infrastructure and is not an NVIDIA-supported
TensorRT-LLM release pipeline.

## Current target

The first pipeline builds the Wide-EP fault-tolerance SM90 engineering image
from the clean product branch:

```text
Repository: tryambak2019/TensorRT-LLM
Ref:        tensortllm-wide-ep-ft-m1-product
SHA:        d93f07bc00a17aaa6f089f44b2c9960b195d975f
```

## Credential-free split

The pipeline has three independently resumable phases:

1. `prepare-sm90.yml` runs only on a free GitHub runner. It verifies the pinned
   source, builds the reusable AMD64 development image, and uploads
   `prepare.env`.
2. `scripts/compile_sm90_local.py` runs on the operator's Mac. It authenticates
   to Modal exclusively through the local Modal profile, compiles or resumes a
   content-addressed SM90 wheel on bounded Modal CPU, verifies the artifact,
   and publishes a tiny wheel-carrier image to GHCR.
3. `package-sm90.yml` runs only on a free GitHub runner. It independently
   recomputes the build identity, verifies wheel provenance, assembles the
   runtime image without compiling native code, and runs the no-GPU Stage 0
   tests.

No Modal token ID or secret is stored in GitHub. The Modal function receives no
GitHub token or other secret. It anonymously pulls a public digest-pinned GHCR
development image and clones an allowlisted public source repository.

## Runbook

### 1. Prepare on GitHub

Manually dispatch `Prepare pinned TensorRT-LLM SM90 build` with the defaults.
This phase launches no Modal resource and no GPU. Download its manifest:

```bash
gh run download RUN_ID \
  --repo tryambak2019/tensorrt-llm-builds \
  --name tensorrt-llm-sm90-prepare-SHORT_SHA-RUN_ID-1 \
  --dir ./prepare
```

The `tensorrt-llm-devel-amd64` GHCR package must be public because the Modal
compiler intentionally has no registry credential. The prepare workflow checks
anonymous pull access and stops with instructions if visibility has not yet
been changed in GitHub package settings.

### 2. Compile locally on bounded Modal CPU

Use the checked-out build-control commit recorded in `prepare.env`. Ensure the
local Modal CLI uses the intended profile and Docker is logged in to GHCR:

```bash
modal profile current
gh auth token | docker login ghcr.io -u tryambak2019 --password-stdin
python3 scripts/compile_sm90_local.py \
  --prepare-manifest ./prepare/prepare.env \
  --confirm RUN_MODAL_CPU
```

The literal confirmation authorizes one bounded CPU-only attempt. The Modal
function has no GPU, permits one container, disables retries, and has a
16,200-second timeout. A completed content-addressed wheel and ccache persist in
the Modal Volume. Verified local downloads persist under ignored `artifacts/`.

The command publishes a wheel-carrier image and writes `package.env`, but it
does not dispatch GitHub packaging by default. Inspect that file first. To
reuse an already verified local wheel, rerun the command without `--confirm`;
no Modal function is called.

### 3. Package and test on GitHub

After reviewing `package.env`, either manually dispatch
`Package and test pinned TensorRT-LLM SM90 image` with its values or rerun:

```bash
python3 scripts/compile_sm90_local.py \
  --prepare-manifest ./prepare/prepare.env \
  --dispatch-package
```

That invocation reuses the verified local wheel, republishes the deterministic
carrier if needed, and explicitly dispatches only the free GitHub phase. It
does not start Modal CPU or GPU.

## Trust boundary

Only `NVIDIA/TensorRT-LLM` and `tryambak2019/TensorRT-LLM` are accepted public
source repositories. Every phase checks the full source SHA. Development and
wheel images must use the expected GHCR repositories and immutable SHA-256
digests. The local compiler also requires its clean checkout to match the
build-control SHA recorded by GitHub prepare.

The packaging transformation in `scripts/apply_external_wheel_stage.py` is
applied only to the ephemeral runner checkout. It asserts the expected
Dockerfile structure and is never committed to the product branch.

## Cost and GPU boundary

- GitHub prepare and package/test perform all eligible AMD64 CPU work.
- The Mac performs orchestration, hashing, verification, and tiny carrier
  packaging.
- Modal CPU performs only the native CUDA wheel compilation that does not fit
  the GitHub runner envelope.
- These phases never request a Modal GPU. Hardware execution validation is a
  later, separately authorized step after Stage 0 succeeds.

No SM100 build should run in parallel with this first SM90 pipeline. Prove the
staging, cache, disk, and provenance path with SM90 before generalizing it.
