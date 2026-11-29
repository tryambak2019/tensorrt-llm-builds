# TensorRT-LLM external build control

This repository owns personal validation infrastructure for pinned
TensorRT-LLM source revisions. It is intentionally separate from the product
repository so provider-specific workflows, Modal credentials, cost controls,
and packaging patches never enter an upstream product diff.

This is experimental validation infrastructure and is not an NVIDIA-supported
TensorRT-LLM release pipeline.

## Current target

The first workflow builds the Wide-EP fault-tolerance SM90 engineering image
from the clean product branch:

```text
Repository: tryambak2019/TensorRT-LLM
Ref:        tensortllm-wide-ep-ft-m1-product
SHA:        d93f07bc00a17aaa6f089f44b2c9960b195d975f
```

The workflow is manual-only and requires the literal confirmation
`RUN_MODAL_CPU`. GitHub builds reusable and packaging layers. A bounded Modal
CPU Function performs only native compilation, with no GPU and a persistent
Volume-backed ccache.

## Trust boundary

Only `NVIDIA/TensorRT-LLM` and `tryambak2019/TensorRT-LLM` are accepted source
repositories. The requested ref is checked out and its full commit SHA must
match the supplied immutable SHA before any build or secret-bearing step.

The packaging transformation in `scripts/apply_external_wheel_stage.py` is
applied only to the ephemeral runner checkout. It asserts the exact expected
Dockerfile structure and is never committed to the product branch.

## Artifacts

Every development image, wheel carrier, and runtime image is published by
digest and labelled with:

- product repository, ref, and source SHA;
- development-image digest;
- wheel build key and carrier digest;
- packaging-transform SHA-256;
- CUDA architecture and output platform;
- build-control workflow SHA.

## Required repository secrets

```text
MODAL_TOKEN_ID
MODAL_TOKEN_SECRET
```

GitHub package authentication uses the workflow's short-lived `GITHUB_TOKEN`.
