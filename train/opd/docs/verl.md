# Dependency and upstream boundary

The large repository owns `train/opd`. A separate verl checkout owns distributed
execution, teacher serving and the loss kernels. Keep inference/SFT dependencies
in the root environment and training dependencies in `envs/opd_vllm`.

The bundled complete patch is based on upstream commit
`c791da0bfcd7d7b560b1e461d2c188145b39c353`. `verl_patch/manifest.json` records the
base, patch SHA256 and hashes of all 21 changed/added files. This preserves the
current tested downstream changes, including backward-compatible paths that are
not enabled by the standard forward-KL profile. The Apache-2.0 upstream license
and source attribution remain in the patch bundle and patched files.

The patch contains independent teacher prefixes, mask/ROI transport, HF teacher
replicas, shared-response alignment, FSDP2 loss dispatch/normalization, source
metrics and balanced-batch guards. It also carries environment propagation,
GPU placement and weight-reload fixes required by the established implementation.
It does not replace the baseline's existing OPD algorithm with a second trainer.

If publishing a full downstream verl fork, apply this patch on the pinned base,
commit it in that fork and record the resulting commit SHA. The large repository
can then depend on that immutable fork revision. Do not vendor the original
development `.git`, environments, caches or training artifacts. Publishing or
pushing a repository is a separate action from preparing this local module.

To update upstream, use a fresh checkout, rebase the patch, update the manifest
and rerun the module tests plus the included verl CPU regression tests. An actual
one-step GPU smoke is additionally needed before claiming a new dependency or
hardware profile is training-validated.
