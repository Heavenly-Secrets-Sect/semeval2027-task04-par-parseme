"""Hugging Face loading switches shared by every model load (c2-r3 fix).

transformers 5.25.1 (pinned) depends on `kernels`, and its from_pretrained defaults to use_kernels=True whenever the
env var USE_HUB_KERNELS is not false (modeling_utils: `elif use_kernels is None: use_kernels = True`), which
kernelizes layers with kernels fetched from the Hub (Llama-3.1 asked for `kernels-community/rotary` v2). Jobs that
load a GATED model run with HF_HUB_OFFLINE=1 (the token stays in the driver), so that fetch failed in c2-r2 s6/s7.

Rule: every from_pretrained passes use_kernels=False (no layer kernelization, for every model incl. gpt-oss), and
the job env sets USE_HUB_KERNELS=0, EXCEPT for a spec with `"hub_kernels": true` (gpt-oss-20b): its MXFP4 experts
call `get_kernel("kernels-community/gpt-oss-triton-kernels", version=1)` directly, which needs hub kernels enabled
(hub_kernels._ensure_kernels_enabled raises otherwise). gpt-oss is ungated, so its jobs run online, and the driver
prefetches that repo (all refs) beforehand."""
import os


def kernel_kwargs(spec=None):
    """kwargs for AutoModel*.from_pretrained."""
    if not (spec or {}).get("hub_kernels"):
        os.environ.setdefault("USE_HUB_KERNELS", "0")  # the driver also sets it in the job env before the import
    return {"use_kernels": False}
