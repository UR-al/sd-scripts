"""Post-hoc EMA of plain LoRA parameters from one training run.

Ported from kohya-ss/sd-scripts d97b6739 (Musubi Tuner). This is parameter
EMA, not an average of the effective up @ down matrices. Factor coordinates
must correspond across checkpoints; independently trained adapters are not
interchangeable. LoKr, DoRA and other nonlinear adapter formats are refused.
"""
import argparse
import json
import logging
import math
import os
import tempfile
from typing import Optional

import numpy as np
import torch
from safetensors.torch import save_file

from library.safetensors_utils import MemoryEfficientSafeOpen
from library.utils import setup_logging

setup_logging()
logger = logging.getLogger(__name__)

FACTOR_PAIRS = (("lora_down", "lora_up"), ("lora_A", "lora_B"), ("down", "up"))


def sigma_rel_to_gamma(sigma_rel: float) -> float:
    """Power-function EMA gamma: nonnegative root of Algorithm 2's cubic."""
    if not math.isfinite(sigma_rel) or not 0 < sigma_rel <= 1 / math.sqrt(12):
        raise ValueError("sigma_rel must be finite and in (0, 1/sqrt(12)] for a nonnegative gamma")
    t = sigma_rel ** -2
    roots = np.roots([1, 7, 16 - t, 12 - t])
    real = roots.real[(np.abs(roots.imag) < 1e-8) & (roots.real >= -1e-8)]
    if len(real) == 0:
        raise ValueError("sigma_rel has no nonnegative real gamma")
    return float(max(0, real.max()))


def _validate_plain_lora(state, source):
    """Accept complete, finite plain factor pairs and invariant scalar alpha only."""
    if not state:
        raise ValueError(f"{source}: empty checkpoint; expected plain LoRA")
    allowed = set()
    modules = set()
    for key, value in state.items():
        lowered = key.lower()
        if any(token in lowered for token in ("lokr_", "dora", "magnitude_vector")):
            raise ValueError(
                f"{source}: unsupported LoKr/DoRA key {key!r}. Only plain LoRA parameter EMA is supported; "
                "averaging LoKr factors does not average their product, and DoRA requires base-weight normalization."
            )
        for down_name, up_name in FACTOR_PAIRS:
            for suffix in (".weight", ""):
                ending = "." + down_name + suffix
                if not key.endswith(ending):
                    continue
                module = key[:-len(ending)]
                up_key = module + "." + up_name + suffix
                if up_key not in state:
                    raise ValueError(f"{source}: incomplete plain LoRA pair: {key}, missing {up_key}")
                up = state[up_key]
                if (value.ndim not in (2, 4) or up.ndim != value.ndim or value.shape[0] != up.shape[1]
                        or (up.ndim == 4 and up.shape[2:] != (1, 1))):
                    raise ValueError(f"{source}: incompatible plain LoRA factor shapes for {module}")
                allowed.update((key, up_key))
                modules.add(module)
    for module in modules:
        alpha = module + ".alpha"
        if alpha in state:
            if state[alpha].numel() != 1 or not torch.isfinite(state[alpha]).all():
                raise ValueError(f"{source}: alpha must be a finite scalar: {alpha}")
            allowed.add(alpha)
    unsupported = set(state) - allowed
    if unsupported or not modules:
        raise ValueError(f"{source}: only plain LoRA is supported; unsupported keys: {sorted(unsupported)}")
    for key, value in state.items():
        if key.endswith(".alpha"):
            continue
        if not value.is_floating_point() or value.numel() == 0 or not torch.isfinite(value).all():
            raise ValueError(f"{source}: plain LoRA weights must be nonempty finite floating tensors: {key}")


def _read_checkpoint(path):
    with MemoryEfficientSafeOpen(path) as stream:
        state = {key: stream.get_tensor(key) for key in stream.keys()}
        metadata = stream.metadata() or {}
    _validate_plain_lora(state, path)
    return state, metadata


def merge_lora_weights_with_post_hoc_ema(
    path: list[str], no_sort: bool, beta1: float, beta2: float, sigma_rel: Optional[float], output_file: str
):
    if not path:
        raise ValueError("At least one plain LoRA checkpoint is required")
    paths = list(path)  # do not change the caller's ordering
    identities = [os.path.normcase(os.path.realpath(p)) for p in paths]
    if len(set(identities)) != len(identities):
        raise ValueError("Duplicate input checkpoint paths are not allowed")
    if os.path.normcase(os.path.realpath(output_file)) in identities:
        raise ValueError("output_file must not overwrite an input checkpoint")
    if sigma_rel is None:
        if not all(math.isfinite(beta) and 0 <= beta <= 1 for beta in (beta1, beta2)):
            raise ValueError("beta and beta2 must be finite and in [0, 1]")
        gamma = None
    else:
        gamma = sigma_rel_to_gamma(sigma_rel)
    if not no_sort:
        paths.sort(key=os.path.getmtime)

    state, metadata = _read_checkpoint(paths[0])
    original_dtypes = {key: value.dtype for key, value in state.items()}
    state = {key: value.clone() if key.endswith(".alpha") else value.float() for key, value in state.items()}
    ema_count = len(paths) - 1
    for i, file in enumerate(paths[1:]):
        incoming, metadata = _read_checkpoint(file)
        if state.keys() != incoming.keys():
            raise ValueError(f"{file}: checkpoint key set does not match the first checkpoint")
        if gamma is not None:
            # The first checkpoint already contributed at t=1. Starting this
            # loop at t=1 (upstream) gives beta=0 and discards it completely.
            t = i + 2
            beta = (1 - 1 / t) ** (gamma + 1)
        else:
            beta = beta1 + (beta2 - beta1) * i / (ema_count - 1) if ema_count > 1 else beta1
        logger.info(f"Merging {file} with beta={beta:.6f}")
        for key, value in incoming.items():
            if value.shape != state[key].shape:
                raise ValueError(f"{file}: tensor shape mismatch for {key}")
            if key.endswith(".alpha"):
                if not torch.equal(state[key], value):
                    raise ValueError(f"{file}: alpha mismatch for {key}; scaling must remain constant")
            else:
                state[key] = state[key] * beta + value.float() * (1 - beta)
    state = {key: value.to(original_dtypes[key]).contiguous() for key, value in state.items()}

    metadata = dict(metadata)
    metadata["ss_post_hoc_ema"] = json.dumps(dict(
        method="plain LoRA parameter EMA", checkpoints=len(paths), beta=beta1, beta2=beta2, sigma_rel=sigma_rel,
    ))
    # Our fork retains these helpers in train_util, unlike upstream model_io.
    from library.train_util import precalculate_safetensors_hashes
    model_hash, legacy_hash = precalculate_safetensors_hashes(state, metadata)
    metadata.update(sshs_model_hash=model_hash, sshs_legacy_hash=legacy_hash)

    # Validate every checkpoint before creating a file; publish a complete result.
    output_file = os.path.abspath(output_file)
    fd, temporary = tempfile.mkstemp(prefix=".lora-ema-", suffix=".safetensors", dir=os.path.dirname(output_file))
    os.close(fd)
    try:
        save_file(state, temporary, metadata=metadata)
        os.replace(temporary, output_file)
    finally:
        if os.path.exists(temporary):
            os.remove(temporary)
    logger.info(f"Saved plain LoRA parameter EMA to {output_file}")


def setup_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Post-hoc parameter EMA of plain LoRA checkpoints from one run; LoKr/DoRA refused")
    parser.add_argument("path", nargs="+", help="Checkpoints from one training trajectory with corresponding factor coordinates")
    parser.add_argument("--no_sort", action="store_true", help="Use given order instead of modification-time order")
    parser.add_argument("--beta", type=float, default=0.95, help="EMA decay (default: 0.95)")
    parser.add_argument("--beta2", type=float, default=None, help="Final decay; interpolate from beta (default: constant beta)")
    parser.add_argument("--sigma_rel", type=float, default=None, help="Power-function EMA sigma in (0, 1/sqrt(12)]; overrides beta/beta2")
    parser.add_argument("--output_file", required=True, help="Output safetensors path, different from all input paths")
    return parser


def main():
    args = setup_parser().parse_args()
    merge_lora_weights_with_post_hoc_ema(args.path, args.no_sort, args.beta,
                                        args.beta if args.beta2 is None else args.beta2, args.sigma_rel, args.output_file)


if __name__ == "__main__":
    main()
