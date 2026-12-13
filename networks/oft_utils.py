"""Shared OFT block operations. No full output-by-output rotation is materialized."""
import math

import torch


def flag(value):
    if value is None or str(value).strip().lower() in ("", "0", "false", "off", "no"):
        return False
    if str(value).strip().lower() in ("true", "1", "on", "yes"):
        return True
    raise ValueError(f"Expected a boolean OFT option, got {value!r}")


def checked_alpha(value):
    if value is None:
        raise ValueError("Missing OFT alpha")
    result = float(value)
    if not math.isfinite(result) or result < 0:
        raise ValueError("OFT alpha must be finite and non-negative")
    return result


def sync_constraint(module, incompatible_keys):
    """Refresh the scalar cached for training when loading an adapter with another alpha."""
    alpha = checked_alpha(module.alpha)
    if hasattr(module, "split_dims"):
        module.constraint = [alpha * width for width in module.split_dims]
    else:
        module.constraint = alpha * module.out_dim


def rotation(blocks, constraint, strength, identity=None):
    if blocks.ndim != 3 or blocks.shape[-1] != blocks.shape[-2] or not all(blocks.shape):
        raise ValueError("OFT blocks must have shape [count, width, width]")
    if identity is None:
        identity = torch.eye(blocks.shape[-1], device=blocks.device, dtype=torch.float32)
    # Keep the projection and inverse in float32 even for CPU fp16/bf16 adapters.
    q = blocks.float()
    q = q - q.transpose(1, 2)
    norm = torch.linalg.vector_norm(q)
    q = q * ((norm.clamp(max=constraint) + 1e-8) / (norm + 1e-8))
    transform = (identity + q) @ (identity - q).inverse()
    return identity + strength * (transform - identity)


def rotate_weight(weight, rotations):
    """Apply R.T per output block. The remaining dimensions can be linear or convolutional."""
    n, width, _ = rotations.shape
    if n * width != weight.shape[0]:
        raise ValueError(f"OFT blocks cover {n * width} outputs, expected {weight.shape[0]}")
    matrix = weight.float().reshape(n, width, -1)
    rotations = rotations.to(device=matrix.device, dtype=matrix.dtype)
    return torch.bmm(rotations.transpose(1, 2), matrix).reshape_as(weight)


def merge_modules(modules, weights):
    """Match whole module names and check every tensor before modifying the base."""
    groups = {}
    for key, tensor in weights.items():
        name, _, field = key.partition(".")
        groups.setdefault(name, {})[field] = tensor
    pending = []
    for module in modules:
        saved = groups.get(module.oft_name)
        if not saved:
            continue
        expected = module.state_dict()
        if set(saved) - {"alpha"} != set(expected) - {"alpha"}:
            raise ValueError(f"Incomplete or incompatible OFT blocks for {module.oft_name}")
        for key, value in saved.items():
            if value.shape != expected[key].shape:
                raise ValueError(f"Incompatible OFT shape for {module.oft_name}.{key}")
        if "alpha" in saved:
            checked_alpha(saved["alpha"])
        pending.append((module, saved))
    if not pending:
        raise ValueError("No matching OFT modules in the target model")
    for module, saved in pending:
        module.load_state_dict(saved, strict=False)
        module.merge_to()
