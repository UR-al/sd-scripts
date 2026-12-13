"""Index adapter state dicts by exact module name and fold native LoRA projections."""
import torch


def group_adapter_weights(weights):
    """Split only the first dot. Split projection indices belong to the field."""
    result = {}
    for key, value in weights.items():
        name, sep, field = key.partition(".")
        if sep:
            result.setdefault(name, {})[field] = value
    return result


def dimensions_from_weights(weights):
    """A module name may itself contain 'alpha' or 'lora_down'."""
    dims, alphas = {}, {}
    for key, value in weights.items():
        name, _, field = key.partition(".")
        if field == "alpha":
            alphas[name] = value
        elif field == "lora_down.weight" or field == "lora_down.0.weight":
            dims[name] = value.shape[0]
    for name, rank in dims.items():
        alphas.setdefault(name, rank)
    return dims, alphas


def _pairs(module, saved):
    splits = getattr(module, "split_dims", None)
    if splits and "lora_down.weight" not in saved:
        for i, width in enumerate(splits):
            yield saved.get(f"lora_up.{i}.weight"), saved.get(f"lora_down.{i}.weight"), width
    else:
        yield saved.get("lora_up.weight"), saved.get("lora_down.weight"), module.org_module.weight.shape[0]


def _check_projection(module, saved):
    name = module.lora_name
    if not hasattr(module, "org_module"):
        raise ValueError(f"Merge {name} before applying the adapter")
    shape = module.org_module.weight.shape
    for up, down, width in _pairs(module, saved):
        if up is None or down is None:
            raise ValueError(f"Missing LoRA up/down weight for {name}")
        if (down.ndim != len(shape) or up.ndim != len(shape) or down.shape[1:] != shape[1:]
                or up.shape[:2] != (width, down.shape[0]) or any(dim != 1 for dim in up.shape[2:])):
            raise ValueError(f"Incompatible LoRA shapes for {name}: {tuple(up.shape)}, {tuple(down.shape)} -> {tuple(shape)}")


def merge_lora_modules(modules, weights, dtype=None, device=None):
    grouped = group_adapter_weights(weights)
    # A missing down tensor prevents the corresponding module from being
    # constructed in the first place. Detect that orphan before any writes.
    for name, saved in grouped.items():
        if ("lora_up.weight" in saved) != ("lora_down.weight" in saved):
            raise ValueError(f"Missing LoRA up/down weight for {name}")
    pending = []
    for module in modules:
        saved = grouped.get(module.lora_name, {})
        _check_projection(module, saved)
        pending.append((module, saved))
    if not pending:
        raise ValueError("No matching LoRA modules in the target model")
    for module, saved in pending:
        module.merge_to(saved, dtype, device)


def _product(up, down, device):
    # A convolutional up projection is 1x1. Flattening is equivalent to applying
    # it to each kernel position of the down projection.
    up = up.to(device=device, dtype=torch.float32)
    down = down.to(device=device, dtype=torch.float32)
    return (up.flatten(1) @ down.flatten(1)).reshape(up.shape[0], *down.shape[1:])


@torch.no_grad()
def merge_projection(module, saved, dtype=None, device=None):
    _check_projection(module, saved)
    state = module.org_module.state_dict()
    weight = state["weight"]
    device = device if device is not None else weight.device
    # Keep the base intact until all parts succeed, including CPU float32 inputs.
    merged = weight.to(device=device, dtype=torch.float32, copy=True)
    start = 0
    for up, down, width in _pairs(module, saved):
        update = _product(up, down, device)
        merged[start:start + width].add_(module.multiplier * update * module.scale)
        start += width
    state["weight"] = merged.to(dtype=dtype or weight.dtype)
    module.org_module.load_state_dict(state)


def projection_delta(module, multiplier=None):
    strength = module.multiplier if multiplier is None else multiplier
    if getattr(module, "split_dims", None) is None:
        delta = _product(module.lora_up.weight, module.lora_down.weight, None)
    else:
        delta = torch.cat([_product(up.weight, down.weight, None)
                           for up, down in zip(module.lora_up, module.lora_down)], dim=0)
    return strength * delta * module.scale
