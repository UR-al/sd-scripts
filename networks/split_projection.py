"""Native split QKV projections use the same on-disk format as ordinary LoRA."""
import torch


def dimensions(linear, *, with_mlp=False, grouped_queries=False):
    width_in, width_out = linear.in_features, linear.out_features
    if with_mlp:
        parts = [width_in] * 3 + [width_out - 3 * width_in]
    elif grouped_queries:
        # Lumina uses fewer K/V heads than Q heads.
        parts = [width_in] + [(width_out - width_in) // 2] * 2
    else:
        parts = [width_out // 3] * 3
    if min(parts) <= 0 or sum(parts) != width_out:
        raise ValueError(f"Cannot use split_qkv for a projection of shape [{width_out}, {width_in}]")
    return parts


def attach(module):
    # At module scope the prefix is also correct for nested and wrapped networks.
    module.register_state_dict_post_hook(_pack)
    module.register_load_state_dict_pre_hook(_unpack)
    module.register_load_state_dict_post_hook(_sync_scale)


def _pack(module, state, prefix, metadata):
    count = len(module.split_dims)
    down = [state.pop(f"{prefix}lora_down.{i}.weight") for i in range(count)]
    up = [state.pop(f"{prefix}lora_up.{i}.weight") for i in range(count)]
    state[prefix + "lora_down.weight"] = torch.cat(down, dim=0)
    state[prefix + "lora_up.weight"] = torch.block_diag(*up)
    # The combined rank is count * branch rank. Preserve alpha/rank on export.
    state[prefix + "alpha"] = state[prefix + "alpha"] * count


def _unpack(module, state, prefix, metadata, strict, missing, unexpected, error_msgs):
    down = state.get(prefix + "lora_down.weight")
    up = state.get(prefix + "lora_up.weight")
    if down is None and up is None:
        return  # Already separate projections, or an unrelated partial checkpoint.
    count, rank = len(module.split_dims), module.lora_dim
    if (down is None or up is None or down.shape != (rank * count, module.lora_down[0].in_features)
            or up.shape != (sum(module.split_dims), rank * count)):
        raise ValueError(f"{module.lora_name}: incompatible split_qkv rank or shape")
    # Reject dense cross-projection terms instead of silently discarding them.
    parts = list(up.split(module.split_dims, dim=0))
    for i, block in enumerate(parts):
        if torch.count_nonzero(block[:, :i * rank]) or torch.count_nonzero(block[:, (i + 1) * rank:]):
            raise ValueError(f"{module.lora_name}: dense cross terms require split_qkv=False")
    del state[prefix + "lora_down.weight"], state[prefix + "lora_up.weight"]
    for i, (left, right) in enumerate(zip(down.split(rank, dim=0), parts)):
        state[f"{prefix}lora_down.{i}.weight"] = left
        state[f"{prefix}lora_up.{i}.weight"] = right[:, i * rank:(i + 1) * rank]
    key = prefix + "alpha"
    if key in state:
        # Older exporters stored the configured branch alpha without scaling it.
        # Keep that alpha when resuming a matching legacy configuration.
        if float(state[key]) != float(module.alpha):
            state[key] = state[key] / count


def _sync_scale(module, incompatible_keys):
    module.scale = (float(module.alpha) or module.lora_dim) / module.lora_dim


def drop_ranks(activations, probability):
    """Share a mask across sequence or spatial axes of each linear projection."""
    result = []
    for value in activations:
        mask = torch.rand((value.shape[0], value.shape[-1]), device=value.device) > probability
        result.append(value * mask.reshape(value.shape[0], *([1] * (value.ndim - 2)), value.shape[-1]))
    return result


@torch.no_grad()
def regularize(modules, limit, device):
    """Clip each output projection as a whole, updating the actual branch parameters."""
    norms = []
    for module in modules:
        if module.split_dims is None:
            pairs = [(module.lora_up, module.lora_down)]
        else:
            pairs = list(zip(module.lora_up, module.lora_down))
        total = torch.zeros((), dtype=torch.float32, device=device)
        for up, down in pairs:
            product = up.weight.to(device, torch.float32).flatten(1) @ down.weight.to(device, torch.float32).flatten(1)
            total.add_(product.square().sum())
        norm = total.sqrt() * abs(module.scale)
        factor = (limit / norm.clamp_min(1.e-12)).clamp(max=1.).sqrt()
        for up, down in pairs:
            up.weight.mul_(factor.to(up.weight.device))
            down.weight.mul_(factor.to(down.weight.device))
        norms.append(norm)
    if not norms:
        return 0, 0., 0.
    norms = torch.stack(norms).cpu()
    clipped = norms.clamp(max=limit)
    return int((norms > limit).sum()), float(clipped.mean()), float(clipped.max())
