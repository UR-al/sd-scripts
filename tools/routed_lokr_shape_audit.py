"""Audit an Anima routed-LoKr recipe from checkpoint shapes without loading weights.

Run with CUDA_VISIBLE_DEVICES=-1 and PYTHONDONTWRITEBYTECODE=1. Only the
safetensors JSON header is read. Block and LoKr branch construction uses meta
tensors; no training, optimizer step, tokenizer, or GPU operation is performed.
The memory estimate covers fp32 parameters, gradients, and persistent CAME state,
not total training peak VRAM. An optional baseline config identifies the merged
checkpoint-weight cache removed by the routed recipe.
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import re
import struct
import sys
import tomllib

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def read_config(path):
    data = path.read_bytes()
    config = tomllib.loads(data.decode("utf-8-sig"))
    return config, hashlib.sha256(data).hexdigest()


def network_args(config):
    return dict(item.split("=", 1) for item in config.get("network_args", []))


def enabled(value):
    return str(value).lower() in {"true", "1", "yes", "on"}


def audit(config_path, checkpoint=None, baseline_config=None):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "-1":
        raise ValueError("Set CUDA_VISIBLE_DEVICES=-1 before running this CPU/meta audit")
    import torch
    from library import anima_models, routed_lokr
    from lycoris.config import PRESET

    config, config_hash = read_config(config_path)
    raw = network_args(config)
    if raw.get("algo") != "routed-lokr" or raw.get("preset") != "anima-exp":
        raise ValueError("This audit supports algo=routed-lokr, preset=anima-exp")
    if enabled(raw.get("train_norm", False)) or enabled(raw.get("train_llm_adapter", False)):
        raise ValueError("This audit requires train_norm=False and train_llm_adapter=False")
    if not config.get("network_train_unet_only", False):
        raise ValueError("This audit requires network_train_unet_only=true")
    if config.get("full_fp16", False) or config.get("full_bf16", False):
        raise ValueError("The memory accounting assumes fp32 trainable parameters")
    optimizer = dict(item.split("=", 1) for item in config.get("optimizer_args", []))
    if config.get("optimizer_type") != "LoraEasyCustomOptimizer.came.CAME":
        raise ValueError("The state accounting is specific to LoraEasyCustomOptimizer.came.CAME")
    if optimizer.get("state_storage_dtype") != "float32" or optimizer.get("state_storage_device") != "cuda":
        raise ValueError("The VRAM accounting requires CAME float32 state on CUDA")
    if enabled(optimizer.get("ams_bound", False)) or enabled(optimizer.get("kahan_sum", False)):
        raise ValueError("The state accounting assumes AMSBound and Kahan are disabled")
    cfg = routed_lokr.parse_config(raw)
    if cfg.expert_algo != "lokr":
        raise ValueError("This audit currently counts LoKr experts only")
    preset = PRESET[raw["preset"]]
    if preset["unet_target_module"] != ["Block"] or preset["exclude_name"] != [r".*(_embedder|final_layer).*"]:
        raise ValueError("anima-exp target selection changed; review the shape accounting")

    checkpoint = checkpoint or Path(config["pretrained_model_name_or_path"])
    if not checkpoint.is_absolute() and not checkpoint.exists():
        checkpoint = config_path.parent / checkpoint
    with checkpoint.open("rb") as handle:
        prefix = handle.read(8)
        header_size = struct.unpack("<Q", prefix)[0]
        if not 0 < header_size <= 64 * 1024 * 1024:
            raise ValueError("Unexpected safetensors header size")
        header_bytes = handle.read(header_size)
    header = json.loads(header_bytes)
    blocks = {}
    for name, entry in header.items():
        match = re.fullmatch(r"(?:net\.|model\.diffusion_model\.)?blocks\.(\d+)\.(.+)\.weight", name)
        if match:
            blocks.setdefault(int(match[1]), {})[match[2]] = entry["shape"]
    if not blocks or sorted(blocks) != list(range(len(blocks))):
        raise ValueError("Expected contiguous Anima blocks in the safetensors header")
    first = blocks[0]
    width = first["self_attn.q_proj"][1]
    with torch.device("meta"):
        block = anima_models.Block(
            x_dim=width, context_dim=first["cross_attn.k_proj"][1],
            num_heads=width // first["self_attn.q_norm"][0],
            mlp_ratio=first["mlp.layer1"][0] / width,
            use_adaln_lora=True, adaln_lora_dim=first["adaln_modulation_self_attn.1"][0],
        )
    actual = {name: list(mod.weight.shape) for name, mod in block.named_modules() if isinstance(mod, torch.nn.Linear)}
    for index, entries in blocks.items():
        if actual != {name: shape for name, shape in entries.items() if len(shape) == 2}:
            raise ValueError(f"Block {index} shapes differ from the local Anima implementation")
    shape_counts = Counter(tuple(shape) for entries in blocks.values() for shape in entries.values() if len(shape) == 2)

    def branch_count(kind):
        rows = []
        has_magnitude = cfg.dora and (kind == "shared" or cfg.dora_mode == "per_expert")
        for (out_dim, in_dim), layers in sorted(shape_counts.items()):
            with torch.device("meta"):
                branch = routed_lokr.SharedLokrBranch(
                    out_dim, in_dim, getattr(cfg, kind + "_factor"), getattr(cfg, kind + "_dim"),
                    getattr(cfg, kind + "_alpha"), getattr(cfg, kind + "_decompose_both"),
                    getattr(cfg, kind + "_full_matrix"),
                )
            shapes = [list(p.shape) for p in branch.parameters()]
            direction = sum(math.prod(shape) for shape in shapes)
            magnitude = out_dim if has_magnitude else 0
            if has_magnitude:
                shapes.append([out_dim, 1])
            # CAME factored state: exp_avg + variance row/col + residual row/col.
            state = sum(r * c + 2 * (r + c) for r, c in shapes)
            rows.append(dict(shape=[out_dim, in_dim], layers=layers, parameter_shapes=shapes,
                             direction_params=direction, magnitude_params=magnitude, came_state_elements=state))
        direction = sum(row["layers"] * row["direction_params"] for row in rows)
        magnitude = sum(row["layers"] * row["magnitude_params"] for row in rows)
        state = sum(row["layers"] * row["came_state_elements"] for row in rows)
        return dict(direction_params=direction, magnitude_params=magnitude, trainable_params=direction + magnitude,
                    came_state_elements=state, rows=rows)

    shared, expert = branch_count("shared"), branch_count("expert")

    def memory(params, state):
        return dict(params_bytes=4 * params, max_grads_bytes=4 * params, came_state_bytes=4 * state,
                    total_bytes=4 * (2 * params + state), total_GiB=4 * (2 * params + state) / 2**30)

    extra = memory(cfg.num_experts * expert["trainable_params"], cfg.num_experts * expert["came_state_elements"])
    total = memory(shared["trainable_params"] + cfg.num_experts * expert["trainable_params"],
                   shared["came_state_elements"] + cfg.num_experts * expert["came_state_elements"])
    # _ckpt_cached_lokrs excludes adaLN modulation; all other Block Linears are cached at autocast dtype.
    cache_shapes = [shape for entries in blocks.values() for name, shape in entries.items()
                    if len(shape) == 2 and not name.startswith("adaln_modulation")]
    cache_elements = sum(math.prod(shape) for shape in cache_shapes)
    cache = dict(eligible_linear_modules=len(cache_shapes), fp16_bytes=cache_elements * 2,
                 fp16_GiB=cache_elements * 2 / 2**30, baseline_enabled=None)
    if baseline_config:
        baseline, baseline_hash = read_config(baseline_config)
        base_args = network_args(baseline)
        cache["baseline_config_sha256"] = baseline_hash
        cache["baseline_enabled"] = bool(baseline.get("anima_ckpt_nograd_merged", False))
        if (base_args.get("algo") != "lokr" or base_args.get("preset") != "anima-exp"
                or not enabled(base_args.get("full_matrix")) or not enabled(base_args.get("dora_wd"))
                or int(base_args.get("factor", -1)) != cfg.shared_factor):
            raise ValueError("Baseline must match the shared full-matrix LoKr+DoRA recipe")
        if cache["baseline_enabled"] and baseline.get("mixed_precision") == "fp16":
            cache["extra_memory_minus_removed_cache_GiB"] = extra["total_GiB"] - cache["fp16_GiB"]

    return dict(config=str(config_path.resolve()), config_sha256=config_hash, checkpoint=str(checkpoint.resolve()),
                checkpoint_header_bytes_read=header_size + 8, checkpoint_header_sha256=hashlib.sha256(prefix + header_bytes).hexdigest(),
                source_sha256={str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest() for path in
                               (ROOT / "library/routed_lokr.py", ROOT / "library/anima_models.py")},
                num_blocks=len(blocks), target_linear_modules=sum(shape_counts.values()), expert_triggers=list(cfg.triggers),
                shared=shared, per_expert=expert, routed_total_memory=total, extra_memory_vs_shared=extra,
                baseline_merged_cache=cache,
                assumptions=["FP32 trainable parameters/gradients; all expert states allocated; maximum accumulated gradients",
                             "CAME FP32 factored state: rc + 2(r+c), including [out,1] DoRA parameters; no staging, AMSBound or Kahan",
                             "Merged-cache estimate assumes eligible baseline modules all populated, fp16 autocast and no checkpoint skips",
                             "Excludes base model, activations, attention stash, dense DoRA intermediates, compiler/allocator caches and grouped CAME transients",
                             "No GPU measurement or total peak VRAM guarantee"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="Routed training TOML")
    parser.add_argument("--checkpoint", type=Path, help="Override config checkpoint; JSON header only")
    parser.add_argument("--baseline-config", type=Path, help="Optional original LoKr TOML for merged-cache accounting")
    parser.add_argument("--output", type=Path, help="Optional BOM-less UTF-8 JSON path; otherwise stdout only")
    args = parser.parse_args()
    result = audit(args.config, args.checkpoint, args.baseline_config)
    text = json.dumps(result, indent=2, ensure_ascii=False) + "\n"
    if args.output:
        output = args.output.resolve()
        if not output.is_relative_to(ROOT):
            raise ValueError("--output must stay inside this git worktree")
        inputs = [args.config.resolve(), Path(result["checkpoint"])]
        if args.baseline_config:
            inputs.append(args.baseline_config.resolve())
        if any(output == source or (output.exists() and output.samefile(source)) for source in inputs):
            raise ValueError("--output must not overwrite a config or checkpoint input")
        output.write_text(text, encoding="utf-8")
    print(text, end="")


if __name__ == "__main__":
    main()
