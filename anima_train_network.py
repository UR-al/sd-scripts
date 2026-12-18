# Anima LoRA training script

import argparse
import json
import math
import os
import time
from functools import lru_cache
from collections import OrderedDict
from typing import Any, Optional, Union

import numpy as np
import torch
import torch.nn as nn
from accelerate import Accelerator
from library.device_utils import init_ipex, clean_memory_on_device

init_ipex()

from library import (
    anima_block_compile,
    anima_models,
    anima_train_utils,
    anima_utils,
    ckpt_skip_auto,
    cuda_memory,
    flux_train_utils,
    micro_batch,
    tier_timing,
    qwen_image_autoencoder_kl,
    sd3_train_utils,
    strategy_anima,
    strategy_base,
    timestep_presets,
    train_util,
)
from library.custom_train_functions import (
    apply_snr_weight_for_flow_matching,
    maybe_apply_antithetic_noise_pairing,
)
import train_network
from library.utils import setup_logging
from library.lycoris_fast import (ckpt_merged_bytes, ckpt_merged_invalidate, enable_compiled_rebuild,
                                  install_fast_lokr_forward)
from library.ramtorch_util import apply_ramtorch_to_module

setup_logging()
import logging

logger = logging.getLogger(__name__)


def anima_patch_spatial(anima) -> int:
    """The DiT's spatial patch size (anima_models.Anima.patch_spatial; 2 for every Anima)."""
    return int(getattr(anima, "patch_spatial", None) or getattr(anima, "spatial_patch_size", None) or 2)


def tokens_of_latents(latents: torch.Tensor, patch: int) -> int:
    """DiT tokens of one sample of this micro-step: ceil(H/p) * ceil(W/p) over the latent grid (one frame)."""
    return tokens_of_grid(int(latents.shape[-2]), int(latents.shape[-1]), patch)


def tokens_of_grid(h: int, w: int, patch: int) -> int:
    """DiT tokens of an h x w latent grid: the patches of `patch` x `patch` latent pixels, partial ones rounded up."""
    return -(-h // patch) * -(-w // patch)


VAE_SPATIAL_DOWNSCALE = 8  # the Qwen-Image VAE: pixels -> latents (library/qwen_image_autoencoder_kl.py, bucket_reso_steps 16)


def micro_step_tokens(latents: torch.Tensor, patch: int) -> int:
    """DiT tokens of one forward over these latents: rows x tokens per sample (the activation memory of a micro-step
    scales with this, so --anima_no_checkpoint_max_tokens / --anima_half_checkpoint_max_tokens compare against it)."""
    return int(latents.shape[0]) * tokens_of_latents(latents, patch)


# Per-micro-step gradient checkpointing modes of the DiT Blocks (apply_checkpointing_for_tokens).
CKPT_NONE, CKPT_PARTIAL, CKPT_ALL = "none", "partial", "all"
CKPT_HALF = CKPT_PARTIAL  # compatibility name for the N2 shorthand


@lru_cache(maxsize=32)
def _parse_ckpt_skip_table(spec):
    """Validate syntax/order before the model's block count is available; retain symbolic 'all'."""
    if spec is None or spec == "":
        return ()
    rows = []
    previous_tokens, previous_k = 0, "all"
    try:
        for entry in spec.split(","):
            limit, value = (part.strip() for part in entry.split(":"))
            if not limit.isdecimal() or not (value == "all" or value.isdecimal()):
                raise ValueError
            tokens = int(limit)
            k = "all" if value == "all" else int(value)
            # Ordering involving symbolic 'all' is checked after resolving the model's block count.
            if tokens <= previous_tokens or (k != "all" and previous_k != "all" and k > previous_k):
                raise ValueError
            rows.append((tokens, k))
            previous_tokens, previous_k = tokens, k
    except (ValueError, AttributeError):
        raise ValueError("--anima_ckpt_skip_blocks_by_tokens requires positive ascending token limits and"
                         " non-increasing nonnegative skip counts (or all): e.g. 1024:all,4096:12,9216:3") from None
    return tuple(rows)


@lru_cache(maxsize=32)
def parse_ckpt_skip_table(spec, num_blocks) -> tuple[tuple[int, int], ...]:
    """Resolve 'all' and validate every skip count against the loaded model."""
    rows = tuple((tokens, num_blocks if k == "all" else k) for tokens, k in _parse_ckpt_skip_table(spec))
    if any(k > num_blocks for _, k in rows):
        raise ValueError(f"--anima_ckpt_skip_blocks_by_tokens: k must be <= num_blocks ({num_blocks})")
    if any(right[1] > left[1] for left, right in zip(rows, rows[1:])):
        raise ValueError("--anima_ckpt_skip_blocks_by_tokens: skip counts must be non-increasing")
    return rows


def checkpoint_token_limits(args) -> tuple[int, int]:
    """(N1, N2) = --anima_no_checkpoint_max_tokens / --anima_half_checkpoint_max_tokens; 0 = that regime is off."""
    n1 = int(getattr(args, "anima_no_checkpoint_max_tokens", 0) or 0)
    n2 = int(getattr(args, "anima_half_checkpoint_max_tokens", 0) or 0)
    return max(n1, 0), max(n2, 0)


def ckpt_skip_switching(args) -> bool:
    """Only token tables / their N1/N2 shorthands need per-micro-step switching."""
    return bool(getattr(args, "anima_ckpt_skip_blocks_by_tokens", None) or any(checkpoint_token_limits(args)))


CKPT_SKIP_BUDGET_FLASH_FLOOR = 0.6  # below it the partitioner was seen to recompute the flash forward (see the help text)


@lru_cache(maxsize=32)
def parse_ckpt_skip_budget_table(spec) -> tuple[tuple[int, float], ...]:
    """--anima_ckpt_skip_budget_by_tokens: ((inclusive token ceiling, budget), ...), ceilings ascending, budgets in (0, 1]."""
    if spec is None or spec == "":
        return ()
    rows, previous = [], 0
    try:
        for entry in spec.split(","):
            limit, value = (part.strip() for part in entry.split(":"))
            if not limit.isdecimal():
                raise ValueError
            tokens, budget = int(limit), float(value)
            if tokens <= previous or not 0.0 < budget <= 1.0:
                raise ValueError
            rows.append((tokens, budget))
            previous = tokens
    except (ValueError, AttributeError):
        raise ValueError("--anima_ckpt_skip_budget_by_tokens requires positive ascending token limits and budgets in"
                         " (0, 1]: e.g. 1024:1.0,9216:0.7") from None
    return tuple(rows)


def checkpoint_skip_budget_for_tokens(args, tokens: int) -> float:
    """The un-checkpointed Blocks' activation memory budget of a micro-step: the first inclusive token ceiling wins, above
    the table 1.0 (the default partition)."""
    for limit, budget in parse_ckpt_skip_budget_table(getattr(args, "anima_ckpt_skip_budget_by_tokens", None)):
        if tokens <= limit:
            return budget
    return 1.0


def validate_checkpoint_skip_args(args) -> None:
    """Validate before loading weights; model-dependent bounds are checked in prepare."""
    n = int(getattr(args, "gradient_checkpointing_skip_blocks", 0) or 0)
    if n < 0:
        raise ValueError("--gradient_checkpointing_skip_blocks must be >= 0")
    n1, n2 = checkpoint_token_limits(args)
    if n1 and n2 and n2 < n1:
        raise ValueError(f"--anima_half_checkpoint_max_tokens ({n2}) must be >= --anima_no_checkpoint_max_tokens ({n1})"
                         f" / --anima_half_checkpoint_max_tokens는 {n1} 이상이어야 합니다")
    spec = getattr(args, "anima_ckpt_skip_blocks_by_tokens", None)
    if spec and (n1 or n2):
        raise ValueError("--anima_ckpt_skip_blocks_by_tokens cannot be combined with N1/N2 checkpoint token limits")
    table = _parse_ckpt_skip_table(spec)
    if table and table[-1][1] != "all" and n > table[-1][1]:
        raise ValueError(f"--gradient_checkpointing_skip_blocks ({n}) must be <= the last table skip count"
                         f" ({table[-1][1]}) so skip counts stay non-increasing with tokens")
    if n or ckpt_skip_switching(args):
        if not args.gradient_checkpointing:
            logger.warning("Anima: checkpoint skip options ignored because --gradient_checkpointing is not enabled")
            args.gradient_checkpointing_skip_blocks = 0
            args.anima_ckpt_skip_blocks_by_tokens = None
            args.anima_no_checkpoint_max_tokens = args.anima_half_checkpoint_max_tokens = 0
        elif int(getattr(args, "blocks_to_swap", 0) or 0) > 0:
            raise ValueError("checkpoint skipping cannot be combined with --blocks_to_swap")
    keep_free = getattr(args, "anima_ckpt_skip_keep_free_gib", None)
    if keep_free is not None:
        if not (math.isfinite(keep_free) and keep_free > 0):
            raise ValueError(f"--anima_ckpt_skip_keep_free_gib must be a positive number of GiB, got {keep_free}")
        if not args.gradient_checkpointing:
            logger.warning("Anima: --anima_ckpt_skip_keep_free_gib ignored because --gradient_checkpointing is not enabled")
            args.anima_ckpt_skip_keep_free_gib = None
        elif not ckpt_skip_switching(args):
            raise ValueError("--anima_ckpt_skip_keep_free_gib lowers the per-micro-step skip counts of"
                             " --anima_ckpt_skip_blocks_by_tokens (or the N1/N2 token limits): set one of them, it is the"
                             " upper bound / 건너뛸 블록 수의 상한이 되는 --anima_ckpt_skip_blocks_by_tokens(또는"
                             " N1/N2)를 함께 지정하세요")
    budgets = parse_ckpt_skip_budget_table(getattr(args, "anima_ckpt_skip_budget_by_tokens", None))
    if budgets:
        if not args.gradient_checkpointing:
            logger.warning("Anima: --anima_ckpt_skip_budget_by_tokens ignored because --gradient_checkpointing is not"
                           " enabled (without checkpointing --anima_activation_memory_budget is the knob)")
            args.anima_ckpt_skip_budget_by_tokens = None
            return
        if not getattr(args, "anima_block_compile", False):
            raise ValueError("--anima_ckpt_skip_budget_by_tokens needs --anima_block_compile: the budget is applied where"
                             " the compiled Block graphs are split into forward and backward")
        if not anima_block_compile.region_budget_available():
            raise ValueError("--anima_ckpt_skip_budget_by_tokens needs torch.autograd.graph.region_activation_memory_budget"
                             f" (torch >= 2.14), this is torch {torch.__version__}")
        if not (n or ckpt_skip_switching(args)):
            raise ValueError("--anima_ckpt_skip_budget_by_tokens only acts on Blocks that skip checkpointing: set"
                             " --anima_ckpt_skip_blocks_by_tokens (or N1/N2, --gradient_checkpointing_skip_blocks) too")
        low = min(budget for _, budget in budgets)
        if low < 1.0:
            # the budgeted entry must be one whole compiled graph with a forward / backward split
            if getattr(args, "anima_block_compile_backend", "inductor") == "eager":
                raise ValueError("--anima_ckpt_skip_budget_by_tokens needs --anima_block_compile_backend inductor or"
                                 " aot_eager: the eager backend does not split the graph, the budget would do nothing")
            if getattr(args, "split_attn", False):
                raise ValueError("--anima_ckpt_skip_budget_by_tokens cannot be combined with --split_attn: its per-row"
                                 " attention breaks the Block's graph and the budget needs the whole Block in one graph")
            for (floor, ceiling), budget in zip(_budget_bands(budgets), (budget for _, budget in budgets)):
                if budget < 1.0 and not _skips_blocks_between(args, floor, ceiling):
                    logger.warning(f"Anima: --anima_ckpt_skip_budget_by_tokens {ceiling}:{budget:g} has no effect: no Block"
                                   f" skips checkpointing at {floor}..{ceiling} tokens (see"
                                   " --anima_ckpt_skip_blocks_by_tokens) / 이 토큰 구간에는 체크포인트를 건너뛰는"
                                   " 블록이 없어 예산이 적용되지 않습니다")
        if low < CKPT_SKIP_BUDGET_FLASH_FLOOR:
            logger.warning(f"Anima: --anima_ckpt_skip_budget_by_tokens {low:g} is below {CKPT_SKIP_BUDGET_FLASH_FLOOR}: on"
                           " Anima 2.9B LoKr+DoRA the partitioner then recomputed both flash attention forwards of a"
                           " Block in backward (0.5 at 16,384 tokens, 0.4 at 4,096 / 9,216), which costs time and not"
                           " only memory")


def _budget_bands(budgets) -> list[tuple[int, int]]:
    """The inclusive token range of every budget row: (previous ceiling + 1, its ceiling)."""
    floors = [1] + [ceiling + 1 for ceiling, _ in budgets[:-1]]
    return [(floor, ceiling) for floor, (ceiling, _) in zip(floors, budgets)]


def _skips_blocks_between(args, floor: int, ceiling: int) -> bool:
    """Whether some token count in floor..ceiling has Blocks that skip checkpointing. Before the model is loaded: 'all'
    and the N1 / N2 shorthands count as skipping (0 Blocks of a table row and a fixed N of 0 do not)."""
    spec = getattr(args, "anima_ckpt_skip_blocks_by_tokens", None)
    n1, n2 = checkpoint_token_limits(args)
    rows = list(_parse_ckpt_skip_table(spec)) if spec else [(n1, "all")] * bool(n1) + [(n2, "half")] * bool(n2 > n1)
    fixed = int(getattr(args, "gradient_checkpointing_skip_blocks", 0) or 0)
    start = floor
    for limit, k in rows:  # ascending ceilings: row covers start..limit
        if limit >= start:
            if k:  # 'all', 'half' or a positive count
                return True
            start = limit + 1
            if start > ceiling:
                return False
    return bool(fixed)  # above the table the fixed N applies


def validate_checkpoint_token_limits(args) -> None:
    """Compatibility entry point; includes the new skip argument validation."""
    validate_checkpoint_skip_args(args)


def _checkpoint_skip_table(args, num_blocks):
    spec = getattr(args, "anima_ckpt_skip_blocks_by_tokens", None)
    if spec:
        return parse_ckpt_skip_table(spec, num_blocks)
    n1, n2 = checkpoint_token_limits(args)
    # Equal limits preserve N1 precedence: N2 has an empty band.
    return tuple([(n1, num_blocks)] if n1 else []) + tuple([(n2, num_blocks // 2)] if n2 > n1 else [])


def checkpoint_skip_for_tokens(args, tokens: int, swapping: bool, num_blocks: int) -> int:
    """First inclusive token ceiling wins; above the table retain the fixed N."""
    if not args.gradient_checkpointing or swapping:
        return 0
    for limit, k in _checkpoint_skip_table(args, num_blocks):
        if tokens <= limit:
            return k
    return int(getattr(args, "gradient_checkpointing_skip_blocks", 0) or 0)


# Options that couple the rows of one forward: under --anima_micro_batch_max_tokens a chunk is not the batch (and under
# --step_rows a pack is several forwards: micro_batch.step_rows_messages, checked by train_network.py for every
# trainer). The lists live in library/micro_batch.py.
_MICRO_BATCH_REFUSED = micro_batch.ROW_COUPLING_REFUSED
_MICRO_BATCH_WARNED = micro_batch.ROW_COUPLING_WARNED


def validate_micro_batch_args(args) -> list[str]:
    """--anima_micro_batch_max_tokens: >= 0, and when > 0 the row-coupling options above: ValueError for the refused ones,
    a message (returned; assert_extra_args logs it) for the warned ones. 0 accepts anything (--step_rows has its own
    call of the same checks)."""
    budget = int(getattr(args, "anima_micro_batch_max_tokens", 0) or 0)
    if budget < 0:
        raise ValueError(f"--anima_micro_batch_max_tokens must be >= 0 (0 = off), got {budget}")
    if budget == 0:
        return []
    return micro_batch.row_coupling_messages(args, f"--anima_micro_batch_max_tokens {budget}")


def checkpoint_mode_for_tokens(args, tokens: int, swapping: bool, num_blocks: int = 40) -> str:
    """Compatibility/logging wrapper: none / partial / all checkpointed blocks."""
    if not args.gradient_checkpointing:
        return CKPT_NONE
    k = checkpoint_skip_for_tokens(args, tokens, swapping, num_blocks)
    return CKPT_NONE if k == num_blocks else CKPT_PARTIAL if k else CKPT_ALL


def apply_checkpointing_for_tokens(anima, args, tokens: int, unsloth: bool, swapping: bool, skip: Optional[int] = None) -> int:
    """Apply a tail skip count only when it changes; fixed N is set during prepare. skip: a count at or below the
    table's for these tokens (--anima_ckpt_skip_keep_free_gib), None = the table's."""
    k = checkpoint_skip_for_tokens(args, tokens, swapping, anima.num_blocks)
    if skip is not None:
        k = max(0, min(k, int(skip)))
    if not args.gradient_checkpointing or swapping or not ckpt_skip_switching(args):
        return k
    if getattr(anima, "_anima_ckpt_skip", None) == k:
        return k
    anima.enable_gradient_checkpointing(cpu_offload=bool(getattr(args, "cpu_offload_checkpointing", False)),
                                        unsloth_offload=unsloth, skip_blocks=k)
    anima._anima_ckpt_skip = k
    return k


def validate_block_compile_args(args) -> None:
    """--anima_block_compile (library/anima_block_compile.py): refused with what its compiled Block graphs cannot hold or
    would re-trace every step. Raises ValueError."""
    if not getattr(args, "anima_block_compile", False):
        return

    def refuse(why: str):
        raise ValueError(f"--anima_block_compile: {why}")

    if getattr(args, "use_ramtorch", False) or getattr(args, "use_ramtorch_network", False):
        refuse("not with RamTorch (--use_ramtorch / --use_ramtorch_network): the streamed base weights change device"
               " inside the graph")
    if getattr(args, "blocks_to_swap", None):
        refuse("not with --blocks_to_swap: a swapped Block's weights change device between calls (a re-trace per step)")
    if getattr(args, "torch_compile", False):
        refuse("not together with --torch_compile (accelerate's regional compile): the Blocks are compiled here")
    module = str(getattr(args, "network_module", "") or "")
    if getattr(args, "lycoris_stock", False) and module.startswith("lycoris"):
        refuse("not with --lycoris_stock: the stock LyCORIS forwards read org_module[0] through a bound method, which"
               " dynamo cannot trace; the fixed paths re-bind them")
    net_kwargs = dict(item.split("=", 1) for item in (getattr(args, "network_args", None) or []) if "=" in item)
    algo = str(net_kwargs.get("algo", "lora") or "lora").strip().lower()
    if module.startswith("lycoris") and algo == "dylora":
        # unfit by design, not fixable in the fork: dylora draws its random rank per forward (dylora.py:114-116, a Python
        # random number that sets the step's tensor shapes: a graph per rank at best) and the fixed path reads
        # torch._C._current_graph_task_id() to give a checkpoint recompute the forward's draw - neither traces
        refuse("not with LyCORIS DyLoRA (algo=dylora): it draws a random rank per forward, which sets the tensor shapes"
               " of the step, and reuses it in a checkpoint recompute through torch._C._current_graph_task_id(); a"
               " compiled graph can hold neither. Use another algo or train eager")
    if module == "networks.dylora":
        # kohya's DyLoRA (networks/dylora.py:110-123): random.randint per forward, then requires_grad flipped on that
        # rank's slice of the parameters inside the forward - a parameter mutation in the traced code and a re-guard per
        # drawn rank
        refuse("not with networks.dylora: kohya's DyLoRA draws a random rank every forward and flips requires_grad on"
               " that rank's slice of its parameters inside the forward (graph breaks, a recompile per drawn rank). Use"
               " another network or train eager")
    mode = getattr(args, "anima_block_compile_dynamic", "union")
    if mode not in anima_block_compile.DYNAMIC_MODES:
        refuse(f"--anima_block_compile_dynamic must be one of {anima_block_compile.DYNAMIC_MODES}, got {mode!r}")
    raw = getattr(args, "anima_activation_memory_budget", None)
    budget = 1.0 if raw is None else float(raw)
    if not 0.0 < budget <= 1.0:
        refuse(f"--anima_activation_memory_budget must be in (0, 1], got {budget}")
    raw = getattr(args, "anima_block_compile_recompile_limit", None)
    if (128 if raw is None else int(raw)) < 8:
        refuse("--anima_block_compile_recompile_limit must be >= 8")


def _is_routed_lokr_args(args) -> bool:
    if not str(getattr(args, "network_module", "") or "").startswith("lycoris"):
        return False
    net_kwargs = dict(item.split("=", 1) for item in (getattr(args, "network_args", None) or []) if "=" in item)
    return str(net_kwargs.get("algo", "") or "").strip().lower() == "routed-lokr"


def _disable_ckpt_reuse_for_routed_lokr(args) -> bool:
    """algo=routed-lokr changes the active expert per micro-step, so single-adapter merged-weight checkpoint caching
    (--anima_ckpt_nograd_merged / --anima_ckpt_reuse_attn, enabled in config_anima29.toml) cannot apply; force both off
    with a clear notice."""
    nograd = bool(getattr(args, "anima_ckpt_nograd_merged", False))
    reuse = bool(getattr(args, "anima_ckpt_reuse_attn", False))
    if not (nograd or reuse) or not _is_routed_lokr_args(args):
        return False
    args.anima_ckpt_nograd_merged = False
    args.anima_ckpt_reuse_attn = False
    anima_models.CKPT_NOGRAD_MERGED = False
    anima_models.CKPT_REUSE_ATTN = False
    logger.warning(
        "Anima: algo=routed-lokr switches the active expert per micro-step; forcing"
        " anima_ckpt_nograd_merged=False and anima_ckpt_reuse_attn=False (saves ~4.7 GiB merged-cache VRAM)"
        " / algo=routed-lokr 는 마이크로스텝마다 활성 전문가가 바뀌므로 anima_ckpt_nograd_merged 와"
        " anima_ckpt_reuse_attn 을 자동으로 끕니다"
    )
    return True


def validate_ckpt_reuse_args(args) -> None:
    """--anima_ckpt_nograd_merged / --anima_ckpt_reuse_attn (library/anima_models.py NoGradFirstPassCheckpointer): refused
    where the switch would silently do nothing or cannot work. Raises ValueError."""
    if _disable_ckpt_reuse_for_routed_lokr(args):
        return
    nograd = bool(getattr(args, "anima_ckpt_nograd_merged", False))
    reuse = bool(getattr(args, "anima_ckpt_reuse_attn", False))
    if not (nograd or reuse):
        return
    if reuse and not nograd:
        raise ValueError("--anima_ckpt_reuse_attn requires --anima_ckpt_nograd_merged: the stored self-attention output is"
                         " produced by that checkpoint's no-grad first pass")
    # the offload checkpointers and block swap keep their own checkpoint paths in Block.forward: the switch would be ignored
    for flag in ("unsloth_offload_checkpointing", "cpu_offload_checkpointing", "blocks_to_swap"):
        if getattr(args, flag, None):
            raise ValueError(f"--anima_ckpt_nograd_merged replaces the plain gradient checkpoint of a Block; not with"
                             f" --{flag}, which uses another one")
    if getattr(args, "anima_stock_lycoris", False):
        # prepare_anima_runtime does not install the fast LoKr+DoRA forward then, and LyCORIS's stock forward never reads
        # the cache: it would only be built (Anima 2.9B: 4.69 GiB of VRAM, every merged weight rebuilt once more per
        # optimizer step). lycoris_fast.ckpt_merged_modules also returns nothing while that forward is not installed.
        raise ValueError("--anima_ckpt_nograd_merged caches the merged weights for the fork's fast LoKr+DoRA forward; not"
                         " with --anima_stock_lycoris, whose stock LyCORIS forward never reads that cache (it would only"
                         " cost VRAM and a rebuild per optimizer step). Remove one of the two options")
    if not getattr(args, "gradient_checkpointing", False):
        logger.warning("Anima: --anima_ckpt_nograd_merged / --anima_ckpt_reuse_attn change nothing without"
                       " --gradient_checkpointing")
    if reuse:
        if getattr(args, "attn_mode", None) != "flash":
            raise ValueError("--anima_ckpt_reuse_attn needs --attn_mode flash: it calls flash-attn's backward kernel with"
                             " the output and softmax_lse the first pass stored")
        if getattr(args, "split_attn", False):
            raise ValueError("--anima_ckpt_reuse_attn is not supported with --split_attn (one flash call per row)")
        if not anima_models.attention.flash_reuse_available():
            logger.warning("Anima: --anima_ckpt_reuse_attn changes nothing with this flash-attn: it has no separate backward"
                           " op (flash_attn_interface._wrapped_flash_attn_backward), the recompute runs the forward kernel"
                           " as before")


def ckpt_reuse_not_applied_warning(args) -> Optional[str]:
    """The warning for a script that parses --anima_ckpt_nograd_merged / --anima_ckpt_reuse_attn (they are options of
    anima_train_network.setup_parser, which anima_train_addift.py and anima_train_leco.py's dataset-backed iLECO share)
    but never calls prepare_anima_runtime: the module switches stay off and the options do nothing there. None when no
    option is given or the switches are on."""
    given = [f"--{name}" for name in ("anima_ckpt_nograd_merged", "anima_ckpt_reuse_attn") if getattr(args, name, False)]
    if not given or anima_models.CKPT_NOGRAD_MERGED:
        return None
    return (f"Anima: {' / '.join(given)} has no effect in this script: only anima_train_network.py applies it"
            " (prepare_anima_runtime); the Blocks keep the plain gradient checkpoint")


def network_trains_t_embedder(network) -> bool:
    """True if the network has trainable modules on the DiT's timestep embedding (t_embedder / t_embedding_norm): a
    LyCORIS preset that targets TimestepEmbedding (anima-full-no-excludes, anima-inpaint) names them
    lora_unet_t_embedder_1_linear_1 / _2."""
    if network is None:
        return False
    for name, parameter in getattr(network, "named_parameters", lambda: [])():
        if parameter.requires_grad and ("t_embedder" in name or "t_embedding_norm" in name):
            return True
    return False


def ckpt_reuse_text_grad_warning(network, train_text_encoder: bool) -> Optional[str]:
    """The warning for --anima_ckpt_nograd_merged (switched on) with a trained llm_adapter, text encoder or t_embedder;
    None otherwise. The checkpoint node hands back one gradient per Block for a tensor that enters every Block from
    outside - the text conditioning (crossattn_emb: the trainer marks it requires_grad under gradient checkpointing) and
    the timestep embedding (emb / adaln_lora from t_embedder) - summed inside the Block in that tensor's dtype before the
    sum over Blocks; the plain checkpoint sums every use flat. Whatever is trained behind such a tensor gets gradients
    that differ from the flag-off run by that rounding (t_embedder LoKr+DoRA on a 4-Block toy: up to ~1e-2 relative on a
    bf16 stream, ~4e-7 with --anima_stream_fp32; tests/test_anima_ckpt_reuse_review2.py); every other LoKr / DoRA
    gradient is not affected."""
    if not anima_models.CKPT_NOGRAD_MERGED:
        return None
    from library.anima38.training import network_trains_llm_adapter

    text = [name for name, on in (("llm_adapter", network_trains_llm_adapter(network)),
                                  ("the text encoder", bool(train_text_encoder))) if on]
    timestep = network_trains_t_embedder(network)
    trained = text + (["t_embedder"] if timestep else [])
    if not trained:
        return None
    names = trained[0] if len(trained) == 1 else ", ".join(trained[:-1]) + " and " + trained[-1]
    if text and timestep:
        summed = ("the text-conditioning and timestep-embedding gradients are summed per Block first (the text"
                  " conditioning in its fp16 / bf16 dtype, the timestep embedding in the stream's dtype: fp32 with"
                  " --anima_stream_fp32)")
    elif timestep:
        summed = ("the timestep-embedding gradient is summed per Block first (in the stream's dtype: fp32 with"
                  " --anima_stream_fp32, else the training dtype)")
    else:
        summed = "the text-conditioning gradient is summed per Block first (in its fp16 / bf16 dtype)"
    rest = "all other LoKr / DoRA gradients are unchanged" if timestep else "the DiT's LoKr / DoRA gradients are unchanged"
    return (f"Anima: --anima_ckpt_nograd_merged with {names} trained: {summed}, so those gradients differ from the"
            f" flag-off run by rounding (not bit-identical); {rest}")


_CKPT_STEP_HOOK = None  # the handle of the global optimizer-step hook below (registered once per process)


def invalidate_ckpt_merged_on_optimizer_steps() -> None:
    """--anima_ckpt_nograd_merged: every optimizer.step() of the process invalidates the checkpoint merged-weight cache
    (lycoris_fast.ckpt_merged_invalidate). A global torch.optim hook, so it does not depend on where the training loop
    steps: the cache's own keys cannot see an optimizer that writes through p.data (CAME does)."""
    global _CKPT_STEP_HOOK
    if _CKPT_STEP_HOOK is None:
        from torch.optim.optimizer import register_optimizer_step_post_hook

        _CKPT_STEP_HOOK = register_optimizer_step_post_hook(lambda optimizer, args, kwargs: ckpt_merged_invalidate())


def validate_stream_args(args) -> None:
    """--anima_stream_fp32: refused where the fp32 parts could not run or the switch would be skipped. Raises ValueError."""
    if not getattr(args, "anima_stream_fp32", False):
        return
    # autocast off needs an fp32 network and base weights; deepspeed and text-encoder-only training skip the switch
    for flag in ("full_bf16", "full_fp16", "deepspeed", "network_train_text_encoder_only"):
        if getattr(args, flag, False):
            raise ValueError(f"--anima_stream_fp32 is not supported with --{flag}")
    if args.mixed_precision not in ("bf16", "fp16"):
        logger.warning("Anima: --anima_stream_fp32 changes nothing without bf16 or fp16 mixed precision")


def validate_tier_timing_args(args) -> None:
    """--anima_tier_timing_every must be >= 1 when --anima_tier_timing is on. Raises ValueError."""
    if not getattr(args, "anima_tier_timing", False):
        return
    every = int(getattr(args, "anima_tier_timing_every", 50) or 0)
    if every < 1:
        raise ValueError(f"--anima_tier_timing_every must be >= 1 (optimizer steps between reports), got {every}")


# Loss / noise options of the shared parser (train_util, custom_train_functions, train_network) that the Anima path never
# reads (checked 2026-12-03): Anima draws plain Gaussian noise (torch.randn_like in get_noise_pred_and_target and the
# iLECO / ADDifT paths), takes its timesteps from flux_train_utils.get_noisy_model_input_and_timesteps, trains on the flow
# target noise - latents with a flow-matching scheduler, and its post_process_loss applies only --min_snr_gamma.
# Groups of ((option, values that change nothing - the parser default among them), ...), why.
ANIMA_IGNORED_OPTION_GROUPS = (
    ((("noise_offset", (None, 0)), ("noise_offset_random_strength", (False,)), ("adaptive_noise_scale", (None, 0)),
      ("multires_noise_iterations", (None, 0)), ("multires_noise_discount", (0.3,))),
     "Anima draws plain Gaussian noise (torch.randn_like); noise offset and multires noise exist only in the SD-family"
     " noise path, train_util.get_noise_noisy_latents_and_timesteps (--ip_noise_gamma does apply)"),
    ((("zero_terminal_snr", (False,)),),
     "it rescales DDPM betas, and Anima uses a flow-matching scheduler"),
    ((("v_parameterization", (False,)),),
     "the Anima target is always the flow velocity noise - latents"),
    ((("scale_v_pred_loss_like_noise_pred", (False,)), ("v_pred_like_loss", (None, 0)),
      ("debiased_estimation_loss", (False,))),
     "these DDPM loss weightings run only on the non-flow path of train_network's post_process_loss; Anima's applies"
     " only --min_snr_gamma"),
    ((("timestep_distribution", ("uniform",)), ("logit_normal_mean", (0.0,)), ("logit_normal_std", (1.1,))),
     "they shape the SD-family DDPM timestep sampler; Anima samples with --timestep_sampling / --sigmoid_scale (or"
     " --weighting_scheme / --logit_mean / --logit_std with --timestep_sampling sigma)"),
    ((("flow_model", (False,)), ("flow_timestep_distribution", ("logit_normal",)), ("flow_logit_mean", (0.0,)),
      ("flow_logit_std", (1.0,)), ("flow_uniform_shift", (False,)), ("flow_uniform_base_pixels", (1048576.0,)),
      ("flow_uniform_static_ratio", (None,))),
     "they switch SD-family models to Rectified Flow (train_util); Anima is a flow model already and samples with"
     " --timestep_sampling"),
)


def anima_ignored_option_messages(args) -> list[str]:
    """One warning per group of ANIMA_IGNORED_OPTION_GROUPS with a member set to a value that would matter elsewhere,
    one for --min_timestep / --max_timestep narrowing the range without --adaptive_timestep_sampling (only the adaptive
    sampler reads them), and one for --discrete_flow_shift other than 1 with a --timestep_sampling that does not apply
    it (only 'shift' and 'sigma' do). Never changes args."""
    def flag(name, value):
        return f"--{name}" if value is True else f"--{name} {value}"

    messages = []
    for options, why in ANIMA_IGNORED_OPTION_GROUPS:
        given = [flag(name, getattr(args, name)) for name, inert in options if getattr(args, name, inert[0]) not in inert]
        if given:
            messages.append(f"Anima: {' / '.join(given)} has no effect: {why}. Remove it")
    adaptive = bool(getattr(args, "adaptive_timestep_sampling", False))
    if not adaptive:
        full_range = (("min_timestep", (None, 0)), ("max_timestep", (None, 1000)))  # Anima: 1000 train timesteps
        given = [flag(name, getattr(args, name)) for name, inert in full_range if getattr(args, name, None) not in inert]
        if given:
            messages.append(f"Anima: {' / '.join(given)} has no effect without --adaptive_timestep_sampling: the Anima"
                            " sampler (flux_train_utils.get_noisy_model_input_and_timesteps) does not read it")
        shift = getattr(args, "discrete_flow_shift", 1.0)
        sampling = getattr(args, "timestep_sampling", "sigmoid")
        if shift not in (None, 1.0) and sampling not in ("shift", "sigma"):
            messages.append(f"Anima: --discrete_flow_shift {shift} has no effect with --timestep_sampling {sampling}: only"
                            " 'shift' and 'sigma' apply it (sample images use the prompt's flow shift)")
    return messages


class AnimaNetworkTrainer(train_network.NetworkTrainer):
    def __init__(self):
        super().__init__()
        self.sample_prompts_te_outputs = None
        # Anima is a flow-matching model; timesteps are returned already in [0, 1]
        # (divided by 1000), so the HF Tweedie must treat them as sigmas directly.
        self.hf_prediction_mode = "flow"
        self.hf_timesteps_in_sigma = True
        # Same convention for the multiscale x0-prediction anchor loss (flow Tweedie
        # on sigmas in [0, 1]).
        self.anchor_prediction_mode = "flow"
        self.anchor_timesteps_in_sigma = True
        self._ot_logged = False    # fires a one-time first-batch OT log
        self._cfm_logged = False   # fires a one-time first-batch CFM log
        self.ileco_text_encoder_conds = None
        self.ileco_prompt_pairs = None
        self.addift_pair_settings = None
        self._tsm_grouped_supported = True  # TSM-LoKr tsm_grouped_accumulation: see get_noise_pred_and_target
        self._ckpt_skips_logged = set()  # per-token-count checkpointing modes announced once (get_noise_pred_and_target)
        self._ckpt_budgets_logged = set()  # --anima_ckpt_skip_budget_by_tokens: the budgets announced once
        self._ckpt_auto = None  # --anima_ckpt_skip_keep_free_gib: library/ckpt_skip_auto.SkipController, at the first micro-step
        self._ckpt_auto_open = False  # between on_micro_step_start and on_micro_step_end: the forwards the option chooses for
        self._ckpt_auto_pending = None  # (tokens, skip count, bytes allocated, bytes reserved) at the start of the running
        # micro-step; False = more than one forward in it
        self._ckpt_auto_last = {}  # micro-step tokens -> the skip count last chosen
        self._ckpt_auto_changes = {}  # micro-step tokens -> how often its count changed (the log is limited)
        self._ckpt_last_k = None  # the skip count of the last training forward (ANIMA_CKPT_SKIP_PROBE)
        self._train_dataset_group = None  # --anima_block_compile: the buckets' token counts (after_network_loaded)
        self._tier_timer = None  # --anima_tier_timing: library/tier_timing.TierTimer, created at the first micro-step
        if os.environ.get("ANIMA_CKPT_SKIP_PROBE") == "1":
            # Bind instrumentation only when requested: the default micro-step hooks have zero probe overhead.
            self._ckpt_skip_probe_span = None
            self.on_micro_step_start = self._probe_micro_step_start
            self.on_micro_step_end = self._probe_micro_step_end
        self._ckpt_merged_unet = None  # --anima_ckpt_nograd_merged: the DiT, for the one-time cache size log (on_epoch_end)
        self._ckpt_merged_logged = False
        self._stream_fp32 = False  # --anima_stream_fp32: the DiT was switched (prepare_unet_with_accelerator)
        self._micro_batch_logged = set()  # per-sample token counts whose chunking was announced (split_batch_for_backward)
        # Cache of zero padding masks keyed by (batch, height, width, dtype, device).
        # The Anima DiT consumes padding_mask read-only (resize/expand/concat, never
        # mutated in place), so a single reusable buffer per key avoids a fresh CUDA
        # allocation on every forward pass.
        self._padding_mask_cache = OrderedDict()  # 11-27: bounded LRU (one zero mask per bucket shape grew without limit)

    def get_padding_mask(self, batch_size: int, height: int, width: int, dtype: torch.dtype, device) -> torch.Tensor:
        """Return a cached zero padding mask for the given shape/dtype/device.

        Creates and caches the buffer on first use; subsequent calls with the same
        key return the identical tensor, eliminating per-forward allocation churn.
        """
        key = (batch_size, height, width, dtype, str(device))
        mask = self._padding_mask_cache.get(key)
        if mask is None:
            mask = torch.zeros(batch_size, 1, height, width, dtype=dtype, device=device)
            self._padding_mask_cache[key] = mask
            while len(self._padding_mask_cache) > 16:
                self._padding_mask_cache.popitem(last=False)
        else:
            self._padding_mask_cache.move_to_end(key)
        return mask

    def get_adaptive_model_type(self, args) -> str:
        return "flow_matching"

    def build_adaptive_model_fn(self, unet, accelerator, weight_dtype):
        """Build Anima-compatible model_fn for Algorithm 2 (adaptive timestep sampling).

        Handles:
        - 5D latent expansion ([B,C,H,W] -> [B,C,1,H,W])
        - Timestep scaling to [0, 1] range (divided by 1000)
        - Conditioning expansion to match arbitrary batch sizes from the adaptive sampler
        - Anima model's full conditioning signature (prompt_embeds, padding_mask, t5_ids, masks)
        """
        anima_model: anima_models.Anima = unet
        text_conds = self._adaptive_last_text_conds

        # Unpack the 4 core conditioning tensors
        prompt_embeds = text_conds[0].to(accelerator.device, dtype=weight_dtype)
        attn_mask = text_conds[1].to(accelerator.device) if len(text_conds) > 1 else None
        t5_input_ids = text_conds[2].to(accelerator.device, dtype=torch.long) if len(text_conds) > 2 else None
        t5_attn_mask = text_conds[3].to(accelerator.device) if len(text_conds) > 3 else None

        def model_fn(noisy_latents, timesteps, wdtype):
            """Model forward compatible with AdaptiveTimestepManager's contract.

            Args:
                noisy_latents: (N, C, H, W) 4D latents, N may differ from training batch
                timesteps: (N,) integer timesteps in [0, num_train_timesteps)
                wdtype: weight dtype for model inference

            Returns:
                model_output: (N, C, H, W) 4D prediction
            """
            N = noisy_latents.shape[0]

            # Expand conditioning to match N
            if prompt_embeds.shape[0] != N:
                ep = prompt_embeds[:1].expand(N, -1, -1).contiguous()
            else:
                ep = prompt_embeds

            if attn_mask is not None:
                if attn_mask.shape[0] != N:
                    em = attn_mask[:1].expand(N, -1).contiguous()
                else:
                    em = attn_mask
            else:
                em = None

            if t5_input_ids is not None:
                if t5_input_ids.shape[0] != N:
                    et5 = t5_input_ids[:1].expand(N, -1).contiguous()
                else:
                    et5 = t5_input_ids
            else:
                et5 = None

            if t5_attn_mask is not None:
                if t5_attn_mask.shape[0] != N:
                    et5m = t5_attn_mask[:1].expand(N, -1).contiguous()
                else:
                    et5m = t5_attn_mask
            else:
                et5m = None

            # Scale timesteps to [0, 1] range for Anima (Anima expects timesteps / 1000).
            # IMPORTANT: cast to wdtype (bf16/fp16) to match the training path, where
            # flux_train_utils.get_noisy_model_input_and_timesteps returns timesteps in
            # weight_dtype. The sinusoidal embedder inherits the timestep dtype, and the
            # AdaLN block runs with autocast explicitly disabled (enabled=use_fp32), so a
            # float32 embedding would crash against bf16 AdaLN weights.
            anima_ts = (timesteps.float() / 1000.0).to(wdtype)

            # 4D to 5D: [N, C, H, W] -> [N, C, 1, H, W]
            x_5d = noisy_latents.to(wdtype).unsqueeze(2)

            # Create padding mask matching the latent spatial dimensions
            h_latent = noisy_latents.shape[-2]
            w_latent = noisy_latents.shape[-1]
            padding_mask = self.get_padding_mask(N, h_latent, w_latent, wdtype, noisy_latents.device)

            # Autocast is required: the training forward pass runs under
            # accelerator.autocast(), which casts the float32 timestep embedding to
            # the model's weight dtype (bf16/fp16). Without it, bf16 AdaLN linear
            # layers receive float32 inputs and raise a dtype mismatch error.
            with torch.no_grad(), accelerator.autocast():
                output = anima_model(
                    x_5d,
                    anima_ts,
                    ep,
                    padding_mask=padding_mask,
                    target_input_ids=et5,
                    target_attention_mask=et5m,
                    source_attention_mask=em,
                )

            # 5D to 4D: [N, C, 1, H, W] -> [N, C, H, W]
            return output.squeeze(2)

        return model_fn

    def assert_extra_args(
        self,
        args,
        train_dataset_group: Union[train_util.DatasetGroup, train_util.MinimalDataset],
        val_dataset_group: Optional[train_util.DatasetGroup],
    ):
        # --- Flow matching feature ---
        if getattr(args, "flow_use_ot", False):
            logger.info("[Anima] Cosine Optimal Transport (OT): ENABLED -- noise vectors will be batch-reassigned each step.")

        if getattr(args, "contrastive_flow_matching", False):
            logger.info(
                f"[Anima] Contrastive Flow Matching (\u0394FM): ENABLED -- "
                f"cfm_lambda={getattr(args, 'cfm_lambda', 0.05)}. "
                "A negative contrastive loss term will be subtracted from the main loss each step."
            )

        for message in anima_ignored_option_messages(args):  # shared-parser loss / noise options Anima never reads
            logger.warning(message)

        if args.fp8_base or args.fp8_base_unet:
            logger.warning("fp8_base and fp8_base_unet are not supported. / fp8_baseとfp8_base_unetはサポートされていません。")
            args.fp8_base = False
            args.fp8_base_unet = False
        args.fp8_scaled = False  # Anima DiT does not support fp8_scaled

        if args.cache_text_encoder_outputs_to_disk and not args.cache_text_encoder_outputs:
            logger.warning("cache_text_encoder_outputs_to_disk is enabled, so cache_text_encoder_outputs is also enabled")
            args.cache_text_encoder_outputs = True

        if args.cache_text_encoder_outputs:
            assert train_dataset_group.is_text_encoder_output_cacheable(
                cache_supports_dropout=True
            ), "when caching Text Encoder output, shuffle_caption, token_warmup_step or caption_tag_dropout_rate cannot be used (use --cache_caption_variants for all but token_warmup_step)"

        if args.ileco:
            assert not args.addift, "--ileco and --addift cannot be enabled at the same time"
            assert (
                args.ileco_prompt_pairs is not None or args.ileco_target_prompt is not None
            ), "--ileco_target_prompt or --ileco_prompt_pairs is required when --ileco is enabled"
            assert args.ileco_loss_weight > 0, "--ileco_loss_weight must be greater than 0"
            assert args.reverse_weight > 0, "--reverse_weight must be greater than 0"
            if args.ileco_min_sigma is not None or args.ileco_max_sigma is not None:
                min_sigma = 0.0 if args.ileco_min_sigma is None else args.ileco_min_sigma
                max_sigma = 1.0 if args.ileco_max_sigma is None else args.ileco_max_sigma
                assert 0.0 <= min_sigma < max_sigma <= 1.0, "--ileco_min_sigma/max_sigma must satisfy 0 <= min < max <= 1"
            if not args.network_train_unet_only:
                logger.warning(
                    "--ileco trains through Anima DiT only. "
                    "Forcing --network_train_unet_only to avoid keeping the text encoder on GPU."
                )
                args.network_train_unet_only = True
            if not args.cache_latents:
                logger.warning(
                    "--ileco without --cache_latents keeps the VAE on GPU during training. "
                    "Enable --cache_latents or --cache_latents_to_disk to reduce VRAM usage."
                )
            if not args.gradient_checkpointing:
                logger.warning(
                    "--ileco without --gradient_checkpointing can use much more VRAM."
                )
        if args.addift:
            for dataset in train_dataset_group.datasets:
                assert hasattr(
                    dataset, "controlnet_subsets"
                ), "ADDifT requires a ControlNet-style dataset with conditioning_data_dir in every subset"
            assert args.addift_loss_weight > 0, "--addift_loss_weight must be greater than 0"
            assert args.reverse_weight > 0, "--reverse_weight must be greater than 0"
            if args.addift_mask_loss:
                assert (
                    args.addift_mask_data_dir is not None
                    or args.addift_alpha_mask is not None
                    or self.has_addift_mask_config(train_dataset_group)
                ), (
                    "--addift_mask_data_dir or --addift_alpha_mask is required in CLI or dataset TOML "
                    "when --addift_mask_loss is enabled"
                )
            if args.addift_pair_settings is not None:
                for dataset in train_dataset_group.datasets:
                    if getattr(dataset, "batch_size", 1) != 1:
                        logger.warning(
                            "--addift_pair_settings is most accurate with batch_size=1 because LoRA multiplier is global per forward pass."
                        )
            if args.addift_min_sigma is not None or args.addift_max_sigma is not None:
                min_sigma = 0.0 if args.addift_min_sigma is None else args.addift_min_sigma
                max_sigma = 1.0 if args.addift_max_sigma is None else args.addift_max_sigma
                assert 0.0 <= min_sigma < max_sigma <= 1.0, "--addift_min_sigma/max_sigma must satisfy 0 <= min < max <= 1"
            if not args.network_train_unet_only:
                logger.warning(
                    "--addift trains through Anima DiT only. "
                    "Forcing --network_train_unet_only to avoid keeping the text encoder on GPU."
                )
                args.network_train_unet_only = True
            if not args.cache_latents:
                logger.warning(
                    "--addift without --cache_latents keeps the VAE on GPU for target image latents. "
                    "Enable --cache_latents or --cache_latents_to_disk to reduce VRAM usage."
                )

        assert (
            args.network_train_unet_only or not args.cache_text_encoder_outputs
        ), "network for Text Encoder cannot be trained with caching Text Encoder outputs / Text Encoderの出力をキャッシュしながらText Encoderのネットワークを学習することはできません"

        assert (
            args.blocks_to_swap is None or args.blocks_to_swap == 0
        ) or not args.cpu_offload_checkpointing, "blocks_to_swap is not supported with cpu_offload_checkpointing"

        for message in validate_micro_batch_args(args):  # --anima_micro_batch_max_tokens >= 0; row-coupling options
            logger.warning(message)
        micro_batch.validate_step_rows(args)  # --step_rows: accumulation 1, batch_loss_norm_rows 0 / N (processes: train())
        self._train_dataset_group = train_dataset_group
        validate_block_compile_args(args)  # --anima_block_compile: no RamTorch / block swap / accelerate compile / stock LyCORIS
        validate_stream_args(args)  # --anima_stream_fp32: no full_bf16 / full_fp16 / deepspeed / text-encoder-only training
        validate_ckpt_reuse_args(args)  # --anima_ckpt_nograd_merged / --anima_ckpt_reuse_attn: plain checkpoint, flash
        not_applied = ckpt_reuse_not_applied_warning(args)  # anima_train_addift.py / iLECO: parsed, never switched on
        if not_applied:
            logger.warning(not_applied)
        validate_tier_timing_args(args)  # --anima_tier_timing_every >= 1

        if args.unsloth_offload_checkpointing:
            if not args.gradient_checkpointing:
                logger.warning("unsloth_offload_checkpointing is enabled, so gradient_checkpointing is also enabled")
                args.gradient_checkpointing = True
            assert (
                not args.cpu_offload_checkpointing
            ), "Cannot use both --unsloth_offload_checkpointing and --cpu_offload_checkpointing"
            assert (
                args.blocks_to_swap is None or args.blocks_to_swap == 0
            ), "blocks_to_swap is not supported with unsloth_offload_checkpointing"

        # Unsloth above implies gradient checkpointing; validate skips against that effective setting.
        validate_checkpoint_skip_args(args)

        train_dataset_group.verify_bucket_reso_steps(16)  # WanVAE spatial downscale = 8 and patch size = 2
        if val_dataset_group is not None:
            val_dataset_group.verify_bucket_reso_steps(16)

    def load_target_model(self, args, weight_dtype, accelerator):
        self.is_swapping_blocks = args.blocks_to_swap is not None and args.blocks_to_swap > 0

        # Load Qwen3 text encoder (tokenizers already loaded in get_tokenize_strategy)
        logger.info("Loading Qwen3 text encoder...")
        qwen3_text_encoder, _ = anima_utils.load_qwen3_text_encoder(args.qwen3, dtype=weight_dtype, device="cpu")
        qwen3_text_encoder.eval()

        if args.use_ramtorch and not args.cache_text_encoder_outputs:
            qwen3_text_encoder= apply_ramtorch_to_module(qwen3_text_encoder, "qwen3_text_encoder", accelerator.device, weight_dtype)

        # Load VAE
        logger.info("Loading Anima VAE...")
        vae = anima_train_utils.load_qwen_image_vae(args, device="cpu", disable_mmap=True)
        vae.to(weight_dtype)
        vae.eval()

        # Return format: (model_type, text_encoders, vae, unet)
        return "anima", [qwen3_text_encoder], vae, None  # unet loaded lazily

    def load_unet_lazily(self, args, weight_dtype, accelerator, text_encoders) -> tuple[nn.Module, list[nn.Module]]:
        loading_dtype = None if args.fp8_scaled else weight_dtype
        # with RamTorch, load on the CPU so the streamed weights never pass through VRAM first
        loading_device = "cpu" if (self.is_swapping_blocks or args.use_ramtorch) else accelerator.device

        attn_mode = "torch"
        if args.xformers:
            attn_mode = "xformers"
        if args.attn_mode is not None:
            attn_mode = args.attn_mode

        # Load DiT
        logger.info(f"Loading Anima DiT model with attn_mode={attn_mode}, split_attn: {args.split_attn}...")
        model = anima_utils.load_anima_model(
            accelerator.device,
            args.pretrained_model_name_or_path,
            attn_mode,
            args.split_attn,
            loading_device,
            loading_dtype,
            args.fp8_scaled,
            anima38_connector=getattr(args, "anima38_connector", False),
        )

        # Store unsloth preference so that when the base NetworkTrainer calls
        # dit.enable_gradient_checkpointing(cpu_offload=...), we can override to use unsloth.
        # The base trainer only passes cpu_offload, so we store the flag on the model.
        self._use_unsloth_offload_checkpointing = args.unsloth_offload_checkpointing

        if args.use_ramtorch:
            # Only the blocks' attention and MLP Linears (the LoRA targets, most of the DiT's weights) stay in pinned CPU
            # RAM: LyCORIS streams them into its rebuild, so training is unchanged. The small layers (AdaLN modulation,
            # embedders, final layer, llm_adapter) stay on the GPU: RamTorch's own backward would compute (and
            # stochastically round, using the RNG) grads for their frozen weights.
            for block in model.blocks:
                for name in ("self_attn", "cross_attn", "mlp"):
                    setattr(block, name, apply_ramtorch_to_module(getattr(block, name), f"Anima block {name}",
                                                                  accelerator.device, model.dtype))
            logger.info(f"RamTorch applied to the attention/MLP Linears of {len(model.blocks)} Anima blocks")

        # Block swap
        self.is_swapping_blocks = args.blocks_to_swap is not None and args.blocks_to_swap > 0
        if self.is_swapping_blocks:
            logger.info(f"enable block swap: blocks_to_swap={args.blocks_to_swap}")
            model.enable_block_swap(args.blocks_to_swap, accelerator.device)

        return model, text_encoders

    def get_tokenize_strategy(self, args):
        # Load tokenizers from paths (called before load_target_model, so self.qwen3_tokenizer isn't set yet)
        tokenize_strategy = strategy_anima.AnimaTokenizeStrategy(
            qwen3_path=args.qwen3,
            t5_tokenizer_path=args.t5_tokenizer_path,
            qwen3_max_length=args.qwen3_max_token_length,
            t5_max_length=args.t5_max_token_length,
        )
        return tokenize_strategy

    def get_tokenizers(self, tokenize_strategy: strategy_anima.AnimaTokenizeStrategy):
        return [tokenize_strategy.qwen3_tokenizer]

    def get_latents_caching_strategy(self, args):
        return strategy_anima.AnimaLatentsCachingStrategy(
            args.cache_latents_to_disk, args.vae_batch_size, args.skip_cache_check,
            cache_dtype=getattr(args, "cache_latents_dtype", "auto"),
        )

    def get_text_encoding_strategy(self, args):
        return strategy_anima.AnimaTextEncodingStrategy()

    def post_process_network(self, args, accelerator, network, text_encoders, unet):
        pass

    def get_models_for_text_encoding(self, args, accelerator, text_encoders):
        if args.cache_text_encoder_outputs:
            return None  # no text encoders needed for encoding
        return text_encoders

    def get_text_encoder_outputs_caching_strategy(self, args):
        if args.cache_text_encoder_outputs:
            return strategy_anima.AnimaTextEncoderOutputsCachingStrategy(
                args.cache_text_encoder_outputs_to_disk, args.text_encoder_batch_size, args.skip_cache_check, False,
                cache_dtype=getattr(args, "cache_text_encoder_outputs_dtype", "auto"),
            )
        return None

    def cache_text_encoder_outputs_if_needed(
        self, args, accelerator: Accelerator, unet, vae, text_encoders, dataset: train_util.DatasetGroup, weight_dtype
    ):
        self.apply_addift_pair_settings_if_needed(args, dataset)
        self.cache_addift_conditioning_latents_if_needed(args, accelerator, vae, dataset, weight_dtype)

        if args.cache_text_encoder_outputs:
            if not args.lowram:
                # We cannot move DiT to CPU because of block swap, so only move VAE
                logger.info("move vae to cpu to save memory")
                org_vae_device = vae.device
                vae.to("cpu")
                clean_memory_on_device(accelerator.device)

            logger.info("move text encoder to gpu")
            text_encoders[0].to(accelerator.device)

            tokenize_strategy = strategy_base.TokenizeStrategy.get_strategy()
            text_encoding_strategy = strategy_base.TextEncodingStrategy.get_strategy()
            self.cache_ileco_text_encoder_outputs_if_needed(
                args, accelerator, text_encoders, text_encoding_strategy, tokenize_strategy, weight_dtype
            )

            with accelerator.autocast():
                dataset.new_cache_text_encoder_outputs(text_encoders, accelerator)

            # cache sample prompts
            if args.sample_prompts is not None:
                logger.info(f"cache Text Encoder outputs for sample prompts: {args.sample_prompts}")

                prompts = train_util.load_prompts(args.sample_prompts)
                sample_prompts_te_outputs = {}
                rcfg = getattr(self, "_routed_lokr_cfg", None)
                with accelerator.autocast(), torch.no_grad():
                    for prompt_dict in prompts:
                        for idx_p, p in enumerate([prompt_dict.get("prompt", ""), prompt_dict.get("negative_prompt", "")]):
                            # --anima_sample_like_inference: escapes processed as ComfyUI / Forge do; the lookup in
                            # anima_train_utils._sample_image_inference applies the same function
                            p = anima_train_utils.sample_prompt_text(p, args)
                            encode_text = p
                            if idx_p == 0 and rcfg is not None and p:
                                from library import routed_lokr

                                _, encode_text = routed_lokr.parse_caption_trigger(
                                    p, rcfg, path=args.sample_prompts, allow_unmatched=True
                                )
                            if encode_text not in sample_prompts_te_outputs:
                                logger.info(f"  cache TE outputs for: {encode_text}")
                                tokens_and_masks = tokenize_strategy.tokenize(encode_text)
                                sample_prompts_te_outputs[encode_text] = text_encoding_strategy.encode_tokens(
                                    tokenize_strategy, text_encoders, tokens_and_masks
                                )
                            if p not in sample_prompts_te_outputs:
                                sample_prompts_te_outputs[p] = sample_prompts_te_outputs[encode_text]
                self.sample_prompts_te_outputs = sample_prompts_te_outputs

            accelerator.wait_for_everyone()

            # move text encoder back to cpu
            logger.info("move text encoder back to cpu")
            text_encoders[0].to("cpu")

            if not args.lowram:
                logger.info("move vae back to original device")
                vae.to(org_vae_device)

            clean_memory_on_device(accelerator.device)
        else:
            # move text encoder to device for encoding during training/validation
            text_encoders[0].to(accelerator.device)

    def load_addift_pair_settings(self, args):
        if self.addift_pair_settings is not None:
            return self.addift_pair_settings
        if args.addift_pair_settings is None:
            self.addift_pair_settings = {}
            return self.addift_pair_settings

        with open(args.addift_pair_settings, "r", encoding="utf-8") as f:
            data = json.load(f)
        entries = data.get("pairs", data) if isinstance(data, dict) else data

        settings = {}
        if isinstance(entries, dict):
            iterable = entries.items()
        elif isinstance(entries, list):
            iterable = []
            for entry in entries:
                if not isinstance(entry, dict):
                    raise ValueError("ADDifT pair settings list entries must be objects")
                key = entry.get("key", entry.get("stem", entry.get("image", entry.get("filename", None))))
                if key is None:
                    raise ValueError("ADDifT pair settings entry requires key, stem, image, or filename")
                iterable.append((key, entry))
        else:
            raise ValueError("--addift_pair_settings must be an object, a pairs object, or a list")

        for key, entry in iterable:
            if not isinstance(entry, dict):
                raise ValueError(f"ADDifT pair setting for {key} must be an object")
            weight = float(entry.get("weight", 1.0))
            reverse_weight = float(entry.get("reverse_weight", args.reverse_weight))
            if weight <= 0:
                raise ValueError(f"ADDifT pair setting for {key} weight must be greater than 0")
            if reverse_weight <= 0:
                raise ValueError(f"ADDifT pair setting for {key} reverse_weight must be greater than 0")
            settings[os.path.splitext(os.path.basename(str(key)))[0]] = {
                "weight": weight,
                "multiplier": float(entry.get("multiplier", args.addift_multiplier)),
                "reverse_weight": reverse_weight,
                "reverse_multiplier": float(entry.get("reverse_multiplier", args.reverse_multiplier)),
            }

        self.addift_pair_settings = settings
        return self.addift_pair_settings

    def apply_addift_pair_settings_if_needed(self, args, dataset):
        if not args.addift:
            return

        settings = self.load_addift_pair_settings(args)
        for ds in dataset.datasets:
            if not hasattr(ds, "dreambooth_dataset_delegate"):
                continue
            for info in ds.dreambooth_dataset_delegate.image_data.values():
                stem = os.path.splitext(os.path.basename(info.absolute_path))[0]
                pair_setting = settings.get(stem, {})
                info.addift_pair_weight = float(pair_setting.get("weight", 1.0))
                info.addift_pair_multiplier = float(pair_setting.get("multiplier", args.addift_multiplier))
                info.addift_pair_reverse_weight = float(pair_setting.get("reverse_weight", args.reverse_weight))
                info.addift_pair_reverse_multiplier = float(pair_setting.get("reverse_multiplier", args.reverse_multiplier))

                if args.addift_mask_loss:
                    subset = self.get_addift_subset_for_image(ds, info.image_key)
                    mask_data_dir = getattr(subset, "addift_mask_data_dir", None) or args.addift_mask_data_dir
                    alpha_mask_mode = getattr(subset, "addift_alpha_mask", None) or args.addift_alpha_mask
                    if mask_data_dir is not None:
                        mask_path = self.find_addift_mask_path(mask_data_dir, stem)
                        if mask_path is None:
                            raise ValueError(f"ADDifT mask not found for {stem} in {mask_data_dir}")
                        info.addift_mask_path = mask_path
                    elif alpha_mask_mode is not None:
                        info.addift_alpha_mask = alpha_mask_mode
                    else:
                        raise ValueError(f"ADDifT mask directory or alpha mask mode is not configured for {stem}")

    def get_addift_subset_for_image(self, dataset, image_key):
        db_subset = dataset.dreambooth_dataset_delegate.image_to_subset[image_key]
        for subset in getattr(dataset, "controlnet_subsets", []):
            if subset.image_dir == db_subset.image_dir:
                return subset
        return db_subset

    def has_addift_mask_config(self, dataset):
        for ds in dataset.datasets:
            for subset in getattr(ds, "controlnet_subsets", getattr(ds, "subsets", [])):
                if getattr(subset, "addift_mask_data_dir", None) is not None or getattr(subset, "addift_alpha_mask", None) is not None:
                    return True
        return False

    def find_addift_mask_path(self, mask_dir, stem):
        for ext in train_util.IMAGE_EXTENSIONS:
            path = os.path.join(mask_dir, stem + ext)
            if os.path.exists(path):
                return path
        return None

    def cache_addift_conditioning_latents_if_needed(self, args, accelerator, vae, dataset, weight_dtype):
        if not args.addift or not args.addift_cache_conditioning_latents:
            return

        logger.info("cache ADDifT conditioning latents")
        org_vae_device = vae.device
        org_vae_dtype = vae.dtype
        if accelerator.is_main_process:
            vae.to(accelerator.device, dtype=weight_dtype)
            vae.requires_grad_(False)
            vae.eval()

        try:
            for ds in dataset.datasets:
                if not hasattr(ds, "dreambooth_dataset_delegate") or not hasattr(ds, "get_conditioning_image_tensor"):
                    continue

                image_infos = list(ds.dreambooth_dataset_delegate.image_data.values())
                uncached = []
                for info in image_infos:
                    bucket_w, bucket_h = info.bucket_reso
                    cache_path = os.path.splitext(info.cond_img_path)[0] + f"_{bucket_w:04d}x{bucket_h:04d}_addift_anima.npz"
                    info.addift_conditioning_latents_npz = cache_path
                    if not accelerator.is_main_process:
                        continue
                    if args.skip_cache_check and os.path.exists(cache_path):
                        continue
                    if os.path.exists(cache_path):
                        try:
                            data = train_util.load_npz(cache_path)
                            if "latents" in data and "latents_flipped" in data:
                                continue
                        except Exception:
                            pass
                    uncached.append(info)

                if not uncached:
                    continue

                batch_size = args.vae_batch_size or 1
                for i in range(0, len(uncached), batch_size):
                    batch_infos = uncached[i : i + batch_size]
                    images = []
                    flipped_images = []
                    for info in batch_infos:
                        target_size_hw = (info.bucket_reso[1], info.bucket_reso[0])
                        original_size_hw = (info.image_size[1], info.image_size[0])
                        images.append(ds.get_conditioning_image_tensor(info, target_size_hw, original_size_hw, False))
                        flipped_images.append(ds.get_conditioning_image_tensor(info, target_size_hw, original_size_hw, True))

                    image_tensor = torch.stack(images).to(accelerator.device, dtype=weight_dtype)
                    flipped_image_tensor = torch.stack(flipped_images).to(accelerator.device, dtype=weight_dtype)
                    with torch.no_grad(), accelerator.autocast():
                        latents = self.encode_images_to_latents(args, vae, image_tensor).to("cpu")
                        flipped_latents = self.encode_images_to_latents(args, vae, flipped_image_tensor).to("cpu")

                    for info, latent, flipped_latent in zip(batch_infos, latents, flipped_latents):
                        train_util.save_npz(
                            info.addift_conditioning_latents_npz,
                            {"latents": latent, "latents_flipped": flipped_latent},
                            cache_dtype=getattr(args, "cache_latents_dtype", "auto"),
                        )
        finally:
            if accelerator.is_main_process:
                vae.to(org_vae_device, dtype=org_vae_dtype)
                clean_memory_on_device(accelerator.device)
            accelerator.wait_for_everyone()

    def load_ileco_prompt_pairs(self, args):
        if self.ileco_prompt_pairs is not None:
            return self.ileco_prompt_pairs

        if args.ileco_prompt_pairs is None:
            pairs = [
                {
                    "original": args.ileco_original_prompt or "",
                    "target": args.ileco_target_prompt,
                    "weight": 1.0,
                    "multiplier": 1.0,
                }
            ]
        else:
            with open(args.ileco_prompt_pairs, "r", encoding="utf-8") as f:
                data = json.load(f)
            pairs = data.get("pairs", data) if isinstance(data, dict) else data

        if not isinstance(pairs, list) or len(pairs) == 0:
            raise ValueError("--ileco_prompt_pairs must contain at least one prompt pair")

        normalized_pairs = []
        for i, pair in enumerate(pairs):
            if not isinstance(pair, dict):
                raise ValueError(f"iLECO prompt pair #{i} must be an object")
            original = pair.get("original", pair.get("original_prompt", pair.get("source", pair.get("source_prompt", ""))))
            target = pair.get("target", pair.get("target_prompt", None))
            if target is None:
                raise ValueError(f"iLECO prompt pair #{i} does not have target or target_prompt")
            weight = float(pair.get("weight", 1.0))
            if weight <= 0:
                raise ValueError(f"iLECO prompt pair #{i} weight must be greater than 0")
            normalized_pairs.append(
                {
                    "original": str(original or ""),
                    "target": str(target),
                    "weight": weight,
                    "multiplier": float(pair.get("multiplier", 1.0)),
                }
            )

        if args.add_reverse_pairs:
            reverse_pairs = []
            for pair in normalized_pairs:
                reverse_pairs.append(
                    {
                        "original": pair["target"],
                        "target": pair["original"],
                        "weight": args.reverse_weight,
                        "multiplier": args.reverse_multiplier,
                    }
                )
            normalized_pairs.extend(reverse_pairs)

        self.ileco_prompt_pairs = normalized_pairs
        return self.ileco_prompt_pairs

    def cache_ileco_text_encoder_outputs_if_needed(
        self,
        args,
        accelerator,
        text_encoders,
        text_encoding_strategy,
        tokenize_strategy,
        weight_dtype,
    ):
        if not args.ileco or self.ileco_text_encoder_conds is not None:
            return

        models = text_encoders if args.cache_text_encoder_outputs else self.get_models_for_text_encoding(args, accelerator, text_encoders)
        if models is None:
            raise ValueError("Text encoder models are not available for iLECO prompt encoding")

        pairs = self.load_ileco_prompt_pairs(args)
        prompts = []
        for pair in pairs:
            prompts.extend([pair["original"], pair["target"]])
        logger.info(f"cache iLECO Text Encoder outputs: {len(pairs)} prompt pair(s)")

        tokens_and_masks = tokenize_strategy.tokenize(prompts)
        tokens_and_masks = [t.to(accelerator.device) for t in tokens_and_masks]
        with torch.no_grad(), accelerator.autocast():
            encoded = text_encoding_strategy.encode_tokens(tokenize_strategy, models, tokens_and_masks)

        if args.full_fp16:
            encoded = [t.to(weight_dtype) if t is not None and t.dtype.is_floating_point else t for t in encoded]

        self.ileco_text_encoder_conds = []
        for i, pair in enumerate(pairs):
            original_index = i * 2
            target_index = original_index + 1
            self.ileco_text_encoder_conds.append(
                {
                    "original": [t[original_index : original_index + 1].detach() if t is not None else None for t in encoded],
                    "target": [t[target_index : target_index + 1].detach() if t is not None else None for t in encoded],
                    "weight": pair["weight"],
                    "multiplier": pair["multiplier"],
                }
            )

    def repeat_ileco_text_encoder_conds(self, conds, batch_size, device, weight_dtype):
        repeated = []
        for t in conds:
            if t is None:
                repeated.append(None)
                continue
            dtype = weight_dtype if t.dtype.is_floating_point else t.dtype
            t = t.to(device=device, dtype=dtype)
            if t.shape[0] == 1 and batch_size > 1:
                t = t.repeat(batch_size, *([1] * (t.ndim - 1)))
            elif t.shape[0] != batch_size:
                raise ValueError(f"Unexpected iLECO Text Encoder batch size: {t.shape[0]} != {batch_size}")
            repeated.append(t)
        return repeated

    def model_input_dtype(self, weight_dtype: torch.dtype) -> torch.dtype:
        """The noisy latent's and timestep's dtype: fp32 once the DiT runs the fp32 stream. The switch decides, not the option:
        the GoRA / RaLoRA pre-pass runs before prepare_unet_with_accelerator, on a DiT that is still all weight_dtype."""
        return torch.float32 if self._stream_fp32 else weight_dtype

    def apply_limited_sigma_range(self, args, noise_scheduler, latents, noise, sigmas, min_sigma_arg, max_sigma_arg, dtype):
        if min_sigma_arg is None and max_sigma_arg is None:
            return None, None, None

        min_sigma = 0.0 if min_sigma_arg is None else min_sigma_arg
        max_sigma = 1.0 if max_sigma_arg is None else max_sigma_arg
        sigmas = min_sigma + sigmas * (max_sigma - min_sigma)
        timesteps = sigmas.flatten() * noise_scheduler.config.num_train_timesteps

        if args.ip_noise_gamma:
            xi = torch.randn_like(latents, device=latents.device, dtype=dtype)
            if args.ip_noise_gamma_random_strength:
                ip_noise_gamma = torch.rand(1, device=latents.device, dtype=dtype) * args.ip_noise_gamma
            else:
                ip_noise_gamma = args.ip_noise_gamma
            noisy_model_input = (1.0 - sigmas) * latents + sigmas * (noise + ip_noise_gamma * xi)
        else:
            noisy_model_input = (1.0 - sigmas) * latents + sigmas * noise

        return noisy_model_input.to(dtype), timesteps.to(dtype), sigmas

    def get_ileco_noise_pred_and_target(
        self,
        args,
        accelerator,
        noise_scheduler,
        latents,
        unet,
        network,
        weight_dtype,
        is_train=True,
    ):
        # iLECO is a teacher-distillation path: the training target is the teacher's
        # velocity, so there is no analytic clean x0 for the HF token term — skip it.
        self._hf_noisy_latents = None
        # Same for the multiscale x0-prediction anchor loss (no analytic clean x0).
        self._anchor_noisy_latents = None
        # iLECO has no analytic clean x0, so it cannot form the adv prediction either.
        self._adv_noisy_latents = None
        anima: anima_models.Anima = unet

        if self.ileco_text_encoder_conds is None:
            raise ValueError("iLECO Text Encoder outputs are not cached")
        if network is None or not hasattr(network, "set_multiplier"):
            raise ValueError("iLECO training requires a network with set_multiplier() support")

        if latents.ndim == 5:
            latents = latents.squeeze(2)
        noise = torch.randn_like(latents)
        noise = maybe_apply_antithetic_noise_pairing(args, noise)
        input_dtype = self.model_input_dtype(weight_dtype)
        noisy_model_input, timesteps, sigmas = flux_train_utils.get_noisy_model_input_and_timesteps(
            args, noise_scheduler, latents, noise, accelerator.device, input_dtype
        )
        ranged_noisy_model_input, ranged_timesteps, ranged_sigmas = self.apply_limited_sigma_range(
            args,
            noise_scheduler,
            latents,
            noise,
            sigmas,
            args.ileco_min_sigma,
            args.ileco_max_sigma,
            input_dtype,
        )
        if ranged_noisy_model_input is not None:
            noisy_model_input = ranged_noisy_model_input
            timesteps = ranged_timesteps
            sigmas = ranged_sigmas
        timesteps = timesteps / 1000.0

        if args.gradient_checkpointing:
            noisy_model_input.requires_grad_(True)

        bs = latents.shape[0]
        h_latent = latents.shape[-2]
        w_latent = latents.shape[-1]
        padding_mask = self.get_padding_mask(bs, h_latent, w_latent, weight_dtype, accelerator.device)
        noisy_model_input = noisy_model_input.unsqueeze(2)

        pair_index = torch.randint(len(self.ileco_text_encoder_conds), (1,)).item()
        pair_conds = self.ileco_text_encoder_conds[pair_index]
        original_conds = self.repeat_ileco_text_encoder_conds(
            pair_conds["original"], bs, accelerator.device, weight_dtype
        )
        target_conds = self.repeat_ileco_text_encoder_conds(pair_conds["target"], bs, accelerator.device, weight_dtype)
        original_prompt_embeds, original_attn_mask, original_t5_input_ids, original_t5_attn_mask = original_conds[:4]
        target_prompt_embeds, target_attn_mask, target_t5_input_ids, target_t5_attn_mask = target_conds[:4]

        old_multiplier = getattr(network, "multiplier", 1.0)
        try:
            network.set_multiplier(0.0)
            with torch.no_grad(), accelerator.autocast():
                target = anima(
                    noisy_model_input,
                    timesteps,
                    target_prompt_embeds,
                    padding_mask=padding_mask,
                    target_input_ids=target_t5_input_ids,
                    target_attention_mask=target_t5_attn_mask,
                    source_attention_mask=target_attn_mask,
                )

            network.set_multiplier(pair_conds["multiplier"])
            with torch.set_grad_enabled(is_train), accelerator.autocast():
                model_pred = anima(
                    noisy_model_input,
                    timesteps,
                    original_prompt_embeds,
                    padding_mask=padding_mask,
                    target_input_ids=original_t5_input_ids,
                    target_attention_mask=original_t5_attn_mask,
                    source_attention_mask=original_attn_mask,
                )
        finally:
            network.set_multiplier(old_multiplier)

        model_pred = model_pred.squeeze(2)
        target = target.detach().squeeze(2)

        weighting = anima_train_utils.compute_loss_weighting_for_anima(weighting_scheme=args.weighting_scheme, sigmas=sigmas)
        weighting = weighting * args.ileco_loss_weight * pair_conds["weight"]

        return model_pred, target, timesteps, weighting, noise

    def get_addift_noise_pred_and_target(
        self,
        args,
        accelerator,
        noise_scheduler,
        latents,
        batch,
        text_encoder_conds,
        unet,
        network,
        weight_dtype,
        is_train=True,
    ):
        # ADDifT is a teacher-distillation path: the student regresses the teacher's
        # velocity (x0_hat converges to a sigma-dependent blend), so there is no analytic
        # clean x0 for the HF token term — skip it.
        self._hf_noisy_latents = None
        # Same for the multiscale x0-prediction anchor loss (no analytic clean x0).
        self._anchor_noisy_latents = None
        self._adv_noisy_latents = None
        anima: anima_models.Anima = unet

        if network is None or not hasattr(network, "set_multiplier"):
            raise ValueError("ADDifT training requires a network with set_multiplier() support")
        if "addift_conditioning_latents" not in batch or batch["addift_conditioning_latents"] is None:
            raise ValueError("ADDifT training requires paired conditioning latents. Use a dataset with conditioning_data_dir.")

        if latents.ndim == 5:
            latents = latents.squeeze(2)
        target_latents = latents
        conditioning_latents = batch["addift_conditioning_latents"].to(accelerator.device, dtype=latents.dtype)
        if conditioning_latents.ndim == 5:
            conditioning_latents = conditioning_latents.squeeze(2)
        if conditioning_latents.shape != target_latents.shape:
            raise ValueError(f"ADDifT conditioning latent shape mismatch: {conditioning_latents.shape} != {target_latents.shape}")

        is_reverse_pair = args.add_reverse_pairs and torch.randint(2, (1,)).item() == 1
        pair_weights = batch.get("addift_pair_weights", None)
        pair_multipliers = batch.get("addift_pair_multipliers", None)
        pair_reverse_weights = batch.get("addift_pair_reverse_weights", None)
        pair_reverse_multipliers = batch.get("addift_pair_reverse_multipliers", None)
        if is_reverse_pair:
            source_latents = target_latents
            teacher_latents = conditioning_latents
            if pair_reverse_multipliers is not None:
                pair_reverse_multipliers = pair_reverse_multipliers.to(accelerator.device)
                student_multiplier = pair_reverse_multipliers.mean().item()
            else:
                student_multiplier = args.reverse_multiplier
            if pair_reverse_weights is not None:
                addift_pair_weight = pair_reverse_weights.to(accelerator.device, dtype=weight_dtype).view(-1, 1, 1, 1)
            else:
                addift_pair_weight = args.reverse_weight
        else:
            source_latents = conditioning_latents
            teacher_latents = target_latents
            if pair_multipliers is not None:
                pair_multipliers = pair_multipliers.to(accelerator.device)
                student_multiplier = pair_multipliers.mean().item()
            else:
                student_multiplier = args.addift_multiplier
            if pair_weights is not None:
                addift_pair_weight = pair_weights.to(accelerator.device, dtype=weight_dtype).view(-1, 1, 1, 1)
            else:
                addift_pair_weight = 1.0

        noise = torch.randn_like(source_latents)
        noise = maybe_apply_antithetic_noise_pairing(args, noise)
        input_dtype = self.model_input_dtype(weight_dtype)
        noisy_model_input, timesteps, sigmas = flux_train_utils.get_noisy_model_input_and_timesteps(
            args, noise_scheduler, source_latents, noise, accelerator.device, input_dtype
        )
        ranged_noisy_model_input, ranged_timesteps, ranged_sigmas = self.apply_limited_sigma_range(
            args,
            noise_scheduler,
            source_latents,
            noise,
            sigmas,
            args.addift_min_sigma,
            args.addift_max_sigma,
            input_dtype,
        )
        if ranged_noisy_model_input is not None:
            noisy_model_input = ranged_noisy_model_input
            timesteps = ranged_timesteps
            sigmas = ranged_sigmas
        target_noisy_model_input = ((1.0 - sigmas) * teacher_latents + sigmas * noise).to(input_dtype)
        timesteps = timesteps / 1000.0

        addift_mask = None
        if args.addift_mask_loss:
            addift_mask = batch.get("addift_masks", None)
            if addift_mask is None:
                raise ValueError("ADDifT mask loss requires addift_masks in batch")
            addift_mask = addift_mask.to(accelerator.device, dtype=weight_dtype)
            addift_mask = torch.nn.functional.interpolate(addift_mask, size=latents.shape[-2:], mode="area")

        if args.gradient_checkpointing:
            noisy_model_input.requires_grad_(True)

        prompt_embeds, attn_mask, t5_input_ids, t5_attn_mask = text_encoder_conds[:4]
        prompt_embeds = prompt_embeds.to(accelerator.device, dtype=weight_dtype)
        attn_mask = attn_mask.to(accelerator.device)
        t5_input_ids = t5_input_ids.to(accelerator.device, dtype=torch.long)
        t5_attn_mask = t5_attn_mask.to(accelerator.device)

        bs = latents.shape[0]
        h_latent = latents.shape[-2]
        w_latent = latents.shape[-1]
        padding_mask = self.get_padding_mask(bs, h_latent, w_latent, weight_dtype, accelerator.device)
        noisy_model_input = noisy_model_input.unsqueeze(2)
        target_noisy_model_input = target_noisy_model_input.unsqueeze(2)

        old_multiplier = getattr(network, "multiplier", 1.0)
        try:
            network.set_multiplier(0.0)
            with torch.no_grad(), accelerator.autocast():
                target = anima(
                    target_noisy_model_input,
                    timesteps,
                    prompt_embeds,
                    padding_mask=padding_mask,
                    target_input_ids=t5_input_ids,
                    target_attention_mask=t5_attn_mask,
                    source_attention_mask=attn_mask,
                )

            network.set_multiplier(student_multiplier)
            with torch.set_grad_enabled(is_train), accelerator.autocast():
                model_pred = anima(
                    noisy_model_input,
                    timesteps,
                    prompt_embeds,
                    padding_mask=padding_mask,
                    target_input_ids=t5_input_ids,
                    target_attention_mask=t5_attn_mask,
                    source_attention_mask=attn_mask,
                )
        finally:
            network.set_multiplier(old_multiplier)

        model_pred = model_pred.squeeze(2)
        target = target.detach().squeeze(2)

        weighting = anima_train_utils.compute_loss_weighting_for_anima(weighting_scheme=args.weighting_scheme, sigmas=sigmas)
        weighting = weighting * args.addift_loss_weight * addift_pair_weight
        if addift_mask is not None:
            weighting = weighting * addift_mask

        return model_pred, target, timesteps, weighting, noise

    def after_network_loaded(self, args, accelerator, network, text_encoders, unet):
        """--anima_block_compile: torch.compile every Block's _forward with the (applied, loaded) network inside the graphs;
        the token bands come from the training buckets (library/anima_block_compile.py)."""
        # --anima_ckpt_nograd_merged with a trained llm_adapter / text encoder / t_embedder: one line, not an error (the
        # network is applied by now, so LyCORIS's llm_adapter and t_embedder modules are visible)
        if anima_models.CKPT_NOGRAD_MERGED:
            text_grad = ckpt_reuse_text_grad_warning(network, self.is_train_text_encoder(args))
            if text_grad:
                logger.warning(text_grad)
        if not getattr(args, "anima_block_compile", False):
            return
        anima = accelerator.unwrap_model(unet)
        patch = anima_patch_spatial(anima)
        counts = []
        if self._train_dataset_group is not None:
            counts = anima_block_compile.token_counts_from_dataset_group(self._train_dataset_group, patch)
        if not counts:
            logger.warning("--anima_block_compile: no bucket resolutions known; every token count compiles its own graph")
        bands = anima_block_compile.plan_bands(counts, args.anima_block_compile_dynamic,
                                              widen=float(args.anima_block_compile_band_widen))
        skip = self._lycoris_fixes.mixed_block_compile_chunk if getattr(self, "_lycoris_fix_on", False) else None
        # the per-module caches the fixed paths fill on the first forward (a .item() each for LoKr) must be warm before
        # the first trace: traced cold, the first call breaks the graph and dynamo keeps those fragments
        primed = self._lycoris_fixes.prime_module_caches(network) if getattr(self, "_lycoris_fix_on", False) else 0
        if getattr(self, "_lycoris_fix_on", False):
            # the LoHa / ABBA path rule reads the row count: inside a graph a fixed choice at the largest token count
            self._lycoris_fixes.plan_block_compile_rows(network, anima, max((hi for _, hi in bands), default=0))
        if getattr(anima, "split_attn", False):
            logger.warning("--anima_block_compile with --split_attn: the per-row slice by the seqlens tensor is a graph break"
                           " inside every attention call (the Blocks still run, in pieces); attn_mode torch without"
                           " split_attn compiles whole")
        rcfg = getattr(self, "_routed_lokr_cfg", None)
        rcounts = getattr(self, "_routed_group_counts", None)
        effective_recompile_limit = int(args.anima_block_compile_recompile_limit)
        _routed_compile_msg = None
        _routed_compile_warn = False
        if rcfg is not None and rcounts and (getattr(rcfg, "group_steps", False) or getattr(rcfg, "async_accum", False)):
            from library import routed_async_accum, routed_group_steps

            if getattr(rcfg, "async_accum", False) or routed_async_accum.has_shared_freeze(rcfg):
                variants = routed_async_accum.compile_variants(rcounts, rcfg)
                mode_tag = "routed_async_accum" if getattr(rcfg, "async_accum", False) else "routed_group_steps+freeze"
                graphs = 2 * variants * (3 if args.gradient_checkpointing else 1) * max(1, len(bands or ()))
                if graphs > effective_recompile_limit:
                    logger.info(
                        f"{mode_tag}: auto-raising block-compile recompile_limit from {effective_recompile_limit} to"
                        f" {graphs} to cover Phase 1 + Phase 2 frozen-shared route variants / 1단계+2단계 라우트"
                        f" 그래프를 수용하도록 recompile_limit 을 {effective_recompile_limit} -> {graphs} 로 상향합니다"
                    )
                    effective_recompile_limit = graphs
                _routed_compile_msg = (
                    f"{mode_tag}: {variants} route variants x {max(1, len(bands or ()))} bands -> up to {graphs} graphs"
                    f" per Block (recompile_limit {effective_recompile_limit}) / 라우트 변형 {variants}개 x 밴드"
                    f" {max(1, len(bands or ()))}개 -> 블록당 최대 {graphs}개 그래프(recompile_limit {effective_recompile_limit})"
                )
            else:
                # graphs per Block: 2 (Block 0's bf16 input vs the fp32 residual) x route variants x checkpointing regimes
                # x bands (the --anima_block_compile_recompile_limit help)
                variants = routed_group_steps.compile_variants(rcounts, rcfg)
                graphs = 2 * variants * (3 if args.gradient_checkpointing else 1) * max(1, len(bands or ()))
                _routed_compile_msg = (
                    f"routed_group_steps: {variants} route variants x {max(1, len(bands or ()))} bands -> up to {graphs} graphs"
                    f" per Block (recompile_limit {effective_recompile_limit}) / 라우트 변형 {variants}개 x 밴드"
                    f" {max(1, len(bands or ()))}개 -> 블록당 최대 {graphs}개 그래프(recompile_limit {effective_recompile_limit})"
                )
                _routed_compile_warn = graphs > effective_recompile_limit

        state = anima_block_compile.compile_blocks(
            anima,
            bands=bands,
            backend=args.anima_block_compile_backend,
            mode=args.anima_block_compile_mode,
            dynamic=args.anima_block_compile_dynamic,
            recompile_limit=effective_recompile_limit,
            soft_marks=True if getattr(args, "anima_block_compile_soft_marks", False) else None,
            skip_call=skip,
            stream_fp32=bool(getattr(args, "anima_stream_fp32", False)),
            skip_budgets=[budget for _, budget in parse_ckpt_skip_budget_table(
                getattr(args, "anima_ckpt_skip_budget_by_tokens", None) if args.gradient_checkpointing else None)],
        )
        anima_block_compile.apply_activation_memory_budget(float(args.anima_activation_memory_budget),
                                                           bool(args.gradient_checkpointing))
        if _routed_compile_msg is not None:
            if _routed_compile_warn:
                logger.warning(_routed_compile_msg + "; past the limit dynamo runs the Blocks eager: raise"
                               " --anima_block_compile_recompile_limit / 한도를 넘으면 블록이 eager 로 돕니다")
            else:
                logger.info(_routed_compile_msg)
        accelerator.print(
            f"block compile: {len(anima.blocks)} Blocks compiled per call (backend {args.anima_block_compile_backend},"
            f" mode {args.anima_block_compile_mode or 'default'}, {args.anima_block_compile_dynamic} bands"
            f" {state.bands or 'static'}, token counts {counts}, {primed} LyCORIS module caches primed); the first steps of"
            " every expert choice / checkpointing regime compile (minutes on Windows), later runs reuse the inductor cache."
            " Sample images and validation run eager; a mixed-timestep TSM chunk (batch > 1 rows with different"
            " timesteps) runs eager."
        )

    # --anima_tier_timing (library/tier_timing.py): one span per micro-step, keyed by the tier of its tokens per sample
    def _probe_micro_step_start(self, args, accelerator, sub_batch, unet):
        """ANIMA_CKPT_SKIP_PROBE=1: measure the complete forward/loss/backward micro-step, in seconds/bytes."""
        self._ckpt_skip_probe_span = None
        if accelerator.device.type == "cuda":
            model = accelerator.unwrap_model(unet)
            tokens = tier_timing.sample_tokens(sub_batch, anima_patch_spatial(model)) * micro_batch.batch_rows(sub_batch)
            k = checkpoint_skip_for_tokens(args, tokens, self.is_swapping_blocks, model.num_blocks)
            torch.cuda.synchronize(accelerator.device)
            torch.cuda.reset_peak_memory_stats(accelerator.device)
            self._ckpt_skip_probe_span = (time.perf_counter(), tokens, k, getattr(args, "output_dir", None) or ".")
        AnimaNetworkTrainer.on_micro_step_start(self, args, accelerator, sub_batch, unet)

    def _probe_micro_step_end(self, args, accelerator):
        AnimaNetworkTrainer.on_micro_step_end(self, args, accelerator)
        span = self._ckpt_skip_probe_span
        self._ckpt_skip_probe_span = None
        if span is None:
            return
        started, tokens, k, output_dir = span
        torch.cuda.synchronize(accelerator.device)
        elapsed = time.perf_counter() - started
        if self._ckpt_last_k is not None:  # what the forward ran with (--anima_ckpt_skip_keep_free_gib lowers the table's)
            k = self._ckpt_last_k
        record = dict(tokens=tokens, k=k, max_allocated=torch.cuda.max_memory_allocated(accelerator.device),
                      reserved=torch.cuda.memory_reserved(accelerator.device), time=elapsed)
        if self._ckpt_auto is not None:  # --anima_ckpt_skip_keep_free_gib: what its choice is made from
            record.update(table_k=span[2], allocated=torch.cuda.memory_allocated(accelerator.device),
                          device_free=torch.cuda.mem_get_info(accelerator.device)[0], flushes=self._ckpt_auto.flushes)
        os.makedirs(output_dir, exist_ok=True)
        path = os.path.join(output_dir, f"anima_ckpt_skip_probe.rank{accelerator.process_index}.jsonl")
        with open(path, "a", encoding="utf-8") as stream:
            stream.write(json.dumps(record) + "\n")

    def on_micro_step_start(self, args, accelerator, sub_batch, unet):
        self._ckpt_auto_open, self._ckpt_auto_pending = True, None  # --anima_ckpt_skip_keep_free_gib: a micro-step begins
        if not getattr(args, "anima_tier_timing", False):
            return
        if self._tier_timer is None:
            self._tier_timer = tier_timing.TierTimer(getattr(accelerator.device, "type", "cpu"))
        self._tier_timer.start(tier_timing.sample_tokens(sub_batch, anima_patch_spatial(accelerator.unwrap_model(unet))))

    def on_micro_step_end(self, args, accelerator):
        if self._tier_timer is not None:
            self._tier_timer.stop()
        pending, self._ckpt_auto_pending, self._ckpt_auto_open = self._ckpt_auto_pending, None, False
        if pending:  # forward and backward are done: the allocator's peak since _auto_skip_for_micro_step reset it
            tokens, k, allocated, reserved = pending
            device = accelerator.device
            self._ckpt_auto.observe(tokens, k, int(torch.cuda.max_memory_allocated(device)), allocated, reserved,
                                    int(torch.cuda.memory_reserved(device)))

    CKPT_AUTO_LOGGED_CHANGES = 12

    @staticmethod
    def _ckpt_auto_memory(device) -> tuple[int, int, int]:
        """(bytes this process has reserved, bytes the card has free for it, bytes this process has allocated). Free is of
        the whole card, every process; under --cuda_memory_fraction no more than the cap leaves."""
        reserved = int(torch.cuda.memory_reserved(device))
        free = int(torch.cuda.mem_get_info(device)[0])
        cap = cuda_memory.cap_bytes(device)
        if cap:
            free = min(free, max(0, cap - reserved))
        return reserved, free, int(torch.cuda.memory_allocated(device))

    def _auto_skip_for_micro_step(self, args, accelerator, model, tokens: int) -> Optional[int]:
        """--anima_ckpt_skip_keep_free_gib: this micro-step's skip count from the VRAM left (library/ckpt_skip_auto.py),
        None when the option does not apply. Starts the peak measurement on_micro_step_end reads. A training forward
        outside a micro-step of the loop (the GoRA / RaLoRA gradient pre-computation) keeps the table: nothing would
        measure it."""
        keep_free = getattr(args, "anima_ckpt_skip_keep_free_gib", None)
        if not keep_free or self.is_swapping_blocks or not self._ckpt_auto_open:
            return None
        device = accelerator.device
        if device.type != "cuda":
            return None
        gib = ckpt_skip_auto.GIB
        controller = self._ckpt_auto
        if controller is None:
            controller = self._ckpt_auto = ckpt_skip_auto.SkipController(int(keep_free * gib))
            if os.environ.get("TSM_LOKR_MEMLOG"):
                logger.warning("--anima_ckpt_skip_keep_free_gib resets the CUDA peak counters every micro-step: the max_*"
                               " values of TSM_LOKR_MEMLOG rows are peaks since the micro-step began, not since the last row")
        cap = checkpoint_skip_for_tokens(args, tokens, False, model.num_blocks)
        reserved, free, allocated = self._ckpt_auto_memory(device)
        if controller.should_flush(free):
            torch.cuda.empty_cache()
            controller.flushed()
            was = free
            reserved, free, allocated = self._ckpt_auto_memory(device)
            logger.warning(f"--anima_ckpt_skip_keep_free_gib: the card had {was / gib:.2f} GiB free, the CUDA cache was"
                           f" released ({free / gib:.2f} GiB free now, flush {controller.flushes}, the next one not before"
                           f" {controller.flush_wait} micro-steps); the skip counts follow"
                           " / GPU 여유가 줄어 캐시를 비웠습니다. 건너뛸 블록 수를 다시 맞춥니다")
        k = controller.choose(tokens, cap, reserved, free, allocated)
        cuda_memory.reset_peaks(device)
        self._ckpt_auto_pending = (tokens, k, allocated, reserved) if self._ckpt_auto_pending is None else False
        if self._ckpt_auto_last.get(tokens) != k:
            self._ckpt_auto_last[tokens] = k
            changes = self._ckpt_auto_changes[tokens] = self._ckpt_auto_changes.get(tokens, 0) + 1
            if changes <= self.CKPT_AUTO_LOGGED_CHANGES:  # the walk-up and a few more: a count that alternates between
                # two neighbours (the first micro-step of an accumulation window has no gradients yet) is not a line each
                last = "; later changes of this token count only in the epoch summary" \
                    if changes == self.CKPT_AUTO_LOGGED_CHANGES else ""
                logger.info(f"checkpoint skip by free VRAM: {tokens} tokens -> last {k} Blocks kept (table {cap}); reserved"
                            f" {reserved / gib:.2f} GiB, card free {free / gib:.2f} GiB, keep {keep_free:g} GiB{last}")
        return k

    def on_optimizer_step_end(self, args, accelerator, global_step: int, is_tracking: bool):
        if anima_models.CKPT_NOGRAD_MERGED:
            # --anima_ckpt_nograd_merged: the adapter just changed (optimizer.step, or step_func which has no step hook,
            # then weight noise / max-norm scaling): the cached merged weights are rebuilt at their next use
            ckpt_merged_invalidate()
        timer = self._tier_timer
        if timer is None or global_step % max(1, int(getattr(args, "anima_tier_timing_every", 50) or 50)):
            return
        stats = timer.report()  # the finished spans of the window (CUDA: event pairs already completed, no sync)
        timer.publish(self.run_controller, stats, model="anima", scope="window", step=global_step)
        if is_tracking:
            accelerator.log(timer.scalars(stats), step=global_step)
        else:
            logger.info(timer.format_line(stats, what=f"step {global_step}"))

    def on_epoch_end(self, args, accelerator, epoch: int, global_step: int):
        if anima_models.CKPT_NOGRAD_MERGED and not self._ckpt_merged_logged:
            self._ckpt_merged_logged = True  # once, after an epoch has touched every tier: what the cache holds
            held = ckpt_merged_bytes(accelerator.unwrap_model(self._ckpt_merged_unet)) if self._ckpt_merged_unet else 0
            logger.info(f"--anima_ckpt_nograd_merged: {held / 2**30:.2f} GiB of cached merged LoKr weights")
        if self._ckpt_auto is not None and self._ckpt_auto_last:
            chosen = ", ".join(f"{tokens}:{k}" for tokens, k in sorted(self._ckpt_auto_last.items()))
            logger.info(f"checkpoint skip by free VRAM, epoch {epoch + 1}: tokens:kept Blocks {chosen}; cache flushes"
                        f" {self._ckpt_auto.flushes}")
        if self._tier_timer is not None:
            stats = self._tier_timer.epoch_report()
            self._tier_timer.publish(self.run_controller, stats, model="anima", scope="epoch", step=global_step)
            logger.info(self._tier_timer.format_line(stats, what=f"epoch {epoch + 1}"))

    def sample_images(self, accelerator, args, epoch, global_step, device, vae, tokenizer, text_encoder, unet):
        text_encoders = text_encoder if isinstance(text_encoder, list) else [text_encoder]  # compatibility
        te = self.get_models_for_text_encoding(args, accelerator, text_encoders)
        qwen3_te = te[0] if te is not None else None

        text_encoding_strategy = strategy_base.TextEncodingStrategy.get_strategy()
        tokenize_strategy = strategy_base.TokenizeStrategy.get_strategy()
        on_prompt_start = on_prompt_end = None
        if getattr(self, "_lycoris_fix_on", False) and getattr(self, "_lycoris_fix_algo", "") == "routed-lokr":
            from library import routed_lokr

            rcfg = getattr(self, "_routed_lokr_cfg", None) or routed_lokr.ACTIVE_CONFIG
            net_unwrapped = accelerator.unwrap_model(self.network) if getattr(self, "network", None) is not None else None
            if rcfg is not None and net_unwrapped is not None:
                saved_prompts: dict = {}

                def _routed_prompt_start(prompt_dict, _acc):
                    raw_p = prompt_dict.get("prompt", "")
                    expert_id, stripped_p = routed_lokr.parse_caption_trigger(
                        raw_p, rcfg, path="sample_prompts", allow_unmatched=True
                    )
                    if rcfg.is_frozen_expert(expert_id):
                        # routed_parent: check_routed_lokr_args refuses these at start; a prompt that still gets here
                        # renders the frozen shared branch only instead of stopping the run
                        logger.warning(f"routed-lokr append: sample prompt uses parent trigger"
                                       f" {rcfg.triggers[expert_id]!r} (not loaded); rendering the shared branch only")
                        expert_id = -1
                    self._lycoris_fixes.set_route_experts(net_unwrapped, [expert_id])
                    if rcfg.strip_trigger and stripped_p != raw_p:
                        saved_prompts[id(prompt_dict)] = raw_p
                        prompt_dict["prompt"] = stripped_p

                def _routed_prompt_end(prompt_dict):
                    orig_p = saved_prompts.pop(id(prompt_dict), None)
                    if orig_p is not None:
                        prompt_dict["prompt"] = orig_p
                    self._lycoris_fixes.clear_route_experts(net_unwrapped)

                on_prompt_start, on_prompt_end = _routed_prompt_start, _routed_prompt_end

        with anima_block_compile.pause():  # --anima_block_compile: sampling runs the eager Blocks (no extra graphs)
            anima_train_utils.sample_images(
                accelerator,
                args,
                epoch,
                global_step,
                unet,
                vae,
                qwen3_te,
                tokenize_strategy,
                text_encoding_strategy,
                self.sample_prompts_te_outputs,
                on_prompt_start=on_prompt_start,
                on_prompt_end=on_prompt_end,
            )
        self.after_sample_images()

    def after_sample_images(self) -> None:
        """The end of every sample round, whichever sampler ran it: sample_images above and the override that does not
        call it (library/anima38/trainer.py Anima38TrainerMixin.sample_images) both end here."""
        if anima_models.CKPT_NOGRAD_MERGED:
            # sampling never reads the checkpoint cache (it has its own, lycoris_fast.cached_lokr_weights, which parks the
            # base weights in RAM and brings them back as new tensors): rebuild at the next training step
            ckpt_merged_invalidate()

    def _lycoris_fix_sampler_timestep_scale(self):
        # LyCORIS fixed paths: the sampler calls dit(x, sigma, ...) with sigma in [0, 1]; training masks use sigma*1000
        return 1000.0

    def get_noise_scheduler(self, args: argparse.Namespace, device: torch.device) -> Any:
        noise_scheduler = sd3_train_utils.FlowMatchEulerDiscreteScheduler(num_train_timesteps=1000, shift=args.discrete_flow_shift)
        return noise_scheduler

    def encode_images_to_latents(self, args, vae, images):
        vae: qwen_image_autoencoder_kl.AutoencoderKLQwenImage
        return vae.encode_pixels_to_latents(images)  # Keep 4D for input/output

    def shift_scale_latents(self, args, latents):
        # Latents already normalized by vae.encode with scale
        return latents

    def get_extra_dit_kwargs(self, args, accelerator, text_encoder_conds, weight_dtype) -> dict:
        """Extra keyword arguments for the DiT call in get_noise_pred_and_target (Anima-3.8B: Qwen3.5 features)."""
        return {}

    def split_batch_for_backward(self, args, accelerator, batch, unet) -> list:
        """--anima_micro_batch_max_tokens (library/micro_batch.py): a batch whose rows x DiT tokens per sample exceed the
        budget runs as even chunks of rows that fit, each its own forward + backward weighted by rows / batch rows: the
        gradient of the batch mean for the per-sample loss (options that couple the rows of one forward are refused or
        warned about by validate_micro_batch_args). The token count comes from the cached latents or, without them,
        from the pixel size. Announced once per distinct per-sample token count. 0 = off. A --step_rows StepPack: each
        of its bucket batches is chunked the same way, the weights are rows / the pack's rows."""
        if isinstance(batch, micro_batch.StepPack):
            return [(chunk, rows / batch.rows) for sb in batch.sub_batches
                    for chunk, rows in self._token_budget_chunks(args, accelerator, sb, unet)]
        chunks = self._token_budget_chunks(args, accelerator, batch, unet)
        if len(chunks) == 1:
            return [(batch, 1.0)]
        total = sum(rows for _, rows in chunks)
        return [(chunk, rows / total) for chunk, rows in chunks]

    def _token_budget_chunks(self, args, accelerator, batch, unet) -> list:
        """[(chunk, rows)] of one collate_fn batch under --anima_micro_batch_max_tokens: even row chunks whose rows x DiT
        tokens per sample fit the budget; [(batch, its rows)] when it fits, has one row or the budget is off."""
        budget = int(getattr(args, "anima_micro_batch_max_tokens", 0) or 0)
        if budget <= 0 or not isinstance(batch, dict):
            return [(batch, micro_batch.batch_rows(batch))]
        latents, images = batch.get("latents"), batch.get("images")
        src = latents if isinstance(latents, torch.Tensor) else images  # latents not cached: the pixels (VAE in process_batch)
        if not isinstance(src, torch.Tensor) or src.ndim < 3 or int(src.shape[0]) <= 1:
            return [(batch, micro_batch.batch_rows(batch))]
        n = int(src.shape[0])
        patch = anima_patch_spatial(accelerator.unwrap_model(unet))
        if src is latents:
            per_sample = tokens_of_latents(latents, patch)
        else:
            per_sample = tokens_of_grid(int(src.shape[-2]) // VAE_SPATIAL_DOWNSCALE, int(src.shape[-1]) // VAE_SPATIAL_DOWNSCALE, patch)
        sizes = micro_batch.chunk_sizes(n, max(1, budget // max(1, per_sample)))
        if len(sizes) == 1:
            return [(batch, n)]
        if not self._micro_batch_logged:  # one INFO line for the first chunked batch; every bucket has its own token
            logger.info(f"micro-batching on: a batch of {n} x {per_sample} DiT tokens exceeds --anima_micro_batch_max_tokens"
                        f" {budget} -> {len(sizes)} chunks of {sizes} rows, each its own forward + backward (same gradient)."
                        f" Further batches are chunked the same way by their rows x tokens per sample (DEBUG log only)")
        elif per_sample not in self._micro_batch_logged:  # count, so a line per bucket would break the progress bar
            logger.debug(f"micro-batching: {n} x {per_sample} DiT tokens -> {len(sizes)} chunks of {sizes} rows")
        self._micro_batch_logged.add(per_sample)
        return list(zip(micro_batch.split_batch(batch, sizes), sizes))

    def get_noise_pred_and_target(
        self,
        args,
        accelerator,
        noise_scheduler,
        latents,
        batch,
        text_encoder_conds,
        text_encoder_masks,
        unet,
        network,
        weight_dtype,
        train_unet,
        fixed_timesteps=None,
        is_train=True,
    ):
        anima: anima_models.Anima = unet
        if self._ckpt_merged_unet is None and anima_models.CKPT_NOGRAD_MERGED:
            self._ckpt_merged_unet = unet
        if is_train and args.gradient_checkpointing and ckpt_skip_switching(args):
            m = accelerator.unwrap_model(anima)
            tokens = micro_step_tokens(latents, anima_patch_spatial(m))
            auto = self._auto_skip_for_micro_step(args, accelerator, m, tokens)
            k = apply_checkpointing_for_tokens(m, args, tokens, self._use_unsloth_offload_checkpointing,
                                              self.is_swapping_blocks, skip=auto)
            self._ckpt_last_k = k
            if auto is None and k not in self._ckpt_skips_logged:
                self._ckpt_skips_logged.add(k)
                table = _checkpoint_skip_table(args, m.num_blocks)
                limit = next((limit for limit, _ in table if tokens <= limit), None)
                band = f"≤{limit}" if limit is not None else f">{table[-1][0]}" if table else "all"
                logger.info("checkpointed %s/%s (last %s kept) for %s tokens (this micro-step: %s)",
                            m.num_blocks - k, m.num_blocks, k, band, tokens)
        if is_train and args.gradient_checkpointing and getattr(args, "anima_ckpt_skip_budget_by_tokens", None):
            # from the tokens of every micro-step, not from a change of the skip count: two tiers may share one k
            m = accelerator.unwrap_model(anima)
            tokens = micro_step_tokens(latents, anima_patch_spatial(m))
            budget = checkpoint_skip_budget_for_tokens(args, tokens)
            anima_block_compile.set_skip_budget(m, budget)
            if budget not in self._ckpt_budgets_logged:
                self._ckpt_budgets_logged.add(budget)
                logger.info("activation memory budget %g for the Blocks that skip checkpointing (this micro-step: %s"
                            " tokens)", budget, tokens)

        if args.ileco:
            return self.get_ileco_noise_pred_and_target(
                args,
                accelerator,
                noise_scheduler,
                latents,
                unet,
                network,
                weight_dtype,
                is_train=is_train,
            )

        if args.addift:
            return self.get_addift_noise_pred_and_target(
                args,
                accelerator,
                noise_scheduler,
                latents,
                batch,
                text_encoder_conds,
                unet,
                network,
                weight_dtype,
                is_train=is_train,
            )

        # Sample noise
        if latents.ndim == 5:  # Fallback for 5D latents (old cache)
            latents = latents.squeeze(2)  # [B, C, 1, H, W] -> [B, C, H, W]

        # Adaptive timestep sampling: use Beta distribution sampler if enabled.
        # Sample timesteps BEFORE noise so we can store all data for Algorithm 2 after noise is computed.
        adaptive_fixed_timesteps = fixed_timesteps
        if is_train and self.adaptive_manager is not None and fixed_timesteps is None:
            adaptive_fixed_timesteps = self.adaptive_manager.sample_timesteps(
                latents, noise_scheduler.config.num_train_timesteps
            )
            # Store latents and args for Algorithm 2. Noise will be stored after it is computed.
            # Only pin tensors when this is an update step to avoid wasting VRAM.
            if self._adaptive_update_pending:
                self._adaptive_last_latents = latents.detach()
                self._adaptive_last_args = args

        noise = torch.randn_like(latents)

        if getattr(args, "flow_use_ot", False) and latents.size(0) > 1:
            with torch.no_grad():
                b_size = latents.size(0)
                lat_flat = latents.view(b_size, -1)
                noise_flat = noise.view(b_size, -1)
                _, (_, col_indices) = train_util.cosine_optimal_transport(lat_flat, noise_flat)
                noise = noise[col_indices.squeeze(0)]
            if not self._ot_logged:
                logger.info(
                    f"[Anima OT] First batch: noise reordered by cosine OT. "
                    f"New noise assignment indices: {col_indices.squeeze(0).tolist()}"
                )
                self._ot_logged = True

        # Antithetic noise pairing (after OT so pair structure matches sigmas)
        noise = maybe_apply_antithetic_noise_pairing(args, noise, is_train=is_train)

        # Now that noise is computed, store it for Algorithm 2
        if is_train and self.adaptive_manager is not None and fixed_timesteps is None and self._adaptive_update_pending:
            self._adaptive_last_noise = noise.detach()

        # Get noisy model input and timesteps
        def draw_noisy_model_input():
            return flux_train_utils.get_noisy_model_input_and_timesteps(
                args,
                noise_scheduler,
                latents,
                noise,
                accelerator.device,
                self.model_input_dtype(weight_dtype),
                fixed_timesteps=adaptive_fixed_timesteps,
                is_train=is_train,
            )

        tsm_plan = getattr(self, "_tsm_offload", None)
        if is_train and adaptive_fixed_timesteps is None and tsm_plan is not None and tsm_plan.grouped:
            # TSM-LoKr tsm_grouped_accumulation: every sample of this optimizer step in one core interval (redraws)
            noisy_model_input, timesteps, sigmas = tsm_plan.grouped_draw(draw_noisy_model_input, routing_dtype=weight_dtype)
        else:
            noisy_model_input, timesteps, sigmas = draw_noisy_model_input()
        # Store noisy latents for LWD wavelet masking (used in process_batch via base class)
        # Must be stored BEFORE unsqueeze to 5D (wavelet DWT expects 4D)
        if is_train and getattr(self, "wavelet_masking_enabled", False):
            self._noisy_latents = noisy_model_input.detach()

        # Store noisy latents for High-Frequency Token loss (4D, before 5D unsqueeze)
        if is_train and self.hf_scale > 0.0:
            self._hf_noisy_latents = noisy_model_input.detach()

        # Store noisy latents for the multiscale x0-prediction anchor loss (4D, before 5D unsqueeze)
        if is_train and self.anchor_scale > 0.0:
            self._anchor_noisy_latents = noisy_model_input.detach()

        if is_train and self.adv_scale > 0.0:
            self._adv_noisy_latents = noisy_model_input.detach()

        # Set T-LoRA timestep mask before timestep scaling (mask expects [0, max_timestep] range)
        # In the training dtype whatever the DiT gets: Forge replays TSM's routing from ss_mixed_precision
        self.apply_tlora_mask(timesteps.to(weight_dtype))

        timesteps = timesteps / 1000.0  # scale to [0, 1] range. timesteps is float32

        # Gradient checkpointing support
        if args.gradient_checkpointing:
            noisy_model_input.requires_grad_(True)
            for t in text_encoder_conds:
                if t is not None and t.dtype.is_floating_point:
                    t.requires_grad_(True)

        # Unpack text encoder conditions
        prompt_embeds, attn_mask, t5_input_ids, t5_attn_mask = text_encoder_conds[
            :4
        ]  # ignore caption_dropout_rate which is not needed for training step

        # Move to device
        prompt_embeds = prompt_embeds.to(accelerator.device, dtype=weight_dtype)
        attn_mask = attn_mask.to(accelerator.device)
        t5_input_ids = t5_input_ids.to(accelerator.device, dtype=torch.long)
        t5_attn_mask = t5_attn_mask.to(accelerator.device)
        extra_dit_kwargs = self.get_extra_dit_kwargs(args, accelerator, text_encoder_conds, weight_dtype)

        # Create padding mask
        bs = latents.shape[0]
        h_latent = latents.shape[-2]
        w_latent = latents.shape[-1]
        padding_mask = self.get_padding_mask(bs, h_latent, w_latent, weight_dtype, accelerator.device)

        # Call model
        noisy_model_input = noisy_model_input.unsqueeze(2)  # 4D to 5D, [B, C, H, W] -> [B, C, 1, H, W]
        with torch.set_grad_enabled(is_train), accelerator.autocast():
            model_pred = anima(
                noisy_model_input,
                timesteps,
                prompt_embeds,
                padding_mask=padding_mask,
                target_input_ids=t5_input_ids,
                target_attention_mask=t5_attn_mask,
                source_attention_mask=attn_mask,
                **extra_dit_kwargs,
            )
            if is_train and self.precision_reporter is not None:
                self.precision_reporter.log_forward(
                    accelerator.device.type,
                    noisy_latents=noisy_model_input,
                    timesteps=timesteps,
                    text_embeddings=prompt_embeds,
                    prediction=model_pred,
                )
        model_pred = model_pred.squeeze(2)  # 5D to 4D, [B, C, 1, H, W] -> [B, C, H, W]

        # Clear T-LoRA mask after the forward pass
        self.clear_tlora_mask_if_needed()

        # Upcast for grokking
        latents = latents.to(torch.float64)
        noise = noise.to(torch.float64)

        # Rectified flow target: noise - latents
        target = noise - latents

        if is_train and self.precision_reporter is not None:
            self.precision_reporter.log_tensors("flow target before loss processing", target=target)

        # Loss weighting
        weighting = anima_train_utils.compute_loss_weighting_for_anima(weighting_scheme=args.weighting_scheme, sigmas=sigmas)

        return model_pred, target, timesteps, weighting, noise

    def process_batch(
        self, 
        batch, 
        text_encoders, 
        unet, 
        network, 
        vae, 
        noise_scheduler,
        vae_dtype, 
        weight_dtype, 
        accelerator, 
        args,
        text_encoding_strategy, 
        tokenize_strategy,
        is_train=True, 
        train_text_encoder=True, 
        train_unet=True,
        edm2_model=None,
    ) -> torch.Tensor:
        """Override base process_batch for caption dropout with cached text encoder outputs."""

        self.cache_ileco_text_encoder_outputs_if_needed(
            args, accelerator, text_encoders, text_encoding_strategy, tokenize_strategy, weight_dtype
        )

        if args.addift:
            if batch.get("addift_conditioning_latents") is not None:
                batch["addift_conditioning_latents"] = batch["addift_conditioning_latents"].to(accelerator.device)
            elif "conditioning_images" not in batch or batch["conditioning_images"] is None:
                raise ValueError("ADDifT requires a dataset with conditioning_data_dir")
            else:
                if vae.device != accelerator.device:
                    vae.to(accelerator.device, dtype=vae_dtype)
                    vae.requires_grad_(False)
                    vae.eval()

                with torch.no_grad():
                    conditioning_images = batch["conditioning_images"]
                    if args.vae_batch_size is None or len(conditioning_images) <= args.vae_batch_size:
                        target_latents = self.encode_images_to_latents(
                            args, vae, conditioning_images.to(accelerator.device, dtype=vae_dtype)
                        )
                    else:
                        chunks = [
                            conditioning_images[i : i + args.vae_batch_size]
                            for i in range(0, len(conditioning_images), args.vae_batch_size)
                        ]
                        target_latents_list = []
                        for chunk in chunks:
                            target_latents_list.append(
                                self.encode_images_to_latents(args, vae, chunk.to(accelerator.device, dtype=vae_dtype))
                            )
                        target_latents = torch.cat(target_latents_list, dim=0)

                    if torch.any(torch.isnan(target_latents)):
                        accelerator.print("NaN found in ADDifT conditioning latents, replacing with zeros")
                        target_latents = torch.nan_to_num(target_latents, 0, out=target_latents)

                    batch["addift_conditioning_latents"] = self.shift_scale_latents(args, target_latents)

        # Text encoder conditions
        text_encoder_outputs_list = batch.get("text_encoder_outputs_list", None)
        anima_text_encoding_strategy: strategy_anima.AnimaTextEncodingStrategy = text_encoding_strategy
        if text_encoder_outputs_list is not None:
            caption_dropout_rates = text_encoder_outputs_list[-1]
            text_encoder_outputs_list = text_encoder_outputs_list[:-1]

            # Apply caption dropout to cached outputs
            text_encoder_outputs_list = anima_text_encoding_strategy.drop_cached_text_encoder_outputs(
                *text_encoder_outputs_list, caption_dropout_rates=caption_dropout_rates
            )
            # Add the caption dropout rates back to the list for validation dataset (which is re-used batch items)
            batch["text_encoder_outputs_list"] = text_encoder_outputs_list + [caption_dropout_rates]

        if is_train and not self._cfm_logged and getattr(args, "contrastive_flow_matching", False):
            logger.info(
                f"[Anima CFM] First batch: Contrastive Flow Matching is active. "
                f"Negative rolled targets will be computed and subtracted with lambda={getattr(args, 'cfm_lambda', 0.05)}."
            )
            self._cfm_logged = True

        return super().process_batch(
            batch,
            text_encoders,
            unet,
            network,
            vae,
            noise_scheduler,
            vae_dtype,
            weight_dtype,
            accelerator,
            args,
            text_encoding_strategy,
            tokenize_strategy,
            is_train,
            train_text_encoder,
            train_unet,
            edm2_model,
        )

    def post_process_loss(self, loss, args, timesteps, noise_scheduler):
        if args.min_snr_gamma:
            # Anima timesteps are already in [0, 1] range (sigmas) — they are divided by 1000
            # in get_noise_pred_and_target before being returned
            loss = apply_snr_weight_for_flow_matching(loss, timesteps, args.min_snr_gamma, soft=args.min_snr_gamma_soft)
        return loss

    def get_sai_model_spec(self, args):
        return train_util.get_sai_model_spec_dataclass(None, args, False, True, False, anima="preview").to_metadata_dict()

    def update_metadata(self, metadata, args):
        if getattr(args, "anima_stream_fp32", False):
            metadata["ss_stream"] = "fp32"  # a record only: the LoRA loads the same on either stream
        # records only: how the cross-attention context was padded in training (None = to --t5_max_token_length) and
        # whether samples stepped like ComfyUI / Forge Neo
        if getattr(args, "anima38_connector", None):
            metadata["ss_anima_crossattn"] = "semantic_connector"  # the Anima-3.8B connector builds the context; not refitted
        elif getattr(args, "anima_crossattn_like_inference", False):
            metadata["ss_anima_crossattn"] = f"like_inference_min{anima_models.INFERENCE_CROSSATTN_MIN_TOKENS}"
        else:
            metadata["ss_anima_crossattn"] = f"pad_to_t5_max_{args.t5_max_token_length}"
        metadata["ss_anima_sample_like_inference"] = bool(getattr(args, "anima_sample_like_inference", False))
        metadata["ss_weighting_scheme"] = args.weighting_scheme
        metadata["ss_logit_mean"] = args.logit_mean
        metadata["ss_logit_std"] = args.logit_std
        metadata["ss_mode_scale"] = args.mode_scale
        metadata["ss_timestep_sampling"] = args.timestep_sampling
        metadata.update(timestep_presets.metadata(args))
        metadata["ss_discrete_flow_shift"] = args.discrete_flow_shift
        metadata["ss_ileco"] = args.ileco
        if args.ileco:
            metadata["ss_ileco_original_prompt"] = args.ileco_original_prompt
            metadata["ss_ileco_target_prompt"] = args.ileco_target_prompt
            metadata["ss_ileco_prompt_pairs"] = args.ileco_prompt_pairs
            metadata["ss_ileco_loss_weight"] = args.ileco_loss_weight
            metadata["ss_add_reverse_pairs"] = args.add_reverse_pairs
            metadata["ss_reverse_multiplier"] = args.reverse_multiplier
            metadata["ss_reverse_weight"] = args.reverse_weight
            metadata["ss_ileco_min_sigma"] = args.ileco_min_sigma
            metadata["ss_ileco_max_sigma"] = args.ileco_max_sigma
        metadata["ss_addift"] = args.addift
        if args.addift:
            metadata["ss_addift_loss_weight"] = args.addift_loss_weight
            metadata["ss_addift_multiplier"] = args.addift_multiplier
            metadata["ss_addift_pair_settings"] = args.addift_pair_settings
            metadata["ss_addift_mask_loss"] = args.addift_mask_loss
            metadata["ss_addift_mask_data_dir"] = args.addift_mask_data_dir
            metadata["ss_addift_alpha_mask"] = args.addift_alpha_mask
            metadata["ss_add_reverse_pairs"] = args.add_reverse_pairs
            metadata["ss_reverse_multiplier"] = args.reverse_multiplier
            metadata["ss_reverse_weight"] = args.reverse_weight
            metadata["ss_addift_min_sigma"] = args.addift_min_sigma
            metadata["ss_addift_max_sigma"] = args.addift_max_sigma

        # Patch Topology Loss config (runs through inherited NetworkTrainer.process_batch)
        metadata["ss_patch_topology_loss"] = bool(getattr(args, "patch_topology_loss", False))
        metadata["ss_patch_topology_weight"] = getattr(args, "patch_topology_weight", 1.0)
        metadata["ss_patch_topology_tau"] = getattr(args, "patch_topology_tau", 0.1)
        metadata["ss_patch_topology_scale_levels"] = getattr(args, "patch_topology_scale_levels", 2)
        metadata["ss_patch_topology_loss_type"] = getattr(args, "patch_topology_loss_type", "kl")
        metadata["ss_patch_topology_disable_timestep_weight"] = bool(
            getattr(args, "patch_topology_disable_timestep_weight", False)
        )
        metadata["ss_patch_topology_chunk_size"] = getattr(args, "patch_topology_chunk_size", 512)
        metadata["ss_patch_topology_start_step"] = getattr(args, "patch_topology_start_step", 0)
        metadata["ss_patch_topology_warmup_steps"] = getattr(args, "patch_topology_warmup_steps", 0)
        metadata["ss_patch_topology_dynamic_weighting"] = getattr(args, "patch_topology_dynamic_weighting", "none")
        metadata["ss_patch_topology_dwa_temperature"] = getattr(args, "patch_topology_dwa_temperature", 2.0)
        metadata["ss_patch_topology_gradnorm_alpha"] = getattr(args, "patch_topology_gradnorm_alpha", 1.5)
        metadata["ss_patch_topology_dynamic_max_weight"] = getattr(args, "patch_topology_dynamic_max_weight", 10.0)

    def is_text_encoder_not_needed_for_training(self, args):
        return args.cache_text_encoder_outputs and not self.is_train_text_encoder(args)

    def prepare_text_encoder_grad_ckpt_workaround(self, index, text_encoder):
        # Set first parameter's requires_grad to True to workaround Accelerate gradient checkpointing bug
        first_param = next(text_encoder.parameters())
        first_param.requires_grad_(True)

    def prepare_unet_with_accelerator(
        self, args: argparse.Namespace, accelerator: Accelerator, unet: torch.nn.Module
    ) -> torch.nn.Module:
        if getattr(args, "anima_stream_fp32", False):
            unet.enable_stream_fp32()  # here: train_network casts the whole model to weight_dtype before this call
            self._stream_fp32 = True
        if getattr(args, "anima_crossattn_like_inference", False):
            # training forward and samples see the adapter output at ComfyUI / Forge Neo's length (anima_models.fit_crossattn_like_inference)
            unet.crossattn_like_inference = True
            if getattr(args, "anima38_connector", None):
                logger.warning("--anima_crossattn_like_inference: not applied to the Anima-3.8B Semantic Connector context")
        # Base preparation enables every block. Re-apply the fixed tail skip and offloads,
        # and validate table bounds now that the model's actual block count is known.
        n = int(getattr(args, "gradient_checkpointing_skip_blocks", 0) or 0)
        if args.gradient_checkpointing:
            if not 0 <= n <= unet.num_blocks:
                raise ValueError(f"--gradient_checkpointing_skip_blocks must be between 0 and {unet.num_blocks}, got {n}")
            table = _checkpoint_skip_table(args, unet.num_blocks)
            if table and n > table[-1][1]:
                raise ValueError(f"--gradient_checkpointing_skip_blocks ({n}) must be <= the last token tier's skip count"
                                 f" ({table[-1][1]}) so skip counts stay non-increasing with tokens")
            if self._use_unsloth_offload_checkpointing or n > 0 or ckpt_skip_switching(args):
                unet.enable_gradient_checkpointing(cpu_offload=bool(getattr(args, "cpu_offload_checkpointing", False)),
                                                   unsloth_offload=self._use_unsloth_offload_checkpointing, skip_blocks=n)
            unet._anima_ckpt_skip = n

        if not self.is_swapping_blocks:
            return super().prepare_unet_with_accelerator(args, accelerator, unet)

        model = unet
        model = accelerator.prepare(model, device_placement=[not self.is_swapping_blocks])
        accelerator.unwrap_model(model).move_to_device_except_swap_blocks(accelerator.device)
        accelerator.unwrap_model(model).prepare_block_swap_before_forward()

        return model

    def on_validation_step_end(self, args, accelerator, network, text_encoders, unet, batch, weight_dtype):
        if self.is_swapping_blocks:
            # prepare for next forward: because backward pass is not called, we need to prepare it here
            accelerator.unwrap_model(unet).prepare_block_swap_before_forward()


def prepare_anima_runtime(args) -> None:
    """Speed-ups, bit-identical unless noted: the fast LyCORIS LoKr+DoRA forward (before the network is created: apply_to
    binds LokrModule.forward) and the compiled Block elementwise chains (~1 bf16 ulp)."""
    timestep_presets.resolve(args)  # sigmoid_scale presets; scale_resume extends max_train_epochs
    logger.info(f"Anima timestep_sampling={args.timestep_sampling}, {timestep_presets.describe(args)}")
    block_compile = bool(getattr(args, "anima_block_compile", False))
    if not args.anima_stock_lycoris:
        install_fast_lokr_forward()
    if block_compile:
        from library import lycoris_algo_fixes

        # re-bind the adapted forwards after apply_to and hoist the TSM step data (library/anima_block_compile.py)
        lycoris_algo_fixes.set_block_compile(True)
    # Under block compile the compiled Block graphs contain the elementwise chains and the LoKr rebuild: their own
    # torch.compile would nest inside the Block graphs (recompile-budget storms), so both stay eager there.
    anima_models.enable_elementwise_compile(not args.anima_no_compile and not block_compile)
    anima_models.ADALN_HOIST = bool(getattr(args, "anima_adaln_hoist", False))
    _disable_ckpt_reuse_for_routed_lokr(args)
    # the plain Block checkpoint with a no-grad first pass + cached merged LoKr weights / the stored self-attention output
    anima_models.CKPT_NOGRAD_MERGED = bool(getattr(args, "anima_ckpt_nograd_merged", False))
    anima_models.CKPT_REUSE_ATTN = bool(getattr(args, "anima_ckpt_reuse_attn", False))
    if anima_models.CKPT_NOGRAD_MERGED:
        invalidate_ckpt_merged_on_optimizer_steps()
        logger.info("Anima: checkpointed Blocks run a no-grad first pass with merged LoKr weights cached per optimizer step"
                    + (", the recompute reuses the stored self-attention output" if anima_models.CKPT_REUSE_ATTN else ""))
    # The fast forward's LoKr+DoRA weight rebuild, fused by torch.compile (~1 bf16 ulp; 1536 b1: 2.66 -> 2.38 s/step)
    enable_compiled_rebuild(not (args.anima_stock_lycoris or args.anima_no_compile or args.anima_no_lokr_compile
                                 or block_compile))


def setup_parser() -> argparse.ArgumentParser:
    parser = train_network.setup_parser()
    train_util.add_dit_training_arguments(parser)
    anima_train_utils.add_anima_training_arguments(parser)
    from library.anima38.training import add_anima38_arguments

    add_anima38_arguments(parser)  # Anima-3.8B v1.1: --anima38_connector, --qwen35_path, ...
    # parser.add_argument("--fp8_scaled", action="store_true", help="Use scaled fp8 for DiT / DiTにスケーリングされたfp8を使う")
    parser.add_argument(
        "--unsloth_offload_checkpointing",
        action="store_true",
        help="offload activations to CPU RAM using async non-blocking transfers (faster than --cpu_offload_checkpointing). "
        "Cannot be used with --cpu_offload_checkpointing or --blocks_to_swap.",
    )
    parser.add_argument("--gradient_checkpointing_skip_blocks", type=int, default=0,
                        help="keep the last N Blocks' activations instead of checkpointing (default 0);"
                             " fallback above all token ceilings. Cannot be combined with --blocks_to_swap")
    parser.add_argument("--anima_ckpt_skip_blocks_by_tokens", type=str, default=None,
                        help="ascending inclusive micro-step token ceilings and non-increasing tail skip counts,"
                             " e.g. 1024:all,4096:12,9216:3; tokens = rows x DiT tokens per sample."
                             " Cannot be combined with N1/N2 shorthands or --blocks_to_swap")
    parser.add_argument("--anima_ckpt_skip_keep_free_gib", type=float, default=None,
                        help="with --anima_ckpt_skip_blocks_by_tokens (or the N1/N2 token limits): keep this many GiB of the"
                             " whole card free. Every micro-step the skip count of the table is lowered (never raised) until"
                             " the micro-step's peak fits in what this process has reserved plus what the card has free beyond"
                             " this margin, so the table becomes an upper bound and may be generous (e.g. 1024:all,4096:all,"
                             "9216:20). The need per token count and skip count is measured in the run: the first visits of a"
                             " token count walk up (0, 1, 2, 3, then at most double). When less than three quarters of the"
                             " margin is free (another program took memory) the CUDA cache is released and the counts"
                             " follow; a release that does not help is repeated at doubling intervals. Without it a"
                             " table tuned for one state of the card overflows when the desktop takes more: on Windows the"
                             " allocator then grows into shared memory and every micro-step takes about twice as long, with"
                             " no error. The chosen counts depend on the memory state, so runs are not reproducible Block for"
                             " Block (the gradients are the same). CUDA only; default off (library/ckpt_skip_auto.py)")
    parser.add_argument("--anima_ckpt_skip_budget_by_tokens", type=str, default=None,
                        help="with --anima_block_compile and Blocks that skip checkpointing (--anima_ckpt_skip_blocks_by_tokens,"
                             " N1/N2, --gradient_checkpointing_skip_blocks): ascending inclusive micro-step token ceilings"
                             " and the activation memory budget of those Blocks in (0, 1], e.g. 1024:1.0,9216:0.7 = 0.7"
                             " for 1,025..9,216 tokens and 1.0 (off) elsewhere; above the last ceiling 1.0. Below 1.0 the"
                             " AOT partitioner saves fewer of a skipped Block's activations and recomputes the cheap ones"
                             " in backward (torch.autograd.graph.region_activation_memory_budget, torch >= 2.14), so more"
                             " Blocks of that tier can skip checkpointing in the same VRAM: raise the tier's skip count"
                             " with it, alone it only adds work. Checkpointed Blocks keep the default. Counted on Anima"
                             " 2.9B LoKr+DoRA (CPU graph probe): 0.6..0.9 halve a skipped Block's saved bytes with no"
                             " matmul and no flash forward recomputed; 0.5 at 16,384 tokens and 0.4 at 4,096 / 9,216"
                             " recompute both flash forwards. A compile cache of its own. Results may differ from 1.0 by"
                             " rounding (the recomputed values are fused differently). Needs the inductor or aot_eager"
                             " backend and cannot be combined with --split_attn. Not applied to the calls block compile"
                             " runs eager (a mixed-timestep TSM chunk, a mixed-expert routed-lokr chunk) nor past"
                             " --anima_block_compile_recompile_limit (warned once): those keep every activation")
    parser.add_argument("--anima_no_checkpoint_max_tokens", type=int, default=0,
                        help="N1 shorthand for N1:all (skip every Block up to this micro-step token count);"
                             " 0 = off. Cannot be combined with a skip table or --blocks_to_swap")
    parser.add_argument("--anima_half_checkpoint_max_tokens", type=int, default=0,
                        help="N2 shorthand for N2:num_blocks//2 (keep the last half of the Blocks' activations);"
                             " must be >= N1 when both are set. Above N2 use --gradient_checkpointing_skip_blocks."
                             " 0 = off. Cannot be combined with a skip table or --blocks_to_swap")
    parser.add_argument("--anima_micro_batch_max_tokens", type=int, default=0,
                        help="run a dataset batch whose DiT tokens (rows x tokens per sample; a 512^2 image = 1024, 1024^2 ="
                             " 4096, 2048^2 = 16384) exceed this many as even chunks of rows that fit, each with its own"
                             " forward + backward weighted by rows / batch rows. For the per-sample loss and its per-sample"
                             " weightings the gradient and the logged loss are the batch mean's, as one forward of the whole"
                             " batch, with the peak VRAM of one chunk; options that couple the rows of one forward are"
                             " refused (contrastive_flow_matching, adaptive_timestep_sampling, anchor/adv SNR gates, dynamic"
                             " patch-topology weighting) or warned about (antithetic / stratified sampling, antithetic"
                             " noise pairing, flow_use_ot: formed within each chunk; QMC is not, its sequence runs across"
                             " chunks). Lets a multi-resolution dataset use"
                             " one batch_size for every tier (e.g. 8 with 20000: a full-area bucket of the 2048 tier runs"
                             " 1 row per chunk, 1536 2, 1024 4, 512 all 8; smaller buckets of a tier more rows). The token"
                             " count comes from the cached latents or the pixel size. 0 = off (library/micro_batch.py)")
    parser.add_argument("--anima_adaln_hoist", action="store_true",
                        help="compute each checkpointed Block's adaLN modulations once per micro-step outside its gradient"
                             " checkpoint instead of inside it (forward, recompute and backward of the 6 modulation Linears"
                             " per Block); same results. Off by default: measured +-0 s/step on Anima 2.9B 4-tier batch 1"
                             " (library/anima_models.py ADALN_HOIST)")
    parser.add_argument("--anima_ckpt_nograd_merged", action="store_true",
                        help="gradient checkpointing without offload: run a checkpointed Block's first pass under no_grad"
                             " on the GPU (the plain checkpoint runs it in grad mode) and recompute + backpropagate it in"
                             " backward, and let that first pass read each merged LoKr+DoRA weight from a tensor that is"
                             " rebuilt only when the adapter changed (once per optimizer step under gradient"
                             " accumulation) instead of on every call. Same math; costs one fp16/bf16 copy of the"
                             " attention / MLP weights of the checkpointed Blocks in VRAM (Anima 2.9B: ~4.7 GiB, held for"
                             " the whole run, also while sample images are made). LoKr / DoRA gradients are those of the"
                             " plain checkpoint; gradients that pass through the text conditioning (llm_adapter or text"
                             " encoder training) or the timestep embedding are summed per Block first and differ from it"
                             " by rounding (a warning at start-up)."
                             " Not with --unsloth_offload_checkpointing, --cpu_offload_checkpointing, --blocks_to_swap or"
                             " --anima_stock_lycoris."
                             " Off by default (library/anima_models.py NoGradFirstPassCheckpointer)")
    parser.add_argument("--anima_ckpt_reuse_attn", action="store_true",
                        help="with --anima_ckpt_nograd_merged and --attn_mode flash: keep each checkpointed Block's"
                             " self-attention output and softmax_lse from the first pass and reuse them in the recompute"
                             " (only flash-attn's backward kernel runs there, not its forward again). Same math; the"
                             " stored tensors live until the Block's backward (2048 tier of Anima 2.9B: ~2.5 GiB)."
                             " Does nothing (a warning) with a flash-attn build that lacks the separate backward op."
                             " Off by default (library/attention.py _FlashReuse)")
    parser.add_argument("--anima_stream_fp32", action="store_true",
                        help="run the residual stream, adaLN modulation, q/k norms, RoPE, embedders and final layer in fp32"
                             " around the Blocks' attention and MLP Linears, which stay in the training dtype (bf16 or fp16"
                             " mixed precision), and keep the noisy input and timestep in fp32. Without it the stream is the"
                             " training dtype, or fp32 from Block 1 when a network wraps the adaLN Linears (LoKr on"
                             " preset=anima-exp). About 0.5 GB more for weights on 2.9B, plus the checkpointed stream where"
                             " it was bf16; sample images run in fp32 too")
    parser.add_argument("--anima_crossattn_like_inference", action="store_true",
                        help="give the DiT the LLM-adapter context at the length ComfyUI and Forge Neo use: zero-padded to 512"
                             " tokens, never cut below the longest caption in the batch. Without it every caption is padded"
                             " to --t5_max_token_length, and those zero rows still take cross-attention weight. Applies to"
                             " training and samples; the TE cache is reused as is")
    parser.add_argument("--anima_sample_like_inference", action="store_true",
                        help="sample images the way ComfyUI's euler (Forge Neo the same) steps: sigmas, latent and update in"
                             " fp32, timestep in fp32 on an fp32 stream, and \\( \\) escapes in sample prompts processed."
                             " Samples only; training is unchanged. (text:weight) emphasis is still not applied")
    parser.add_argument("--anima_no_compile", action="store_true",
                        help="do not torch.compile the Block elementwise chains (LayerNorm+AdaLN, q/k RMSNorm+RoPE, residual)")
    parser.add_argument("--anima_stock_lycoris", action="store_true",
                        help="use LyCORIS's stock LoKr forward and per-call sample merges (slower; same results)")
    parser.add_argument("--anima_no_lokr_compile", action="store_true",
                        help="do not torch.compile the LyCORIS LoKr+DoRA weight rebuild of the fast forward (a fixed ~0.27 s"
                             " per step at Anima-3.8B shapes; compiled results differ by ~1 bf16 ulp)")
    parser.add_argument("--anima_no_sample_cache", action="store_true",
                        help="sample images without the merged LoKr weight cache (slower; same results)")
    parser.add_argument("--anima_block_compile", action="store_true",
                        help="torch.compile every DiT Block's _forward with the LyCORIS-adapted Linears inside the graph"
                             " (library/anima_block_compile.py): a micro-step runs ~3 compiled graph calls per Block"
                             " instead of ~16 Python module calls and their kernels. Aimed at the host-bound small tiers"
                             " of a multi-resolution set (the 512 / 1024 micro-steps of Anima 2.9B); the 2048 tier is"
                             " GPU-bound and changes little. Same math; inductor rounds some fused elementwise chains"
                             " differently (~1 bf16 ulp). The first steps of every expert choice (TSM: n_core) and"
                             " checkpointing regime compile (minutes; later runs reuse the inductor cache). Sample images,"
                             " validation and mixed-timestep TSM chunks (batch > 1 rows with different timesteps) run"
                             " eager. Not with --blocks_to_swap, RamTorch, --torch_compile or --lycoris_stock. Off by"
                             " default; measure with docs/anima_train_network.md's A/B before adopting")
    parser.add_argument("--anima_block_compile_backend", choices=["inductor", "aot_eager", "eager"], default="inductor",
                        help="torch.compile backend for --anima_block_compile (aot_eager / eager: tracing without"
                             " codegen, for debugging; no speed gain)")
    parser.add_argument("--anima_block_compile_mode", choices=["default", "reduce-overhead", "max-autotune",
                                                                "max-autotune-no-cudagraphs"], default=None,
                        help="inductor mode for --anima_block_compile (torch.compile(mode=...)); default = inductor's."
                             " reduce-overhead records CUDA graphs per input shape (static tensor addresses; untested"
                             " with the unsloth offload)")
    parser.add_argument("--anima_block_compile_dynamic", choices=list(anima_block_compile.DYNAMIC_MODES), default="union",
                        help="how the token axis of a compiled Block graph is marked dynamic: union (default) = one band"
                             " from the smallest to the largest bucket token count (one graph per expert choice and"
                             " checkpointing regime); bands = one band per resolution tier; static = no marks (one graph"
                             " per distinct token count: every bucket compiles once)")
    parser.add_argument("--anima_block_compile_band_widen", type=float, default=0.0,
                        help="widen each dynamic band by this fraction on both sides (a token count outside every band runs"
                             " a static specialization of its own); 0 = the buckets' exact range")
    parser.add_argument("--anima_block_compile_soft_marks", action="store_true",
                        help="mark the token axis with maybe_mark_dynamic (soft) under every attn_mode on any torch:"
                             " dynamo may then add guards and compile a second graph instead of failing. Without it the"
                             " marks are soft under attn_mode torch (SDPA) and, from torch 2.14, under every attn_mode:"
                             " torch 2.14 + flash-attn 2.8.4 put a 4096 <= L guard in the Block graph, which the strict"
                             " union band (924..16384) refuses with ConstraintViolationError (2026-11-04)")
    parser.add_argument("--anima_block_compile_recompile_limit", type=int, default=128,
                        help="torch._dynamo.config.recompile_limit under --anima_block_compile: at least 2 (Block 0's"
                             " bf16 input vs the fp32 residual) x expert choices (TSM stage 1: n_core) x checkpointing"
                             " regimes (3 with gradient checkpointing) x bands; past it dynamo runs the Blocks eager")
    parser.add_argument("--anima_activation_memory_budget", type=float, default=1.0,
                        help="with --anima_block_compile and WITHOUT gradient checkpointing: torch._functorch.config."
                             "activation_memory_budget - the fraction of the saved-for-backward activations the AOT"
                             " partitioner may keep (below 1.0 it recomputes the cheapest intermediates in backward"
                             " instead of saving them: a memory knob between no checkpointing and checkpointing)."
                             " Ignored under --gradient_checkpointing (the recompute pass could select a different graph,"
                             " pytorch #166926); there --anima_ckpt_skip_budget_by_tokens sets it for the Blocks that"
                             " skip checkpointing. 1.0 = off")
    parser.add_argument("--anima_tier_timing", action="store_true",
                        help="time every micro-step's forward + backward (one chunk: a bucket batch or its token-budget /"
                             " --step_rows piece) and group the times by resolution tier - the nearest of 512^2 = 1024,"
                             " 1024^2 = 4096, 1536^2 = 9216, 2048^2 = 16384 DiT tokens per sample on a log scale. CUDA:"
                             " event pairs on the training stream, read only once finished (no synchronization); CPU:"
                             " perf_counter. Every --anima_tier_timing_every optimizer steps the window's per-tier count /"
                             " mean / median go to the tracker (tier_time/<tier>/count|mean_ms|median_ms, tier_time/pending),"
                             " at the end of every epoch one INFO line. Off (default): one attribute check per micro-step")
    parser.add_argument("--anima_tier_timing_every", type=int, default=50,
                        help="optimizer steps between --anima_tier_timing reports (default 50)")
    # Anima-specific default: lower cfm_lambda than the SDXL default of 0.05
    parser.set_defaults(cfm_lambda=0.02)
    parser.add_argument("--ileco", action="store_true", help="enable dataset-backed iLECO prompt-to-prompt training")
    parser.add_argument("--ileco_original_prompt", type=str, default="", help="original prompt for single-pair iLECO")
    parser.add_argument("--ileco_target_prompt", type=str, default=None, help="target prompt for single-pair iLECO")
    parser.add_argument("--ileco_prompt_pairs", type=str, default=None, help="UTF-8 JSON file with iLECO prompt pairs")
    parser.add_argument("--ileco_loss_weight", type=float, default=1.0, help="loss multiplier for iLECO")
    parser.add_argument("--ileco_min_sigma", type=float, default=None, help="minimum sigma for iLECO timestep sampling")
    parser.add_argument("--ileco_max_sigma", type=float, default=None, help="maximum sigma for iLECO timestep sampling")
    parser.add_argument("--add_reverse_pairs", action="store_true", help="add reverse iLECO prompt pairs")
    parser.add_argument("--reverse_multiplier", type=float, default=-1.0, help="LoRA multiplier for reverse iLECO pairs")
    parser.add_argument("--reverse_weight", type=float, default=1.0, help="loss weight for reverse iLECO pairs")
    parser.add_argument("--addift", action="store_true", help="enable ADDifT paired-image training")
    parser.add_argument("--addift_cache_conditioning_latents", action="store_true", help="cache ADDifT source image latents")
    parser.add_argument("--addift_pair_settings", type=str, default=None, help="UTF-8 JSON file with ADDifT per-pair settings")
    parser.add_argument("--addift_mask_data_dir", type=str, default=None, help="directory containing ADDifT loss masks")
    parser.add_argument("--addift_mask_loss", action="store_true", help="apply ADDifT spatial loss masks")
    parser.add_argument(
        "--addift_alpha_mask",
        type=str,
        default=None,
        choices=["target", "source", "union", "intersection", "difference"],
        help="derive ADDifT loss masks from image alpha channels",
    )
    parser.add_argument("--addift_loss_weight", type=float, default=1.0, help="loss multiplier for ADDifT")
    parser.add_argument("--addift_multiplier", type=float, default=1.0, help="LoRA multiplier for ADDifT student prediction")
    parser.add_argument("--addift_min_sigma", type=float, default=None, help="minimum sigma for ADDifT timestep sampling")
    parser.add_argument("--addift_max_sigma", type=float, default=None, help="maximum sigma for ADDifT timestep sampling")
    return parser


if __name__ == "__main__":
    parser = setup_parser()

    args = parser.parse_args()
    train_util.verify_command_line_training_args(args)
    args = train_util.read_config_from_file(args, parser)

    # Automatically switch to Anima-specific LoRA module if generic one is provided
    if args.network_module == "networks.lora":
        print("Override network module: networks.lora -> networks.lora_anima")
        args.network_module = "networks.lora_anima"

    if args.attn_mode == "sdpa":
        args.attn_mode = "torch"  # backward compatibility

    # Anima is a Rectified Flow model. Use a private flag to bypass the CFM guard
    # in train_network.py WITHOUT triggering the generic "Using Rectified Flow" log block.
    args._anima_model = True

    if args.show_timesteps:
        anima_train_utils.show_timesteps(args)
    else:
        prepare_anima_runtime(args)

        if args.anima38_connector:
            from library.anima38.trainer import make_anima38_trainer

            trainer = make_anima38_trainer(AnimaNetworkTrainer)  # Qwen3.5-4B + Semantic Connector v2 conditioning
        else:
            trainer = AnimaNetworkTrainer()
        trainer.train(args)
