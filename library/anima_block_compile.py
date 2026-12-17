# Per-block torch.compile for the Anima DiT: --anima_block_compile (default off; 2026-10-26).
#
# Each Block's `_forward` (the attention / MLP math, NOT the gradient-checkpointing wrapper `forward`) is compiled with
# the LyCORIS-adapted Linears INSIDE the graph, so a micro-step runs ~3 compiled graph calls per Block instead of ~16
# Python module calls plus their kernels. The small-tier micro-steps of a multi-resolution Anima 2.9B set are bound by
# exactly that host work (the 640 LyCORIS module calls of a micro-step are ~0.5 s of Python, the launches another
# ~0.3-0.5 s; the GPU is idle), so this is where the step time of the 512 / 1024 tiers goes. Measured on a CPU harness
# (torch 2.7.1, aot_eager, the fork's own Block and LyCORIS fixed paths): one graph per Block, no graph breaks, outputs
# and gradients identical to eager for LoKr+DoRA, TSM stage 1 / 2, TSM-LoKr, plain LoRA, LoHa (+DoRA), full, T-LoRA,
# ABBA (+DoRA), diag-OFT and BOFT (the autocast state handed to the graph, see below: before that the traced backward's
# fp32 matmuls ran in bf16, plain LoRA's adaLN lora_up gradients off by a bf16 ulp or two); DyLoRA is refused
# (anima_train_network.validate_block_compile_args: a random rank per forward). Per-Block launches TSM 672 -> 235 (GC) /
# 475 -> 153, LoKr+DoRA 980 -> 121 (GC) / 736 -> 77 (inductor CPU wrapper counts). GPU numbers: measure with the A/B
# in docs/anima_train_network.md.
#
# Pieces (and why each exists):
# * compile `_forward`, not `forward`: the unsloth / torch checkpoint wrappers hold `@torch._disable_dynamo` or are not
#   worth tracing; the checkpointed callable is the compiled `_forward`, so the recompute pass runs the compiled graph.
# * fake-5D flattening: the Block input (B, T, H, W, D) is passed as (B, 1, L, 1, D) (Anima.forward_mini_train_dit),
#   so the graph is keyed on the token count L alone and not on H and W separately (one graph per resolution otherwise).
#   Block._forward's `B, T, H, W, D = x.shape` / flatten / unflatten are the same ops on the fake shape (bit-exact).
# * dynamic sequence axis: the token axis of x and of the two RoPE tables is marked dynamic for the band of token counts
#   the dataset's buckets populate (torch._dynamo.mark_dynamic with the band's min / max), so every bucket of a tier
#   shares one graph. The marks are applied inside the (checkpointed) wrapper, not once up front: the recompute pass
#   receives detached inputs that would otherwise lose them. Under attn_mode=torch (SDPA) the marks are soft
#   (maybe_mark_dynamic): inductor's SDPA lowering guards the backward's logsumexp stride on seq % 8, which no strict
#   range satisfies (anima_lora GH #107); flash / xformers take the strict range.
# * the compiled path is taken only while the Block is in training mode and block compile is not paused (sampling,
#   validation stay eager: their resolutions and no-grad graphs would only add cache entries), and never for a
#   mixed-timestep TSM chunk (several rows with different timesteps in one forward: the masked path's expert union
#   changes per chunk and would recompile per combination; such chunks run the eager masked path).
# * the LyCORIS module forwards must be traceable: lycoris_algo_fixes.rebind_forwards (the adapter forward reached
#   through a closure cell instead of a bound method - dynamo 2.7.1 cannot otherwise read `org_module[0]`),
#   _tsm_scale / _tsm_experts / _get_timestep / _tsm_compute_gates read per-step hoisted data under compile (no host
#   syncs, no Python-int timestep in the graph: one graph per expert choice instead of one per integer timestep), and
#   library/attention.py's split-attention loops no longer create closure cells (`del q, k, v` on a cell variable is
#   DELETE_DEREF, which dynamo 2.7.1 does not handle). The re-bound closures must not carry a `__self__` attribute:
#   dynamo refuses to inline any function that has one ("Inline attempt with __self__").
# * known limitation: --split_attn slices each row by its device seqlens tensor (data-dependent): one graph break per
#   row inside every attention call. Anima's default attention (attn_mode torch, no split) traces whole.
# * the autocast state as graph arguments: the compiled entry is called with autocast disabled and re-enters the
#   caller's state inside the graph. AOTAutograd traces the backward under the autocast state in force at the first
#   call (the trainer's accelerator.autocast()), while eager's autograd engine runs the backward with autocast off:
#   every fp32 matmul of the traced backward - the Block's fp32 region (the adaLN modulations, autocast disabled in the
#   forward) and the adapters' own fp32 math (LoHa's dense Hadamard delta, BOFT's rotation) - ran in bf16 (plain LoRA's
#   six adaLN-up lora_up gradients off by a bf16 ulp or two; LoHa's hada_w2_a and BOFT's oft_blocks on the attention /
#   MLP layers too, max|d| / max|g| ~3e-3 .. 8e-3; full, ABBA (+DoRA), T-LoRA and diag-OFT were unaffected). With the
#   entry state off the forward graph is unchanged (dynamo enters the region for real while tracing, so
#   is_autocast_enabled() and the casts inside are as before) and the backward computes in the saved tensors' dtypes.
#   AOTAutograd disables autocast around a compiled backward only for a graph compiled under autocast, so where the
#   ENGINE runs the backward under autocast - the unsloth offload checkpointer's @custom_bwd (CUDA) restores the
#   forward's - eager's fp32 backward math is bf16-rounded, inductor's generated backward is not (its kernels ignore
#   autocast: the compiled run then matches un-checkpointed eager, a bf16-level gap by eager's doing), and an
#   aot_eager / eager backend backward re-dispatches its ops under that autocast like eager does.
# * only `_forward` is compiled: `_forward_hoisted` (--anima_adaln_hoist under checkpointing) forwards to it eagerly.
# * one compiled entry per Block class (the Block passed as an argument), shared by every Block (see shared_entry).
# * compiled when the call is a training forward: train mode (gradient checkpointing) or grad enabled (without
#   checkpointing the trainer keeps the DiT in eval mode for training). state.compiled_calls counts the calls handed to
#   dynamo; past the recompile limit dynamo itself runs them eager (it warns once).
# * path rules that read the row count (LoHa / ABBA: factored vs dense rebuild, lycoris_algo_fixes._hada_factored_cheaper)
#   would guard the symbolic token axis; inside the graphs they run at a planned row count instead
#   (lycoris_algo_fixes.plan_block_compile_rows, set by after_network_loaded: the largest token count per sample).
# * the fork's own ElementwiseChains and LoKr weight-rebuild compiles are switched off under block compile (nested
#   torch.compile inside a compiled frame exhausts the recompile budget).
# * the per-module caches the fixed paths fill lazily (lycoris_fast._static_eligible: a float(scalar) .item() per LoKr
#   module) are primed before the first trace (lycoris_algo_fixes.prime_module_caches, called by the trainer after the
#   weights are loaded): traced cold, that .item() is a graph break and dynamo keeps the ~20 fragments it compiled on
#   the first call for the rest of the run.
# * the inductor cache is routed to a per-signature directory (the persistent caches key on the FX graph but not on the
#   mark_dynamic ranges; two processes compiled with different bands poison each other through the shared default dir).
# * the recompile limit travels with the compiled entry (torch.compile(recompile_limit=...), block_compile_kwargs): torch
#   2.14 keeps dynamo / inductor config overrides per thread, and a checkpointed Block's recompute runs - and compiles
#   graphs of its own (the thread count is a guard) - in the autograd engine's thread, which never saw
#   raise_recompile_limit's global value (11-17, library/elementwise_compile.py).
#
# Cache entries = 2 (Block 0's input is bf16, Blocks 1+ see the fp32 residual; 1 under --anima_stream_fp32, where Block 0
# sees it too) x expert choices (TSM stage 1: n_core;
# LoKr / LoRA: 1) x checkpointing regimes (GC: no-grad forward + grad forward + backward; the un-checkpointed tiers:
# forward + backward) x bands (1 with --anima_block_compile_dynamic union). The recompile limit is raised accordingly.
# All Blocks share the entries (dynamo keys on the code object; the parameters are graph inputs).
# --anima_ckpt_nograd_merged (2026-11-14, anima_models.NoGradFirstPassCheckpointer) replaces the plain checkpoint's
# "grad forward twice" by a no-grad forward that reads the cached merged LoKr weights (graph inputs; lycoris_fast._CKPT_PASS
# == 1) and a grad forward for the recompute (_CKPT_PASS == 2): two more entries per Block dtype regime next to the plain
# grad graph the un-checkpointed tiers keep using. With --anima_ckpt_reuse_attn the first-pass graph returns the
# self-attention output and softmax_lse (a list argument it appends to) and the recompute graph takes them as inputs,
# their token axis marked like x's (_mark_dynamic).
# --anima_ckpt_skip_budget_by_tokens (2026-12-18) gives the un-checkpointed Blocks of a token tier an entry of their own
# (shared_skip_entry: another def, so another code object and dynamo cache) whose whole forward is traced under
# torch.autograd.graph.region_activation_memory_budget: the AOT partitioner then saves fewer of their activations and
# recomputes the cheap ones in backward, which is what lets more Blocks of that tier skip checkpointing in the same VRAM.
#
# The design follows sorryhyun/anima_lora (library/anima/models.py compile_blocks / _make_dynamic_seq_forward,
# library/datasets/buckets.py cluster_token_bands / band_for_seq, library/runtime/harness.py isolate_compile_cache),
# Copyright (c) 2026 Seunghyun Ji, MIT License - see THIRD_PARTY_NOTICES.md. Re-implemented for this fork's Block and
# LyCORIS modules.

from __future__ import annotations

import bisect
import contextlib
import hashlib
import inspect
import logging
import os
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import torch

logger = logging.getLogger(__name__)

DYNAMIC_MODES = ("union", "bands", "static")
VAE_SPATIAL_DOWNSCALE = 8  # pixels -> latents (library/qwen_image_autoencoder_kl.py)

_active = True  # pause() clears it: sampling / validation run the eager Block._forward
_warned_oob: set = set()

SOFT_MARKS_TORCH = (2, 14)  # from this torch the flash / xformers Block graphs also take soft marks


def default_soft_marks(attn_mode: Optional[str], version: Optional[str] = None) -> bool:
    """compile_blocks' soft_marks=None: soft (maybe_mark_dynamic) under attn_mode torch / SDPA, and under any attn_mode
    from torch 2.14. torch 2.14 + flash-attn 2.8.4 put a 4096 <= L guard into the Block graph that the strict union band
    (924..16384) refused with ConstraintViolationError at the first training step (2026-11-04); with soft marks dynamo
    keeps the guard and compiles a second graph for L < 4096. torch 2.7.1 keeps the strict range for flash / xformers."""
    from library.cuda_memory import torch_minor_version

    if attn_mode in (None, "torch", "sdpa"):
        return True
    return torch_minor_version(version) >= SOFT_MARKS_TORCH


@contextlib.contextmanager
def pause():
    """Run the eager Block._forward inside the block (sample images, validation): their resolutions and no-grad graphs
    would only add compile cache entries. Re-entrant."""
    global _active
    prev = _active
    _active = False
    try:
        yield
    finally:
        _active = prev


def is_active() -> bool:
    return _active


# ---------------------------------------------------------------------------------------------------------------------
# token bands
# ---------------------------------------------------------------------------------------------------------------------


def tokens_of_pixels(width: int, height: int, patch: int = 2) -> int:
    """DiT tokens of a width x height pixel bucket: ceil(latent / patch) per axis, latent = pixels / 8."""
    lh = -(-int(height) // VAE_SPATIAL_DOWNSCALE)
    lw = -(-int(width) // VAE_SPATIAL_DOWNSCALE)
    return (-(-lh // patch)) * (-(-lw // patch))


def cluster_token_bands(counts: Iterable[int], rel_gap: float = 0.10) -> List[Tuple[int, int]]:
    """Cluster a set of token counts into sorted (lo, hi) bands: split wherever the relative gap to the previous count
    exceeds rel_gap (one band per resolution tier for the usual 512 / 1024 / 1536 / 2048 buckets). [] for no counts."""
    ordered = sorted({int(c) for c in counts if int(c) > 0})
    if not ordered:
        return []
    bands: List[Tuple[int, int]] = []
    lo = prev = ordered[0]
    for c in ordered[1:]:
        if (c - prev) > rel_gap * prev:
            bands.append((lo, prev))
            lo = c
        prev = c
    bands.append((lo, prev))
    return bands


def band_for_seq(bands: Sequence[Tuple[int, int]], seq: int) -> Optional[Tuple[int, int]]:
    """The band containing seq, or None (bands sorted and non-overlapping)."""
    if not bands:
        return None
    i = bisect.bisect_right([b[0] for b in bands], seq) - 1
    if i < 0 or seq > bands[i][1]:
        return None
    return bands[i]


def union_band(bands: Sequence[Tuple[int, int]]) -> List[Tuple[int, int]]:
    """One band from the smallest to the largest count (one graph for every tier)."""
    if not bands:
        return []
    return [(min(b[0] for b in bands), max(b[1] for b in bands))]


def widen_band(band: Tuple[int, int], frac: float = 0.0, min_lo: int = 2) -> Tuple[int, int]:
    """Widen a band by frac on each side (mark_dynamic ranges are strict; a resolution outside every band runs an
    unmarked, static specialization). lo never drops below min_lo: dynamo treats 0 / 1 as special sizes."""
    lo, hi = band
    lo = max(min_lo, int(lo * (1.0 - frac)))
    hi = max(lo, int(-(-hi * (1.0 + frac) // 1)))
    return lo, hi


def token_counts_from_dataset_group(dataset_group: Any, patch: int = 2) -> List[int]:
    """The distinct DiT token counts of the buckets the dataset group's BucketManagers populate (pixel resos -> latents
    -> patches). A dataset without a bucket manager (or with resolution jitter, whose buckets are resampled per epoch)
    contributes its resolution / max_bucket_reso as a hint and is reported through the returned list being wider."""
    datasets = getattr(dataset_group, "datasets", None) or [dataset_group]
    counts: set = set()
    for ds in datasets:
        delegate = getattr(ds, "dreambooth_dataset_delegate", None)
        src = ds if delegate is None else delegate
        bm = getattr(src, "bucket_manager", None)
        resos = list(getattr(bm, "resos", []) or []) if bm is not None else []
        for reso in resos:
            w, h = int(reso[0]), int(reso[1])
            counts.add(tokens_of_pixels(w, h, patch))
        if getattr(src, "has_resolution_jitter", False):
            # the jittered buckets are resampled every epoch: cover the configured range with its corners
            lo_reso = getattr(src, "min_bucket_reso", None)
            hi_reso = getattr(src, "max_bucket_reso", None)
            if lo_reso:
                counts.add(tokens_of_pixels(int(lo_reso), int(lo_reso), patch))
            if hi_reso:
                counts.add(tokens_of_pixels(int(hi_reso), int(hi_reso), patch))
        if not resos:
            reso = getattr(src, "resolution", None)
            if reso:
                counts.add(tokens_of_pixels(int(reso[0]), int(reso[1]), patch))
    return sorted(counts)


def plan_bands(counts: Iterable[int], mode: str = "union", widen: float = 0.0) -> List[Tuple[int, int]]:
    """The mark_dynamic bands for a token-count set under --anima_block_compile_dynamic: "union" (one band, one graph),
    "bands" (one tight band per tier), "static" ([]: no marks, one graph per distinct token count)."""
    if mode not in DYNAMIC_MODES:
        raise ValueError(f"--anima_block_compile_dynamic must be one of {DYNAMIC_MODES}, got {mode!r}")
    if mode == "static":
        return []
    bands = cluster_token_bands(counts)
    if mode == "union":
        bands = union_band(bands)
    return [widen_band(b, widen) for b in bands]


# ---------------------------------------------------------------------------------------------------------------------
# compile
# ---------------------------------------------------------------------------------------------------------------------

_ROPE_ARG_INDEX = 4  # Block._forward(x, emb, crossattn, attn_params, use_fp32, rope_cos_sin, ...) after binding


def _rope_of(args: tuple, kwargs: dict):
    if "rope_cos_sin" in kwargs:
        return kwargs["rope_cos_sin"]
    return args[_ROPE_ARG_INDEX] if len(args) > _ROPE_ARG_INDEX else None


_CROSSATTN_ARG_INDEX = 1  # Block._forward(x, emb, crossattn_emb, ...) after binding
INFERENCE_CROSSATTN_MIN_TOKENS = 512  # = anima_models.INFERENCE_CROSSATTN_MIN_TOKENS (no import: anima_models is the caller)


def _crossattn_of(args: tuple, kwargs: dict):
    if "crossattn_emb" in kwargs:
        return kwargs["crossattn_emb"]
    return args[_CROSSATTN_ARG_INDEX] if len(args) > _CROSSATTN_ARG_INDEX else None


def _mark_long_crossattn_dynamic(anima: torch.nn.Module, args: tuple, kwargs: dict) -> None:
    """--anima_crossattn_like_inference: the context is 512 rows for most captions, the caption's own length above that
    (anima_models.fit_crossattn_like_inference). torch.compile runs with dynamic=False, so every new long length would be
    a recompile of its own; the 512 graph stays static and the first long caption compiles one graph whose context length
    is dynamic (soft mark), shared by every later long caption. Off: the context is always --t5_max_token_length rows."""
    if not getattr(anima, "crossattn_like_inference", False):
        return
    context = _crossattn_of(args, kwargs)
    if isinstance(context, torch.Tensor) and context.dim() == 3 and context.shape[1] != INFERENCE_CROSSATTN_MIN_TOKENS:
        torch._dynamo.maybe_mark_dynamic(context, 1)


def _mark_dynamic(x: torch.Tensor, rope, bands: Sequence[Tuple[int, int]], soft: bool, attn_reuse=None) -> None:
    """Mark the token axis (dim 2 of the fake-5D x, dim 0 of each RoPE table) dynamic for the band containing it.
    attn_reuse: --anima_ckpt_reuse_attn's stored self-attention (out (B, L, heads, head_dim), softmax_lse (B, heads, L))
    handed to a recompute: their token axis is marked the same way, or every token count would compile its own graph."""
    seq = int(x.shape[2])
    band = band_for_seq(bands, seq)
    if band is None:
        if seq not in _warned_oob:
            _warned_oob.add(seq)
            logger.warning(f"block compile: {seq} tokens is outside every compiled band {list(bands)}; this resolution"
                           " runs a static (unmarked) specialization of its own")
        return
    if soft:
        torch._dynamo.maybe_mark_dynamic(x, 2)
        if rope is not None:
            torch._dynamo.maybe_mark_dynamic(rope[0], 0)
            torch._dynamo.maybe_mark_dynamic(rope[1], 0)
        if attn_reuse is not None:
            torch._dynamo.maybe_mark_dynamic(attn_reuse[0], 1)
            torch._dynamo.maybe_mark_dynamic(attn_reuse[1], 2)
    else:
        lo, hi = band
        torch._dynamo.mark_dynamic(x, 2, min=lo, max=hi)
        if rope is not None:
            torch._dynamo.mark_dynamic(rope[0], 0, min=lo, max=hi)
            torch._dynamo.mark_dynamic(rope[1], 0, min=lo, max=hi)
        if attn_reuse is not None:
            torch._dynamo.mark_dynamic(attn_reuse[0], 1, min=lo, max=hi)
            torch._dynamo.mark_dynamic(attn_reuse[1], 2, min=lo, max=hi)


class CompiledBlocks:
    """What compile_blocks installed: the original `_forward`s (restore() puts them back) and counters."""

    def __init__(self):
        self.originals: List[Tuple[torch.nn.Module, str, Callable]] = []
        self.bands: List[Tuple[int, int]] = []
        self.compiled_calls = 0
        self.eager_calls = 0
        self.skip_budget = 1.0  # set_skip_budget: this micro-step's budget for the un-checkpointed Blocks (1.0 = off)
        self.budget_calls = 0  # the compiled calls that took the budgeted entry
        self.unbudgeted_calls = 0  # ... of which dynamo ran as plain Python (shared_skip_entry): no budget applied

    def restore(self) -> None:
        for block, name, fn in self.originals:
            if name in block.__dict__:
                del block.__dict__[name]  # the class method shows through again
        self.originals.clear()


def raise_recompile_limit(limit: int) -> int:
    """torch._dynamo.config.recompile_limit (alias cache_size_limit) and the accumulated limit, never lowered."""
    cfg = torch._dynamo.config
    target = max(int(getattr(cfg, "recompile_limit", 8)), int(limit))
    cfg.recompile_limit = target
    try:
        cfg.cache_size_limit = target  # the alias (older name; kept in sync for anything reading it)
    except Exception:  # noqa: BLE001 - alias may be read-only in a future torch
        pass
    try:
        cfg.accumulated_recompile_limit = max(int(getattr(cfg, "accumulated_recompile_limit", 256)), 4 * target)
    except Exception:  # noqa: BLE001
        pass
    return target


# torch >= 2.14: torch.compile(recompile_limit=...), a per-region limit that holds in every thread
REGION_RECOMPILE_LIMIT = "recompile_limit" in inspect.signature(torch.compile).parameters


def needs_full_recompute(backend) -> bool:
    """Eager FX graphs (also CompileCounter) enter autocast inside the graph.

    A non-reentrant checkpoint can stop the graph after the last saved tensor,
    before its autocast exit. AOTAutograd backends handle that scope at trace
    time, so keep their normal early stop. Treat custom backends conservatively.
    """
    return backend == "eager" or callable(backend)


def block_compile_kwargs(backend: str, mode: Optional[str], recompile_limit: int) -> Dict[str, Any]:
    """torch.compile arguments of the Block entries (compile_blocks, moss.block_compile.compile_moss_blocks).

    torch 2.14 keeps torch._dynamo / torch._inductor config overrides per thread (ContextVar): raise_recompile_limit's
    value, set in the main thread, is not seen by the autograd engine's thread, where the gradient-checkpoint recomputes
    run and compile graphs of their own (its thread count differs: a guard). There the default limit 8 applied, and a
    recompute past it ran eager beside a compiled first pass. The per-region limit is checked in whichever thread
    compiles; raise_recompile_limit stays for torch without the argument. The block compilers set no inductor config
    (`mode` already travels with the entry), so there are no `options` to pass.
    accumulated_recompile_limit stays per thread (256 in the autograd thread) and has no per-region argument. dynamo
    counts it over all entries of the code object; the entry's cache entries hold no ID-matched object, so the per-region
    count is that same total and the per-region limit is reached first while it is <= 256 (128 / 64 by default)."""
    kwargs: Dict[str, Any] = {"backend": backend, "dynamic": False}
    if mode:
        kwargs["mode"] = mode
    if REGION_RECOMPILE_LIMIT:
        kwargs["recompile_limit"] = int(recompile_limit)
    return kwargs


def compile_signature(bands: Sequence[Tuple[int, int]], backend: str, mode: Optional[str], dynamic: str,
                      stream_fp32: bool = False, skip_budgets: Sequence[float] = ()) -> str:
    signature = f"torch={torch.__version__};backend={backend};mode={mode or None};dynamic={dynamic};bands={list(bands)}"
    if stream_fp32:
        signature += ";stream=fp32"
    budgets = active_skip_budgets(skip_budgets)
    return f"{signature};skip_budget={budgets}" if budgets else signature


def isolate_inductor_cache(signature: str) -> str:
    """Route this process's inductor / Triton compile caches to a per-signature subdirectory of the default cache dir
    (TORCHINDUCTOR_CACHE_DIR; must run before the first torch.compile trace). Returns the directory."""
    base = os.environ.get("TORCHINDUCTOR_CACHE_DIR")
    if not base:
        try:
            from torch._inductor.runtime.cache_dir_utils import default_cache_dir

            base = default_cache_dir()
        except Exception:  # noqa: BLE001 - torch internals move across versions
            import getpass
            import tempfile

            base = os.path.join(tempfile.gettempdir(), f"torchinductor_{getpass.getuser()}")
    elif os.path.basename(base).startswith("anima-blocks-"):
        base = os.path.dirname(base)  # a second compile_blocks in the process: do not nest
    digest = hashlib.sha1(signature.encode("utf-8")).hexdigest()[:16]
    target = os.path.join(base, f"anima-blocks-{digest}")
    os.environ["TORCHINDUCTOR_CACHE_DIR"] = target
    return target


def apply_activation_memory_budget(budget: float, gradient_checkpointing: bool) -> bool:
    """torch._functorch.config.activation_memory_budget (< 1.0: the AOT partitioner recomputes the cheapest intermediates
    in backward instead of saving them). Only for runs without gradient checkpointing: with it the recompute pass can pick
    a different graph than the forward (pytorch #166926), and checkpointing already minimises the saved set. Returns
    whether it was applied."""
    if budget >= 1.0:
        return False
    if gradient_checkpointing:
        logger.info("--anima_activation_memory_budget ignored: not applied under gradient checkpointing")
        return False
    import torch._functorch.config as functorch_config

    functorch_config.activation_memory_budget = float(budget)
    logger.info(f"block compile: torch._functorch.config.activation_memory_budget = {budget:g}")
    return True


def active_skip_budgets(budgets: Iterable[float]) -> List[float]:
    """The distinct budgets below 1.0 (1.0 = the default partition: no budgeted entry), ascending."""
    return sorted({float(b) for b in budgets if float(b) < 1.0})


def region_budget_available() -> bool:
    """torch.autograd.graph.region_activation_memory_budget (a torch 2.14 prototype): the per-graph budget the
    un-checkpointed Blocks' entry is traced under."""
    return hasattr(torch.autograd.graph, "region_activation_memory_budget")


def set_skip_budget(anima: torch.nn.Module, budget: float) -> None:
    """This micro-step's activation memory budget for the un-checkpointed Blocks (--anima_ckpt_skip_budget_by_tokens; the
    trainer calls it before every training forward, whether or not the tier's skip count changed). 1.0 = off. Nothing
    without block compile."""
    state = getattr(anima, "_block_compile_state", None)
    if state is not None:
        state.skip_budget = float(budget)


def compile_blocks(
    anima: torch.nn.Module,
    *,
    bands: Sequence[Tuple[int, int]],
    backend: str = "inductor",
    mode: Optional[str] = None,
    dynamic: str = "union",
    recompile_limit: int = 128,
    soft_marks: Optional[bool] = None,
    skip_call: Optional[Callable[[], bool]] = None,
    isolate_cache: bool = True,
    stream_fp32: bool = False,
    skip_budgets: Sequence[float] = (),
) -> CompiledBlocks:
    """torch.compile every Block's `_forward` of `anima`; the model flattens its token grid to the fake-5D layout around
    the Block loop from now on (anima._block_compile). `_forward_hoisted` (the ADALN_HOIST entry of a checkpointed Block)
    is left eager: it only forwards to `self._forward`, i.e. to the compiled wrapper - compiled itself, its trace reached
    that wrapper's mark_dynamic ("Attempt to trace forbidden callable") at the first checkpointed call. Call AFTER the
    network's apply_to and weight loading (the compiled graph traces the patched Linear forwards). `bands`:
    plan_bands() output ([]: static). `soft_marks`: None = default_soft_marks() (soft under attn_mode "torch" / SDPA
    and under any attn_mode from torch 2.14, strict otherwise).
    `skip_call()`: when it returns True the call runs the eager `_forward` (a mixed-timestep TSM chunk).
    `stream_fp32`: --anima_stream_fp32, a compile cache of its own.
    `skip_budgets`: the budgets set_skip_budget will be given (--anima_ckpt_skip_budget_by_tokens): any below 1.0 needs
    region_budget_available() and takes a compile cache of its own."""
    if dynamic not in DYNAMIC_MODES:
        raise ValueError(f"dynamic must be one of {DYNAMIC_MODES}, got {dynamic!r}")
    bands = [tuple(int(v) for v in b) for b in bands] if dynamic != "static" else []
    skip_budgets = active_skip_budgets(skip_budgets)
    if skip_budgets and not region_budget_available():
        raise ValueError("a skip-block activation budget needs torch.autograd.graph.region_activation_memory_budget"
                         f" (torch >= 2.14), this is torch {torch.__version__}")
    if skip_budgets and backend == "eager":
        raise ValueError("a skip-block activation budget needs a backend that splits the graph into forward and backward"
                         " (inductor, aot_eager): the eager backend has no partitioner, the budget would do nothing")
    if soft_marks is None:
        soft_marks = default_soft_marks(getattr(anima, "attn_mode", "torch"))
    limit = raise_recompile_limit(recompile_limit)
    if isolate_cache and backend == "inductor":
        cache_dir = isolate_inductor_cache(compile_signature(bands, backend, mode, dynamic, stream_fp32, skip_budgets))
        logger.info(f"block compile: inductor cache dir {cache_dir}")
    kwargs = block_compile_kwargs(backend, mode, limit)
    state = CompiledBlocks()
    state.bands = list(bands)

    entries: Dict[Any, Callable] = {}

    def shared_entry(fn: Callable) -> Callable:
        """The compiled entry for the class function `fn`, made once and called with the Block as an argument. dynamo
        keys its cache on the entry's code object and guards a closure cell by identity: an entry closing over each
        Block's bound _forward gave every Block cache entries of its own (28 graphs per regime on Anima 2.9B instead of
        2, past the recompile limit, then the rest eager); over the class function, which is one object for every Block,
        the Blocks share the entries again (their parameters are graph inputs)."""
        compiled = entries.get(fn)
        if compiled is None:

            def entry(autocast_enabled: bool, autocast_dtype: torch.dtype, block_: torch.nn.Module, x, *args, **kw):
                # the caller's autocast state, re-entered INSIDE the graph (see wrapped): the forward traces as before
                with torch.autocast(device_type=x.device.type, dtype=autocast_dtype, enabled=autocast_enabled):
                    return fn(block_, x, *args, **kw)

            compiled = entries[fn] = torch.compile(entry, **kwargs)
        return compiled

    skip_entries: Dict[Any, Callable] = {}

    def shared_skip_entry(fn: Callable, budget: float) -> Callable:
        """shared_entry for an un-checkpointed Block under an activation memory budget: the same forward, traced whole
        under torch.autograd.graph.region_activation_memory_budget (the partitioner takes one budget per graph and
        refuses a forward op outside the region, so the region is the outermost context). A def of its own on purpose:
        dynamo keys its cache on the code object and has no guard on the budget, so a second torch.compile of `entry`
        would be served the graphs partitioned at 1.0. The entries of two budgets share this code object and are told
        apart by the guards on their closure cells.
        The region call raises outside a compiled region, and dynamo runs this frame as plain Python past its recompile
        limit and after a graph break inside the region (it cannot resume there; --split_attn has one per attention
        call): the is_compiling() test (True while dynamo traces) keeps those calls running, without a budget, as
        `entry` runs eager there. They are counted and warned about once."""
        compiled = skip_entries.get((fn, budget))
        if compiled is None:
            region = torch.autograd.graph.region_activation_memory_budget

            def unbudgeted():
                if not state.unbudgeted_calls:
                    logger.warning(
                        f"block compile: dynamo ran a Block of the activation memory budget {budget:g} as plain Python"
                        " (past --anima_block_compile_recompile_limit, or a graph break in the Block): from here such"
                        " calls keep every activation, the budget is NOT applied to them and the VRAM of that tier can"
                        " grow / 이 블록 호출에는 activation 예산이 적용되지 않습니다(재컴파일 한도 초과 또는 그래프 끊김)")
                state.unbudgeted_calls += 1

            def entry_skip(autocast_enabled: bool, autocast_dtype: torch.dtype, block_: torch.nn.Module, x, *args, **kw):
                if torch.compiler.is_compiling():
                    with region(budget):
                        with torch.autocast(device_type=x.device.type, dtype=autocast_dtype, enabled=autocast_enabled):
                            return fn(block_, x, *args, **kw)
                unbudgeted()
                with torch.autocast(device_type=x.device.type, dtype=autocast_dtype, enabled=autocast_enabled):
                    return fn(block_, x, *args, **kw)

            compiled = skip_entries[(fn, budget)] = torch.compile(entry_skip, **kwargs)
        return compiled

    def make(block: torch.nn.Module, name: str):
        orig = getattr(block, name)  # the bound class method (the eager calls)
        fn = getattr(orig, "__func__", None) if getattr(orig, "__self__", None) is block else None
        if fn is not None:
            compiled = shared_entry(fn)

            def call(enabled, dtype, x, *args, **kw):
                # an un-checkpointed training forward under this micro-step's budget. The Block's own flag is the test,
                # grad mode alone is not: the plain / cpu-offload checkpoint runs a checkpointed Block's first pass and
                # its recompute in grad mode too (only the unsloth / no-grad-node first pass is no-grad), and a budget
                # there is the pytorch #166926 case. An instance-level _forward (the else branch) has no budgeted entry
                budget = state.skip_budget
                if budget < 1.0 and torch.is_grad_enabled() and not getattr(block, "gradient_checkpointing", False):
                    state.budget_calls += 1
                    return shared_skip_entry(fn, budget)(enabled, dtype, block, x, *args, **kw)
                return compiled(enabled, dtype, block, x, *args, **kw)

        else:  # not a bound method of the Block (an instance-level replacement): its own entry, closing over it

            def entry_one(autocast_enabled: bool, autocast_dtype: torch.dtype, x, *args, **kw):
                with torch.autocast(device_type=x.device.type, dtype=autocast_dtype, enabled=autocast_enabled):
                    return orig(x, *args, **kw)

            call = torch.compile(entry_one, **kwargs)

        def wrapped(x, *args, **kw):
            # a training forward: the Block in train mode (with gradient checkpointing the trainer keeps the DiT in train
            # mode; the unsloth checkpointer's forward runs under no_grad) or grad enabled (without checkpointing the
            # trainer puts the DiT in eval mode for training too). Validation (eval, no_grad) and sampling (pause()) run
            # the eager _forward.
            if not (_active and (block.training or torch.is_grad_enabled())) or (skip_call is not None and skip_call()):
                state.eager_calls += 1
                return orig(x, *args, **kw)
            if bands and x.dim() == 5:
                _mark_dynamic(x, _rope_of(args, kw), bands, soft_marks, kw.get("attn_reuse"))
            _mark_long_crossattn_dynamic(anima, args, kw)
            state.compiled_calls += 1
            dev = x.device.type
            # Autocast OFF around the compiled call, the state handed to the graph as arguments: AOTAutograd traces the
            # BACKWARD under the autocast state in force when the graph is first called, and the trainer calls the Blocks
            # inside accelerator.autocast(). Every fp32 matmul of the backward - the Block's fp32 region (the adaLN
            # modulations run with autocast disabled) and the adapters' own fp32 math (LoHa's dense delta, BOFT's
            # rotation) - would then be autocast to bf16, where eager's autograd engine runs the backward with autocast
            # off. With the entry state off, the forward is identical (entry re-enters it) and the traced backward
            # computes in the saved tensors' dtypes, as eager does.
            enabled, dtype = torch.is_autocast_enabled(dev), torch.get_autocast_dtype(dev)  # read BEFORE disabling
            with torch.autocast(device_type=dev, enabled=False):
                return call(enabled, dtype, x, *args, **kw)

        wrapped.__name__ = f"compiled_{name}"
        wrapped.__wrapped__ = orig
        wrapped._checkpoint_full_recompute = needs_full_recompute(backend)
        return wrapped

    for block in anima.blocks:
        state.originals.append((block, "_forward", block._forward))
        block._forward = make(block, "_forward")
    anima._block_compile = True
    anima._block_compile_state = state
    logger.info(f"block compile: {len(anima.blocks)} Blocks, backend={backend}, mode={mode or 'default'}, dynamic={dynamic}"
                f" bands={bands or 'static'}, soft_marks={soft_marks}, recompile_limit={limit}")
    return state


def restore_blocks(anima: torch.nn.Module) -> None:
    state = getattr(anima, "_block_compile_state", None)
    if state is not None:
        state.restore()
    anima._block_compile = False
    anima._block_compile_state = None
