# Anima Model Architecture
# Original code: NVIDIA CORPORATION & AFFILIATES, licensed under Apache-2.0

import contextlib
import inspect
import math
import re
from collections import OrderedDict
from typing import Any, Optional, Tuple

import torch
from einops.layers.torch import Rearrange
from torch import nn
import torch.nn.functional as F

from torch.utils.checkpoint import checkpoint as torch_checkpoint

from library import custom_offloading_utils, attention, lycoris_fast
from library.elementwise_compile import ElementwiseChains


_CHECKPOINT_HAS_EARLY_STOP = "early_stop" in inspect.signature(torch_checkpoint).parameters


def checkpoint_block(block, checkpoint, function, *args):
    """Finish an eager FX graph's autocast scope so cached weights expire between steps.

    Check the block entry even when the call goes through an AdaLN or CPU-offload
    wrapper. Only the non-reentrant checkpoint can interrupt recomputation.
    """
    if getattr(block._forward, "_checkpoint_full_recompute", False):
        if _CHECKPOINT_HAS_EARLY_STOP:
            return checkpoint(function, *args, use_reentrant=False, early_stop=False)
        # Older torch only exposes the scoped setting during the original forward.
        with torch.utils.checkpoint.set_checkpoint_early_stop(False):
            return checkpoint(function, *args, use_reentrant=False)
    return checkpoint(function, *args, use_reentrant=False)


def to_device(x, device):
    if isinstance(x, torch.Tensor):
        return x.to(device)
    elif isinstance(x, (list, tuple)):
        return type(x)(to_device(elem, device) for elem in x)
    elif isinstance(x, dict):
        return {k: to_device(v, device) for k, v in x.items()}
    else:
        return x


def to_cpu(x):
    if isinstance(x, torch.Tensor):
        return x.cpu()
    elif isinstance(x, (list, tuple)):
        return [to_cpu(elem) for elem in x]
    elif isinstance(x, dict):
        return {k: to_cpu(v) for k, v in x.items()}
    else:
        return x

# Unsloth Offloaded Gradient Checkpointing
# Based on Unsloth Zoo by Daniel Han-Chen & the Unsloth team
try:
    from deepspeed.runtime.activation_checkpointing.checkpointing import detach_variable
except ImportError:
    def detach_variable(inputs, device=None):
        """Detach tensors from computation graph, optionally moving to a device.

        Reimplementation of deepspeed.runtime.activation_checkpointing.checkpointing.detach_variable
        for environments without DeepSpeed installed.
        """
        if isinstance(inputs, tuple):
            out = []
            for inp in inputs:
                if not isinstance(inp, torch.Tensor):
                    out.append(inp)
                    continue
                requires_grad = inp.requires_grad
                if device is not None:
                    x = inp.to(device=device)
                else:
                    x = inp
                x = x.detach()
                x.requires_grad = requires_grad
                out.append(x)
            return tuple(out)
        else:
            raise RuntimeError(
                "Only tuple of tensors is supported. Got Unsupported input type: ",
                type(inputs).__name__,
            )


def _cuda_rng_devices(*args) -> list:
    """Indices of the CUDA devices holding the tensors in args (looks one level into tuples, e.g. rope_cos_sin)."""
    devices = set()
    for arg in args:
        for t in arg if isinstance(arg, (tuple, list)) else (arg,):
            if isinstance(t, torch.Tensor) and t.is_cuda:
                devices.add(t.get_device())
    return sorted(devices)


class UnslothOffloadedGradientCheckpointer(torch.autograd.Function):
    """Saves VRAM by offloading activations to CPU RAM using non-blocking transfers.

    Compared to standard cpu_offload_checkpointing which uses blocking transfers,
    this uses non_blocking=True to hide CPU<->GPU transfer latency behind compute.

    Like torch.utils.checkpoint (preserve_rng_state=True), the recomputation in backward replays the RNG states of the
    forward pass, so dropout masks (nn.Dropout, LyCORIS dropout / rank_dropout / module_dropout) match the ones the
    loss saw, and leaves the caller's RNG streams where they were.
    """

    @staticmethod
    @torch.amp.custom_fwd(device_type="cuda")
    def forward(ctx, forward_function, hidden_states, *args):
        # Remember the original device for backward pass (multi-GPU support)
        ctx.input_device = hidden_states.device
        # RNG states the block starts from: CPU always, CUDA only for the devices the inputs are on (none on CPU inputs)
        ctx.cpu_rng_state = torch.get_rng_state()
        ctx.cuda_rng_devices = _cuda_rng_devices(hidden_states, *args)
        ctx.cuda_rng_states = [torch.cuda.get_rng_state(d) for d in ctx.cuda_rng_devices]
        saved_hidden_states = hidden_states.to("cpu", non_blocking=True)
        with torch.no_grad():
            output = forward_function(hidden_states, *args)
        ctx.save_for_backward(saved_hidden_states)
        ctx.forward_function = forward_function
        # NOTE: args stored directly on ctx (not via save_for_backward) because
        # the training loop holds references to these tensors, preventing GC.
        # Using save_for_backward for all args would add complexity for no benefit.
        ctx.args = args
        return output

    @staticmethod
    @torch.amp.custom_bwd(device_type="cuda")
    def backward(ctx, *grads):
        (hidden_states,) = ctx.saved_tensors
        hidden_states = hidden_states.to(ctx.input_device, non_blocking=True).detach()
        hidden_states.requires_grad_(True)
        args = detach_variable(ctx.args)
        inputs = (hidden_states,) + args
        # Replay the forward's RNG states; fork_rng gives the caller its own back, so backward draws no random numbers
        with torch.random.fork_rng(devices=ctx.cuda_rng_devices):
            torch.set_rng_state(ctx.cpu_rng_state)
            for device, state in zip(ctx.cuda_rng_devices, ctx.cuda_rng_states):
                torch.cuda.set_rng_state(state, device)
            with torch.enable_grad():
                outputs = ctx.forward_function(*inputs)

        output_tensors = []
        grad_tensors = []
        for out, grad in zip(
            outputs if isinstance(outputs, tuple) else (outputs,), grads if isinstance(grads, tuple) else (grads,)
        ):
            if isinstance(out, torch.Tensor) and out.requires_grad:
                output_tensors.append(out)
                grad_tensors.append(grad)
        torch.autograd.backward(output_tensors, grad_tensors)
        return (None,) + tuple(inp.grad if isinstance(inp, torch.Tensor) else None for inp in inputs)


@torch._disable_dynamo
def unsloth_checkpoint(function, *args):
    """Wrapper for UnslothOffloadedGradientCheckpointer."""
    return UnslothOffloadedGradientCheckpointer.apply(function, *args)


# ---- no-grad first pass on the device (--anima_ckpt_nograd_merged, --anima_ckpt_reuse_attn; 2026-11-14, off by default) --
# torch_checkpoint(use_reentrant=False) runs a checkpointed Block's forward twice in GRAD mode (the first pass records the
# autograd graph and drops its saved tensors, the recompute in backward fills them again) and then the backward. Measured
# 2026-11-14 on Anima 2.9B (LoKr factor 4 + DoRA, fp16, per-block compile, batch 1 x accumulation 10): a 2048-tier
# micro-step ~3.9 s, 1536 ~1.9 s, and the merged LoKr+DoRA weights (2.77B elements) rebuilt on both passes.
# CKPT_NOGRAD_MERGED: Block.forward's plain checkpoint (no offload) becomes NoGradFirstPassCheckpointer - the Unsloth
#   checkpointer without the CPU copy: the first pass under no_grad (no graph, nothing saved), the Block input kept on the
#   device, and the recompute + backward inside this node's backward. Same ops on the same values in both passes, the
#   forward's RNG states replayed for the recompute and the forward's autocast state re-entered for it (the inner backward
#   runs in the engine's own state, as the Block's nodes did), so outputs and gradients are the plain checkpoint's - with
#   one exception: a tensor that enters several Blocks from outside (emb / adaln_lora from t_embedder, and crossattn_emb,
#   which the trainer marks requires_grad under gradient checkpointing) gets one gradient per Block from this node, the
#   Block's uses summed first in that tensor's dtype (fp16 / bf16 for crossattn_emb), where the plain checkpoint sums
#   every use flat. Rounding-level, and it only reaches trained weights when t_embedder, llm_adapter or the text encoder
#   is trained (the trainer warns at start-up for each of the three); the Blocks' LoKr / DoRA gradients are
#   bit-identical. In the first pass the Block's attention / MLP LoKr modules read a merged weight built once per
#   optimizer step (lycoris_fast "checkpoint merged-weight cache"). AdaLN modulation Linears are not cached.
#   They follow the caller's bf16 autocast unless the fp32 stream requests full precision.
# CKPT_REUSE_ATTN (needs CKPT_NOGRAD_MERGED): the first pass keeps the self-attention's flash output and softmax_lse, the
#   recompute returns them instead of running the flash forward kernel again (library/attention.py _FlashReuse). They are
#   dropped as soon as the Block's backward has run (2048 tier: ~68 MB per checkpointed Block until then).
# Both off (the defaults): Block.forward and Block._forward run exactly as before.
CKPT_NOGRAD_MERGED = False
CKPT_REUSE_ATTN = False
# A list switches the check on (tests, the GPU harness): each backward appends max |recompute output - first-pass output|
# of its Block, 0.0 when the two passes agree bit for bit. Costs a copy of the output and a host sync per Block.
CKPT_RECOMPUTE_DIFFS: Optional[list] = None


def _ckpt_cached_lokrs(block: nn.Module) -> list:
    """The Block's LoKr modules that the first pass serves from the merged-weight cache: those on the attention and MLP
    Linears. Found once per Block and kept (the network is applied before the first training forward); an empty result
    is looked up again on the next call, so a Block seen before its network was applied is not left without a cache."""
    lokrs = block.__dict__.get("_ckpt_lokrs")
    if not lokrs:
        linears = [m for name, m in block.named_modules()
                   if isinstance(m, nn.Linear) and not name.startswith("adaln_modulation")]
        lokrs = block.__dict__["_ckpt_lokrs"] = lycoris_fast.ckpt_merged_modules(block, linears)
    return lokrs


class NoGradFirstPassCheckpointer(torch.autograd.Function):
    """Gradient checkpoint of one Block with a no-grad first pass on the device (see the section comment above).

    forward(forward_function, block, hidden_states, *args): hidden_states must require grad (Block.forward checks; the
    trainer marks the noisy input when checkpointing), the other tensor arguments get gradients when they require them.
    """

    @staticmethod
    def forward(ctx, forward_function, block, hidden_states, *args):
        device_type = hidden_states.device.type
        # what the recompute must see again: autocast (the engine runs backward without it) and the RNG streams
        ctx.autocast = (device_type, torch.is_autocast_enabled(device_type), torch.get_autocast_dtype(device_type),
                        torch.is_autocast_enabled("cpu"), torch.get_autocast_dtype("cpu"))
        ctx.cpu_rng_state = torch.get_rng_state()
        ctx.cuda_rng_devices = _cuda_rng_devices(hidden_states, *args)
        ctx.cuda_rng_states = [torch.cuda.get_rng_state(d) for d in ctx.cuda_rng_devices]
        ctx.lokrs = _ckpt_cached_lokrs(block)
        ctx.merged_keys = lycoris_fast.ckpt_merged_refresh(ctx.lokrs, ctx.autocast[2]) if ctx.autocast[1] else None
        stash = [] if CKPT_REUSE_ATTN else None
        kwargs = {} if stash is None else {"attn_stash": stash}
        with torch.no_grad(), lycoris_fast.ckpt_pass(1 if ctx.merged_keys is not None else 0):
            output = forward_function(hidden_states, *args, **kwargs)
        ctx.attn_reuse = tuple(stash) if stash else None  # (out, softmax_lse) of the self-attention, or nothing stored
        ctx.save_for_backward(hidden_states)
        ctx.forward_function = forward_function
        ctx.args = args  # like the Unsloth checkpointer: the caller's loop holds these anyway
        if CKPT_RECOMPUTE_DIFFS is not None:
            ctx.first_output = output.detach().clone()
        return output

    @staticmethod
    def backward(ctx, grad_output):
        (hidden_states,) = ctx.saved_tensors
        inputs = detach_variable((hidden_states,) + ctx.args)  # detached, each with its own requires_grad
        device_type, enabled, dtype, cpu_enabled, cpu_dtype = ctx.autocast
        # The cached weights (and with them the stored attention output) are only valid for the parameters the first pass
        # read. Nothing changes them between a forward and its backward in the trainer; if something did, recompute plainly.
        current = ctx.merged_keys is None or lycoris_fast.ckpt_merged_current(ctx.lokrs, ctx.merged_keys, dtype)
        reuse, ctx.attn_reuse = (ctx.attn_reuse if current else None), None  # from here the recompute graph holds them
        kwargs = {} if reuse is None else {"attn_reuse": reuse}
        # Replay the forward's RNG states; fork_rng gives the caller its own back, so backward draws no random numbers
        with torch.random.fork_rng(devices=ctx.cuda_rng_devices):
            torch.set_rng_state(ctx.cpu_rng_state)
            for device, state in zip(ctx.cuda_rng_devices, ctx.cuda_rng_states):
                torch.cuda.set_rng_state(state, device)
            with torch.enable_grad(), torch.autocast(device_type, dtype=dtype, enabled=enabled), \
                    torch.autocast("cpu", dtype=cpu_dtype, enabled=cpu_enabled), \
                    lycoris_fast.ckpt_pass(2 if current and ctx.merged_keys is not None else 0):
                output = ctx.forward_function(*inputs, **kwargs)
        del reuse, kwargs
        if CKPT_RECOMPUTE_DIFFS is not None:
            CKPT_RECOMPUTE_DIFFS.append(float((output.detach().float() - ctx.first_output.float()).abs().max()))
            ctx.first_output = None
        if output.requires_grad:  # nothing trainable inside and no grad-bearing input reaches the output otherwise
            torch.autograd.backward(output, grad_output)
        return (None, None) + tuple(inp.grad if isinstance(inp, torch.Tensor) else None for inp in inputs)


@torch._disable_dynamo
def nograd_checkpoint(function, block, *args):
    """Wrapper for NoGradFirstPassCheckpointer."""
    return NoGradFirstPassCheckpointer.apply(function, block, *args)


from .utils import setup_logging

setup_logging()
import logging

logger = logging.getLogger(__name__)


# Utility functions: RoPE for DiT
def _rotate_half(x: torch.Tensor, interleaved: bool) -> torch.Tensor:
    if not interleaved:
        x1, x2 = torch.chunk(x, 2, dim=-1)
        return torch.cat((-x2, x1), dim=-1)
    x1 = x[:, :, :, ::2]
    x2 = x[:, :, :, 1::2]
    x_new = torch.stack((-x2, x1), dim=-1)
    return x_new.view(x_new.shape[0], x_new.shape[1], x_new.shape[2], -1)


def apply_rotary_pos_emb_qk(
    q: torch.Tensor,
    k: torch.Tensor,
    rope_cos_sin: tuple[torch.Tensor, torch.Tensor],
    tensor_format: str = "sbhd",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply RoPE to q and k using precomputed (cos, sin) tensors."""
    cos_, sin_ = rope_cos_sin
    max_seq_len = cos_.shape[0]
    cur_seq_len = q.shape[1] if tensor_format == "bshd" else q.shape[0]

    assert cur_seq_len <= max_seq_len, (
        f"Rotary Embeddings only supported up to {max_seq_len} sequence length!"
    )
    cos_ = cos_[:cur_seq_len]
    sin_ = sin_[:cur_seq_len]

    if tensor_format == "bshd":
        cos_ = cos_.transpose(0, 1)
        sin_ = sin_.transpose(0, 1)

    rot_dim = cos_.shape[-1]

    cos_q = cos_.to(q.dtype)
    sin_q = sin_.to(q.dtype)
    q_rot = q[..., :rot_dim]
    q_emb = (q_rot * cos_q) + (_rotate_half(q_rot, False) * sin_q)
    q = q_emb if rot_dim == q.shape[-1] else torch.cat((q_emb, q[..., rot_dim:]), dim=-1)

    cos_k = cos_q if k.dtype == q.dtype else cos_.to(k.dtype)
    sin_k = sin_q if k.dtype == q.dtype else sin_.to(k.dtype)
    k_rot = k[..., :rot_dim]
    k_emb = (k_rot * cos_k) + (_rotate_half(k_rot, False) * sin_k)
    k = k_emb if rot_dim == k.shape[-1] else torch.cat((k_emb, k[..., rot_dim:]), dim=-1)

    return q, k


# ---- elementwise chains of Block / Attention, optionally fused with torch.compile (CUDA only) -------------------------
# Same math and op order as the modules they replace (LayerNorm + AdaLN modulation, gated residual, q/k RMSNorm [+ RoPE]);
# eager by default, compiled when the trainer calls enable_elementwise_compile (library/elementwise_compile.py).
def _rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """RMSNorm.forward: fp32 normalisation, weight multiply in fp32, back to the input dtype."""
    output = x.float()
    output = output * torch.rsqrt(output.pow(2).mean(-1, keepdim=True) + eps)
    return (output * weight).to(x.dtype)


def _rope_rotate(t: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """One tensor's part of apply_rotary_pos_emb_qk, with cos/sin already sliced, transposed and cast."""
    rot_dim = cos.shape[-1]
    t_rot = t[..., :rot_dim]
    emb = (t_rot * cos) + (_rotate_half(t_rot, False) * sin)
    return emb if rot_dim == t.shape[-1] else torch.cat((emb, t[..., rot_dim:]), dim=-1)


def _rope_tables(rope_cos_sin, q: torch.Tensor, k: torch.Tensor, tensor_format: str):
    """The table preparation of apply_rotary_pos_emb_qk (kept eager)."""
    cos_, sin_ = rope_cos_sin
    max_seq_len = cos_.shape[0]
    cur_seq_len = q.shape[1] if tensor_format == "bshd" else q.shape[0]
    assert cur_seq_len <= max_seq_len, f"Rotary Embeddings only supported up to {max_seq_len} sequence length!"
    cos_ = cos_[:cur_seq_len]
    sin_ = sin_[:cur_seq_len]
    if tensor_format == "bshd":
        cos_ = cos_.transpose(0, 1)
        sin_ = sin_.transpose(0, 1)
    cos_q = cos_.to(q.dtype)
    sin_q = sin_.to(q.dtype)
    cos_k = cos_q if k.dtype == q.dtype else cos_.to(k.dtype)
    sin_k = sin_q if k.dtype == q.dtype else sin_.to(k.dtype)
    return cos_q, sin_q, cos_k, sin_k


def adaln_modulate(x, scale, shift, eps: float):
    """LayerNorm (no affine) then AdaLN: Block._adaln_fn with nn.LayerNorm(elementwise_affine=False)."""
    return F.layer_norm(x, (x.shape[-1],), None, None, eps) * (1 + scale) + shift


def gated_residual(x, gate, result):
    return x + gate * result


def qk_norm(q, k, q_weight, k_weight, q_eps: float, k_eps: float):
    return _rms_norm(q, q_weight, q_eps), _rms_norm(k, k_weight, k_eps)


def qk_norm_rope(q, k, q_weight, k_weight, q_eps: float, k_eps: float, cos_q, sin_q, cos_k, sin_k):
    q = _rope_rotate(_rms_norm(q, q_weight, q_eps), cos_q, sin_q)
    k = _rope_rotate(_rms_norm(k, k_weight, k_eps), cos_k, sin_k)
    return q, k


_CHAINS = ElementwiseChains("Anima Block", adaln_modulate=adaln_modulate, gated_residual=gated_residual, qk_norm=qk_norm,
                            qk_norm_rope=qk_norm_rope)


def enable_elementwise_compile(enabled: bool = True):
    """Use torch.compile'd elementwise chains in Block / Attention for CUDA tensors (training and sampling)."""
    _CHAINS.enable(enabled)


# AdaLN hoist (opt-in, --anima_adaln_hoist): Anima.forward_mini_train_dit computes each checkpointed Block's three adaLN
# modulations (Block.compute_adaln_modulations) outside the checkpoint and passes them in, so the six modulation Linears
# per Block (LyCORIS modules with preset anima-exp: 240 of the 640 module calls of a micro-step, each ~1 token of work)
# run their forward once and their backward once instead of forward + recompute + backward. Same ops, same order within
# each path; only where they run (bitwise equal: tests/test_anima_adaln_hoist.py). Off (the default): Block._forward
# computes them inside the checkpoint as before. GPU A/B 2026-10-25 (RTX 5090, Anima 2.9B, TSM dim 32, 4-tier batch 1 x
# accumulation 8, 16 steps, two interleaved pairs): off 11.18 / 11.31, on 11.20 / 11.25 s/step, max_allocated 24.27 GiB
# both - no measurable gain on that step (its host floor is elsewhere), so it stays off until a workload shows one.
ADALN_HOIST = False

# --anima_stream_fp32 (Anima.enable_stream_fp32): the Linears that stay in the training dtype
_STREAM_BLOCK_LINEARS = re.compile(r"^blocks\.\d+\.(?:(?:self|cross)_attn\.(?:q|k|v|output)_proj|mlp\.layer[12])\.")


def _per_block_grad_sum(t: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
    """A view of t that collects the gradients of its uses in one Block before they reach t (exact: ViewBackward only
    reshapes). None or a tensor without grad is returned as is."""
    return t.view_as(t) if t is not None and t.requires_grad else t


def _plain_module(module: nn.Module) -> bool:
    """No instance-level forward patch (e.g. a network wrapping it) and no hooks: safe to inline its math."""
    return "forward" not in module.__dict__ and not module._forward_hooks and not module._forward_pre_hooks


# ComfyUI (comfy/ldm/anima/model.py, Anima.preprocess_text_embeds) and Forge Neo zero-pad the LLM adapter output to this
# many tokens and never cut it; --anima_crossattn_like_inference makes training and samples do the same.
INFERENCE_CROSSATTN_MIN_TOKENS = 512


def fit_crossattn_like_inference(
    context: torch.Tensor, target_attention_mask: Optional[torch.Tensor], min_tokens: int = INFERENCE_CROSSATTN_MIN_TOKENS
) -> torch.Tensor:
    """The cross-attention context at the length inference gives it: max(min_tokens, longest real T5 sequence in the batch).

    The trainer tokenizes T5 to --t5_max_token_length (620 in config_anima29), so every caption reached the DiT with zeros up
    to 620, while ComfyUI / Forge Neo pad to 512. The zero rows are not masked out of cross-attention: their keys still take
    softmax weight, so the zero count changes the output. Tokens are right-padded (real ones first, zero rows after, see
    _preprocess_text_embeds), so cutting the tail only drops zero rows. In a batch, a caption shorter than another one over
    min_tokens keeps the longer one's padding (inference has no batch-mates); at batch 1 the length matches inference exactly.
    """
    if target_attention_mask is None:
        return context
    longest = int(target_attention_mask.sum(dim=-1).max().item())
    length = max(min_tokens, longest)
    if context.shape[1] > length:
        return context[:, :length]
    if context.shape[1] < length:
        return torch.nn.functional.pad(context, (0, 0, 0, length - context.shape[1]))
    return context


# Basic building blocks
class RMSNorm(torch.nn.Module):
    """RMS Normalization for DiT blocks."""

    def __init__(self, dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def reset_parameters(self) -> None:
        torch.nn.init.ones_(self.weight)

    def _norm(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        output = self._norm(x.float())
        return (output * self.weight).to(x.dtype)


class GPT2FeedForward(nn.Module):
    """GELU feedforward network."""

    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.activation = nn.GELU()
        self.layer1 = nn.Linear(d_model, d_ff, bias=False)
        self.layer2 = nn.Linear(d_ff, d_model, bias=False)

        self._layer_id = None
        self._dim = d_model
        self._hidden_dim = d_ff
        self.init_weights()

    def init_weights(self) -> None:
        std = 1.0 / math.sqrt(self._dim)
        torch.nn.init.trunc_normal_(self.layer1.weight, std=std, a=-3 * std, b=3 * std)

        std = 1.0 / math.sqrt(self._hidden_dim)
        if self._layer_id is not None:
            std = std / math.sqrt(2 * (self._layer_id + 1))
        torch.nn.init.trunc_normal_(self.layer2.weight, std=std, a=-3 * std, b=3 * std)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.layer1(x)
        x = self.activation(x)
        x = self.layer2(x)
        return x


# Attention module for DiT
class Attention(nn.Module):
    """Multi-head attention supporting both self-attention and cross-attention.

    Uses QK-norm (RMSNorm on q/k) and optional RoPE (only for self-attention).
    """

    def __init__(
        self,
        query_dim: int,
        context_dim: Optional[int] = None,
        n_heads: int = 8,
        head_dim: int = 64,
        dropout: float = 0.0,
        qkv_format: str = "bshd",
    ) -> None:
        super().__init__()
        self.is_selfattn = context_dim is None

        context_dim = query_dim if context_dim is None else context_dim
        inner_dim = head_dim * n_heads

        self.n_heads = n_heads
        self.head_dim = head_dim
        self.qkv_format = qkv_format
        self.query_dim = query_dim
        self.context_dim = context_dim
        self.stream_fp32 = False  # --anima_stream_fp32, see Anima.enable_stream_fp32

        self.q_proj = nn.Linear(query_dim, inner_dim, bias=False)
        self.k_proj = nn.Linear(context_dim, inner_dim, bias=False)
        self.v_proj = nn.Linear(context_dim, inner_dim, bias=False)

        self.q_norm = RMSNorm(self.head_dim, eps=1e-6)
        self.k_norm = RMSNorm(self.head_dim, eps=1e-6)
        self.v_norm = nn.Identity()

        self.output_proj = nn.Linear(inner_dim, query_dim, bias=False)
        self.output_dropout = nn.Dropout(dropout) if dropout > 1e-4 else nn.Identity()

        self._query_dim = query_dim
        self._context_dim = context_dim
        self._inner_dim = inner_dim
        self.init_weights()

    def init_weights(self) -> None:
        std = 1.0 / math.sqrt(self._query_dim)
        torch.nn.init.trunc_normal_(self.q_proj.weight, std=std, a=-3 * std, b=3 * std)
        std = 1.0 / math.sqrt(self._context_dim)
        torch.nn.init.trunc_normal_(self.k_proj.weight, std=std, a=-3 * std, b=3 * std)
        torch.nn.init.trunc_normal_(self.v_proj.weight, std=std, a=-3 * std, b=3 * std)

        std = 1.0 / math.sqrt(self._inner_dim)
        torch.nn.init.trunc_normal_(self.output_proj.weight, std=std, a=-3 * std, b=3 * std)

        for layer in self.q_norm, self.k_norm, self.v_norm:
            if hasattr(layer, "reset_parameters"):
                layer.reset_parameters()

    def compute_qkv(
        self,
        x: torch.Tensor,
        context: Optional[torch.Tensor] = None,
        rope_cos_sin: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> tuple:
        q = self.q_proj(x)
        context = x if context is None else context
        k = self.k_proj(context)
        v = self.v_proj(context)
        q = q.unflatten(-1, (self.n_heads, self.head_dim))
        k = k.unflatten(-1, (self.n_heads, self.head_dim))
        v = v.unflatten(-1, (self.n_heads, self.head_dim))
        if self.stream_fp32:  # the q / k norms and RoPE in fp32; forward rounds q and k for the attention kernel
            q, k = q.float(), k.float()

        if _plain_module(self.q_norm) and _plain_module(self.k_norm):
            fn = _CHAINS.get(q)
            weights = (self.q_norm.weight, self.k_norm.weight, self.q_norm.eps, self.k_norm.eps)
            if self.is_selfattn and rope_cos_sin is not None:
                q, k = fn["qk_norm_rope"](q, k, *weights, *_rope_tables(rope_cos_sin, q, k, self.qkv_format))
            else:
                q, k = fn["qk_norm"](q, k, *weights)
            v = self.v_norm(v)
            return q, k, v

        q = self.q_norm(q)
        k = self.k_norm(k)
        v = self.v_norm(v)
        if self.is_selfattn and rope_cos_sin is not None:
            q, k = apply_rotary_pos_emb_qk(q, k, rope_cos_sin, tensor_format=self.qkv_format)

        return q, k, v

    def forward(
        self,
        x: torch.Tensor,
        attn_params: attention.AttentionParams,
        context: Optional[torch.Tensor] = None,
        rope_cos_sin: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
        stash: Optional[list] = None,
        reuse: Optional[tuple] = None,
    ) -> torch.Tensor:
        # stash / reuse: --anima_ckpt_reuse_attn (library/attention.py ckpt_stash / ckpt_reuse); None = the plain call
        q, k, v = self.compute_qkv(x, context, rope_cos_sin=rope_cos_sin)
        if q.dtype != v.dtype:
            if self.stream_fp32 or (
                (not attn_params.supports_fp32 or attn_params.requires_same_dtype) and torch.is_autocast_enabled()
            ):
                # FlashAttention requires fp16/bf16, xformers require same dtype; only cast when autocast is active.
                target_dtype = v.dtype  # v has fp16/bf16 dtype
                q = q.to(target_dtype)
                k = k.to(target_dtype)
        # return self.compute_attention(q, k, v)
        qkv = [q, k, v]
        del q, k, v
        if stash is None and reuse is None:
            result = attention.attention(qkv, attn_params=attn_params)
        else:  # a checkpointed Block's self-attention under --anima_ckpt_reuse_attn
            result = attention.attention(qkv, attn_params=attn_params, ckpt_stash=stash, ckpt_reuse=reuse)
        return self.output_dropout(self.output_proj(result))


# Positional Embeddings
class VideoPositionEmb(nn.Module):
    def __init__(self) -> None:
        super().__init__()

    @property
    def seq_dim(self) -> int:
        return 1

    def forward(self, x_B_T_H_W_C: torch.Tensor, fps: Optional[torch.Tensor]) -> torch.Tensor:
        B_T_H_W_C = x_B_T_H_W_C.shape
        embeddings = self.generate_embeddings(B_T_H_W_C, fps=fps)
        return embeddings

    def generate_embeddings(self, B_T_H_W_C: torch.Size, fps: Optional[torch.Tensor]) -> Any:
        raise NotImplementedError


class VideoRopePosition3DEmb(VideoPositionEmb):
    COS_SIN_CACHE_MAXSIZE = 4  # 2048^2 bucket: 16 MiB per entry -> <= 64 MiB

    """3D Rotary Position Embedding for video (T, H, W) dimensions."""

    def __init__(
        self,
        *,
        head_dim: int,
        len_h: int,
        len_w: int,
        len_t: int,
        base_fps: int = 24,
        h_extrapolation_ratio: float = 1.0,
        w_extrapolation_ratio: float = 1.0,
        t_extrapolation_ratio: float = 1.0,
        enable_fps_modulation: bool = True,
        **kwargs,
    ):
        del kwargs
        super().__init__()
        self.register_buffer("seq", torch.arange(max(len_h, len_w, len_t), dtype=torch.float))
        self.base_fps = base_fps
        self.max_h = len_h
        self.max_w = len_w
        self.max_t = len_t
        self.enable_fps_modulation = enable_fps_modulation
        dim = head_dim
        dim_h = dim // 6 * 2
        dim_w = dim_h
        dim_t = dim - 2 * dim_h
        assert dim == dim_h + dim_w + dim_t, f"bad dim: {dim} != {dim_h} + {dim_w} + {dim_t}"
        self.register_buffer(
            "dim_spatial_range",
            torch.arange(0, dim_h, 2)[: (dim_h // 2)].float() / dim_h,
            persistent=True,
        )
        self.register_buffer(
            "dim_temporal_range",
            torch.arange(0, dim_t, 2)[: (dim_t // 2)].float() / dim_t,
            persistent=True,
        )
        self._dim_h = dim_h
        self._dim_t = dim_t

        self.h_ntk_factor = h_extrapolation_ratio ** (dim_h / (dim_h - 2))
        self.w_ntk_factor = w_extrapolation_ratio ** (dim_w / (dim_w - 2))
        self.t_ntk_factor = t_extrapolation_ratio ** (dim_t / (dim_t - 2))
        # 11-27: bounded LRU. An unbounded dict kept fp32 cos/sin for every bucket shape on the GPU (1,036 buckets = ~8 GiB
        # on a ~1,000-bucket dataset -> WDDM spill, 2x slower steps). Evicted entries are recomputed identically.
        self._cos_sin_cache: "OrderedDict[tuple, tuple[torch.Tensor, torch.Tensor]]" = OrderedDict()
        self.reset_parameters()

    def reset_parameters(self) -> None:
        dim_h = self._dim_h
        dim_t = self._dim_t

        self.seq = torch.arange(max(self.max_h, self.max_w, self.max_t)).float().to(self.dim_spatial_range.device)
        self.dim_spatial_range = torch.arange(0, dim_h, 2)[: (dim_h // 2)].float().to(self.dim_spatial_range.device) / dim_h
        self.dim_temporal_range = torch.arange(0, dim_t, 2)[: (dim_t // 2)].float().to(self.dim_spatial_range.device) / dim_t

    def _cache_key(self, T: int, H: int, W: int, fps: Optional[torch.Tensor]) -> tuple:
        fps_val = None if fps is None else fps[:1].item()
        return (T, H, W, fps_val)

    def generate_embeddings(
        self,
        B_T_H_W_C: torch.Size,
        fps: Optional[torch.Tensor] = None,
        h_ntk_factor: Optional[float] = None,
        w_ntk_factor: Optional[float] = None,
        t_ntk_factor: Optional[float] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, T, H, W, _ = B_T_H_W_C

        # Cache lookup (skip during compilation to avoid dict guard failures)
        if not torch.compiler.is_compiling():
            if h_ntk_factor is None and w_ntk_factor is None and t_ntk_factor is None:
                key = self._cache_key(T, H, W, fps)
                cached = self._cos_sin_cache.get(key)
                if cached is not None:
                    self._cos_sin_cache.move_to_end(key)
                    return cached

        h_ntk_factor = h_ntk_factor if h_ntk_factor is not None else self.h_ntk_factor
        w_ntk_factor = w_ntk_factor if w_ntk_factor is not None else self.w_ntk_factor
        t_ntk_factor = t_ntk_factor if t_ntk_factor is not None else self.t_ntk_factor

        h_theta = 10000.0 * h_ntk_factor
        w_theta = 10000.0 * w_ntk_factor
        t_theta = 10000.0 * t_ntk_factor

        # Rebuilt in fp32 from integers instead of read from the buffers: checkpoints store seq / dim_*_range in bf16
        # (1/21 -> 0.047607) and load_state_dict(assign=True) or .to(bf16) leaves them bf16, which put the angles up to
        # ~0.18 rad off at 1536 px. diffusion-pipe (the model's trainer) and ComfyUI use fp32 values.
        device = self.dim_spatial_range.device
        seq = torch.arange(max(self.max_h, self.max_w, self.max_t), device=device, dtype=torch.float32)
        dim_spatial_range = torch.arange(0, self._dim_h, 2, device=device)[: (self._dim_h // 2)].float() / self._dim_h
        dim_temporal_range = torch.arange(0, self._dim_t, 2, device=device)[: (self._dim_t // 2)].float() / self._dim_t

        h_spatial_freqs = 1.0 / (h_theta**dim_spatial_range)
        w_spatial_freqs = 1.0 / (w_theta**dim_spatial_range)
        temporal_freqs = 1.0 / (t_theta**dim_temporal_range)

        assert H <= self.max_h and W <= self.max_w, (
            f"Input dimensions (H={H}, W={W}) exceed the maximum dimensions (max_h={self.max_h}, max_w={self.max_w})"
        )
        half_emb_h = torch.outer(seq[:H], h_spatial_freqs)
        half_emb_w = torch.outer(seq[:W], w_spatial_freqs)

        if self.enable_fps_modulation:
            uniform_fps = (fps is None) or (fps.min() == fps.max())
            assert uniform_fps or B == 1 or T == 1, (
                "For video batch, batch size should be 1 for non-uniform fps. For image batch, T should be 1"
            )

            if fps is None:
                assert T == 1, "T should be 1 for image batch."
                half_emb_t = torch.outer(seq[:T], temporal_freqs)
            else:
                half_emb_t = torch.outer(seq[:T] / fps[:1].float() * self.base_fps, temporal_freqs)
        else:
            half_emb_t = torch.outer(seq[:T], temporal_freqs)

        em_T_H_W_D = torch.cat(
            [
                half_emb_t[:, None, None, :].expand(-1, H, W, -1),
                half_emb_h[None, :, None, :].expand(T, -1, W, -1),
                half_emb_w[None, None, :, :].expand(T, H, -1, -1),
            ]
            * 2,
            dim=-1,
        )

        freqs = em_T_H_W_D.flatten(0, 2).unsqueeze(1).unsqueeze(1).float()
        result = (torch.cos(freqs), torch.sin(freqs))

        # Cache store
        if not torch.compiler.is_compiling():
            if (
                h_ntk_factor == self.h_ntk_factor
                and w_ntk_factor == self.w_ntk_factor
                and t_ntk_factor == self.t_ntk_factor
            ):
                key = self._cache_key(T, H, W, fps)
                self._cos_sin_cache[key] = result
                self._cos_sin_cache.move_to_end(key)
                while len(self._cos_sin_cache) > self.COS_SIN_CACHE_MAXSIZE:
                    self._cos_sin_cache.popitem(last=False)

        return result

    @property
    def seq_dim(self) -> int:
        return 0


class LearnablePosEmbAxis(VideoPositionEmb):
    """Learnable axis-decomposed positional embeddings."""

    def __init__(
        self,
        *,
        interpolation: str,
        model_channels: int,
        len_h: int,
        len_w: int,
        len_t: int,
        **kwargs,
    ):
        del kwargs
        super().__init__()
        self.interpolation = interpolation
        assert self.interpolation in ["crop"], f"Unknown interpolation method {self.interpolation}"
        self.model_channels = model_channels

        self.pos_emb_h = nn.Parameter(torch.zeros(len_h, model_channels))
        self.pos_emb_w = nn.Parameter(torch.zeros(len_w, model_channels))
        self.pos_emb_t = nn.Parameter(torch.zeros(len_t, model_channels))

        self.reset_parameters()

    def reset_parameters(self) -> None:
        std = 1.0 / math.sqrt(self.model_channels)
        torch.nn.init.trunc_normal_(self.pos_emb_h, std=std, a=-3 * std, b=3 * std)
        torch.nn.init.trunc_normal_(self.pos_emb_w, std=std, a=-3 * std, b=3 * std)
        torch.nn.init.trunc_normal_(self.pos_emb_t, std=std, a=-3 * std, b=3 * std)

    def generate_embeddings(self, B_T_H_W_C: torch.Size, fps: Optional[torch.Tensor]) -> torch.Tensor:
        B, T, H, W, _ = B_T_H_W_C
        if self.interpolation == "crop":
            emb_h_H = self.pos_emb_h[:H]
            emb_w_W = self.pos_emb_w[:W]
            emb_t_T = self.pos_emb_t[:T]
            emb = (
                emb_t_T[None, :, None, None, :].expand(B, -1, H, W, -1)
                + emb_h_H[None, None, :, None, :].expand(B, T, -1, W, -1)
                + emb_w_W[None, None, None, :, :].expand(B, T, H, -1, -1)
            )
            assert list(emb.shape)[:4] == [B, T, H, W], f"bad shape: {list(emb.shape)[:4]} != {B, T, H, W}"
        else:
            raise ValueError(f"Unknown interpolation method {self.interpolation}")

        norm = torch.linalg.vector_norm(emb, dim=-1, keepdim=True, dtype=torch.float32)
        norm = torch.add(1e-6, norm, alpha=math.sqrt(norm.numel() / emb.numel()))
        return emb / norm.to(emb.dtype)


# Timestep Embedding
class Timesteps(nn.Module):
    """Sinusoidal timestep features."""

    def __init__(self, num_channels: int):
        super().__init__()
        self.num_channels = num_channels

    def forward(self, timesteps_B_T: torch.Tensor) -> torch.Tensor:
        assert timesteps_B_T.ndim == 2, f"Expected 2D input, got {timesteps_B_T.ndim}"
        in_dtype = timesteps_B_T.dtype
        timesteps = timesteps_B_T.flatten().float()
        half_dim = self.num_channels // 2
        exponent = -math.log(10000) * torch.arange(half_dim, dtype=torch.float32, device=timesteps.device)
        exponent = exponent / (half_dim - 0.0)

        emb = torch.exp(exponent)
        emb = timesteps[:, None] * emb[None, :]

        sin_emb = torch.sin(emb)
        cos_emb = torch.cos(emb)
        emb = torch.cat([cos_emb, sin_emb], dim=-1)

        return emb.to(dtype=in_dtype).reshape(timesteps_B_T.shape[0], timesteps_B_T.shape[1], -1)


class TimestepEmbedding(nn.Module):
    """Projects timestep features to model dimension, with optional AdaLN-LoRA."""

    def __init__(self, in_features: int, out_features: int, use_adaln_lora: bool = False):
        super().__init__()
        self.in_dim = in_features
        self.out_dim = out_features
        self.linear_1 = nn.Linear(in_features, out_features, bias=not use_adaln_lora)
        self.activation = nn.SiLU()
        self.use_adaln_lora = use_adaln_lora
        if use_adaln_lora:
            self.linear_2 = nn.Linear(out_features, 3 * out_features, bias=False)
        else:
            self.linear_2 = nn.Linear(out_features, out_features, bias=False)

        self.init_weights()

    def init_weights(self) -> None:
        std = 1.0 / math.sqrt(self.in_dim)
        torch.nn.init.trunc_normal_(self.linear_1.weight, std=std, a=-3 * std, b=3 * std)
        std = 1.0 / math.sqrt(self.out_dim)
        torch.nn.init.trunc_normal_(self.linear_2.weight, std=std, a=-3 * std, b=3 * std)

    def forward(self, sample: torch.Tensor) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        emb = self.linear_1(sample)
        emb = self.activation(emb)
        emb = self.linear_2(emb)

        if self.use_adaln_lora:
            adaln_lora_B_T_3D = emb
            emb_B_T_D = sample
        else:
            adaln_lora_B_T_3D = None
            emb_B_T_D = emb

        return emb_B_T_D, adaln_lora_B_T_3D

# Patch Embedding
class PatchEmbed(nn.Module):
    """Patch embedding: (B, C, T, H, W) -> (B, T', H', W', D)"""

    def __init__(
        self,
        spatial_patch_size: int,
        temporal_patch_size: int,
        in_channels: int = 3,
        out_channels: int = 768,
    ):
        super().__init__()
        self.spatial_patch_size = spatial_patch_size
        self.temporal_patch_size = temporal_patch_size

        self.proj = nn.Sequential(
            Rearrange(
                "b c (t r) (h m) (w n) -> b t h w (c r m n)",
                r=temporal_patch_size,
                m=spatial_patch_size,
                n=spatial_patch_size,
            ),
            nn.Linear(in_channels * spatial_patch_size * spatial_patch_size * temporal_patch_size, out_channels, bias=False),
        )
        self.dim = in_channels * spatial_patch_size * spatial_patch_size * temporal_patch_size

        self.init_weights()

    def init_weights(self) -> None:
        std = 1.0 / math.sqrt(self.dim)
        torch.nn.init.trunc_normal_(self.proj[1].weight, std=std, a=-3 * std, b=3 * std)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        assert x.dim() == 5
        _, _, T, H, W = x.shape
        assert (
            H % self.spatial_patch_size == 0 and W % self.spatial_patch_size == 0
        ), f"H,W {(H, W)} should be divisible by spatial_patch_size {self.spatial_patch_size}"
        assert T % self.temporal_patch_size == 0
        x = self.proj(x)
        return x


# Final Layer
def _adaln_autocast(device_type: str, use_fp32: bool, stream_fp32: bool = False):
    """Context for the AdaLN modulation layers: float32 autocast when ``use_fp32`` (fp16), autocast off with
    ``--anima_stream_fp32``, otherwise no change.

    Without the stream, ``torch.autocast(..., enabled=False)`` must not be used for the last case: it turns off the
    autocast of the caller, and the layers then run with the dtypes as they are. A LoRA on the modulation layers
    (float32 weights, bf16 input) fails. With the stream the modulation weights and their input are float32
    (Anima.enable_stream_fp32), so turning autocast off keeps them, and a LoRA on them, in float32 under the trainer's
    fp16 / bf16 autocast, as before the bf16 port (12-12).
    """
    if use_fp32:
        return torch.autocast(device_type=device_type, dtype=torch.float32)
    if stream_fp32:
        return torch.autocast(device_type=device_type, enabled=False)
    return contextlib.nullcontext()


class FinalLayer(nn.Module):
    """Final layer with AdaLN modulation + unpatchify."""

    def __init__(
        self,
        hidden_size: int,
        spatial_patch_size: int,
        temporal_patch_size: int,
        out_channels: int,
        use_adaln_lora: bool = False,
        adaln_lora_dim: int = 256,
    ):
        super().__init__()
        self.layer_norm = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.linear = nn.Linear(
            hidden_size, spatial_patch_size * spatial_patch_size * temporal_patch_size * out_channels, bias=False
        )
        self.hidden_size = hidden_size
        self.n_adaln_chunks = 2
        self.use_adaln_lora = use_adaln_lora
        self.adaln_lora_dim = adaln_lora_dim
        if use_adaln_lora:
            self.adaln_modulation = nn.Sequential(
                nn.SiLU(),
                nn.Linear(hidden_size, adaln_lora_dim, bias=False),
                nn.Linear(adaln_lora_dim, self.n_adaln_chunks * hidden_size, bias=False),
            )
        else:
            self.adaln_modulation = nn.Sequential(nn.SiLU(), nn.Linear(hidden_size, self.n_adaln_chunks * hidden_size, bias=False))

        self.init_weights()

    def init_weights(self) -> None:
        std = 1.0 / math.sqrt(self.hidden_size)
        torch.nn.init.trunc_normal_(self.linear.weight, std=std, a=-3 * std, b=3 * std)
        if self.use_adaln_lora:
            torch.nn.init.trunc_normal_(self.adaln_modulation[1].weight, std=std, a=-3 * std, b=3 * std)
            torch.nn.init.zeros_(self.adaln_modulation[2].weight)
        else:
            torch.nn.init.zeros_(self.adaln_modulation[1].weight)

        self.layer_norm.reset_parameters()

    def forward(
        self,
        x_B_T_H_W_D: torch.Tensor,
        emb_B_T_D: torch.Tensor,
        adaln_lora_B_T_3D: Optional[torch.Tensor] = None,
        use_fp32: bool = False,
    ):
        # Compute AdaLN modulation parameters (in float32 when fp16 to avoid overflow in Linear layers)
        with _adaln_autocast(x_B_T_H_W_D.device.type, use_fp32):
            if self.use_adaln_lora:
                assert adaln_lora_B_T_3D is not None
                shift_B_T_D, scale_B_T_D = (
                    self.adaln_modulation(emb_B_T_D) + adaln_lora_B_T_3D[:, :, : 2 * self.hidden_size]
                ).chunk(2, dim=-1)
            else:
                shift_B_T_D, scale_B_T_D = self.adaln_modulation(emb_B_T_D).chunk(2, dim=-1)

        shift_B_T_1_1_D = shift_B_T_D[:, :, None, None, :]
        scale_B_T_1_1_D = scale_B_T_D[:, :, None, None, :]

        x_B_T_H_W_D = self.layer_norm(x_B_T_H_W_D) * (1 + scale_B_T_1_1_D) + shift_B_T_1_1_D
        x_B_T_H_W_O = self.linear(x_B_T_H_W_D)
        return x_B_T_H_W_O


# Transformer Block (DiT Block)
class Block(nn.Module):
    """Transformer block with self-attention + cross-attention + MLP, each modulated by AdaLN.

    Each sublayer: x = x + gate * sublayer(norm(x) * (1 + scale) + shift)
    """

    def __init__(
        self,
        x_dim: int,
        context_dim: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        use_adaln_lora: bool = False,
        adaln_lora_dim: int = 256,
    ):
        super().__init__()
        self.x_dim = x_dim
        self.layer_norm_self_attn = nn.LayerNorm(x_dim, elementwise_affine=False, eps=1e-6)
        self.self_attn = Attention(
            x_dim,
            None,
            num_heads,
            x_dim // num_heads,
            qkv_format="bshd",
        )

        self.layer_norm_cross_attn = nn.LayerNorm(x_dim, elementwise_affine=False, eps=1e-6)
        self.cross_attn = Attention(
            x_dim,
            context_dim,
            num_heads,
            x_dim // num_heads,
            qkv_format="bshd",
        )

        self.layer_norm_mlp = nn.LayerNorm(x_dim, elementwise_affine=False, eps=1e-6)
        self.mlp = GPT2FeedForward(x_dim, int(x_dim * mlp_ratio))

        self.use_adaln_lora = use_adaln_lora
        if self.use_adaln_lora:
            self.adaln_modulation_self_attn = nn.Sequential(
                nn.SiLU(),
                nn.Linear(x_dim, adaln_lora_dim, bias=False),
                nn.Linear(adaln_lora_dim, 3 * x_dim, bias=False),
            )
            self.adaln_modulation_cross_attn = nn.Sequential(
                nn.SiLU(),
                nn.Linear(x_dim, adaln_lora_dim, bias=False),
                nn.Linear(adaln_lora_dim, 3 * x_dim, bias=False),
            )
            self.adaln_modulation_mlp = nn.Sequential(
                nn.SiLU(),
                nn.Linear(x_dim, adaln_lora_dim, bias=False),
                nn.Linear(adaln_lora_dim, 3 * x_dim, bias=False),
            )
        else:
            self.adaln_modulation_self_attn = nn.Sequential(nn.SiLU(), nn.Linear(x_dim, 3 * x_dim, bias=False))
            self.adaln_modulation_cross_attn = nn.Sequential(nn.SiLU(), nn.Linear(x_dim, 3 * x_dim, bias=False))
            self.adaln_modulation_mlp = nn.Sequential(nn.SiLU(), nn.Linear(x_dim, 3 * x_dim, bias=False))

        self.gradient_checkpointing = False
        self.cpu_offload_checkpointing = False
        self.unsloth_offload_checkpointing = False

    def enable_gradient_checkpointing(self, cpu_offload: bool = False, unsloth_offload: bool = False):
        self.gradient_checkpointing = True
        self.cpu_offload_checkpointing = cpu_offload if not unsloth_offload else False
        self.unsloth_offload_checkpointing = unsloth_offload

    def disable_gradient_checkpointing(self):
        self.gradient_checkpointing = False
        self.cpu_offload_checkpointing = False
        self.unsloth_offload_checkpointing = False

    def reset_parameters(self) -> None:
        self.layer_norm_self_attn.reset_parameters()
        self.layer_norm_cross_attn.reset_parameters()
        self.layer_norm_mlp.reset_parameters()

        if self.use_adaln_lora:
            std = 1.0 / math.sqrt(self.x_dim)
            torch.nn.init.trunc_normal_(self.adaln_modulation_self_attn[1].weight, std=std, a=-3 * std, b=3 * std)
            torch.nn.init.trunc_normal_(self.adaln_modulation_cross_attn[1].weight, std=std, a=-3 * std, b=3 * std)
            torch.nn.init.trunc_normal_(self.adaln_modulation_mlp[1].weight, std=std, a=-3 * std, b=3 * std)
            torch.nn.init.zeros_(self.adaln_modulation_self_attn[2].weight)
            torch.nn.init.zeros_(self.adaln_modulation_cross_attn[2].weight)
            torch.nn.init.zeros_(self.adaln_modulation_mlp[2].weight)
        else:
            torch.nn.init.zeros_(self.adaln_modulation_self_attn[1].weight)
            torch.nn.init.zeros_(self.adaln_modulation_cross_attn[1].weight)
            torch.nn.init.zeros_(self.adaln_modulation_mlp[1].weight)

    def init_weights(self) -> None:
        self.reset_parameters()
        self.self_attn.init_weights()
        self.cross_attn.init_weights()
        self.mlp.init_weights()

    def compute_adaln_modulations(
        self,
        emb_B_T_D: torch.Tensor,
        adaln_lora_B_T_3D: Optional[torch.Tensor] = None,
        use_fp32: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """The three (B, T, 3D) adaLN modulation outputs of _forward (self-attn, cross-attn, MLP), each
        adaln_modulation_*(emb) [+ adaln_lora_B_T_3D] under the same autocast as before (fp32 when use_fp32: fp16 overflow).

        Called by _forward, or by the trainer's block loop before a checkpointed Block (ADALN_HOIST) so the Linears
        run outside the checkpoint; the chunk into shift / scale / gate stays in _forward."""
        with _adaln_autocast(emb_B_T_D.device.type, use_fp32, self.self_attn.stream_fp32):
            if self.use_adaln_lora:
                mods_self_attn = self.adaln_modulation_self_attn(emb_B_T_D) + adaln_lora_B_T_3D
                mods_cross_attn = self.adaln_modulation_cross_attn(emb_B_T_D) + adaln_lora_B_T_3D
                mods_mlp = self.adaln_modulation_mlp(emb_B_T_D) + adaln_lora_B_T_3D
            else:
                mods_self_attn = self.adaln_modulation_self_attn(emb_B_T_D)
                mods_cross_attn = self.adaln_modulation_cross_attn(emb_B_T_D)
                mods_mlp = self.adaln_modulation_mlp(emb_B_T_D)
        return mods_self_attn, mods_cross_attn, mods_mlp

    def _forward_hoisted(
        self,
        x_B_T_H_W_D: torch.Tensor,
        emb_B_T_D: torch.Tensor,
        crossattn_emb: torch.Tensor,
        attn_params: attention.AttentionParams,
        use_fp32: bool,
        rope_cos_sin,
        adaln_lora_B_T_3D,
        extra_per_block_pos_emb,
        mods_self_attn_B_T_3D: torch.Tensor,
        mods_cross_attn_B_T_3D: torch.Tensor,
        mods_mlp_B_T_3D: torch.Tensor,
        attn_stash: Optional[list] = None,
        attn_reuse: Optional[tuple] = None,
    ) -> torch.Tensor:
        """_forward with the precomputed modulations as three flat tensor arguments: the checkpoint wrappers
        (UnslothOffloadedGradientCheckpointer in particular) give gradients only to tensors passed directly."""
        return self._forward(
            x_B_T_H_W_D,
            emb_B_T_D,
            crossattn_emb,
            attn_params,
            use_fp32,
            rope_cos_sin,
            adaln_lora_B_T_3D,
            extra_per_block_pos_emb,
            (mods_self_attn_B_T_3D, mods_cross_attn_B_T_3D, mods_mlp_B_T_3D),
            attn_stash=attn_stash,
            attn_reuse=attn_reuse,
        )

    def _forward(
        self,
        x_B_T_H_W_D: torch.Tensor,
        emb_B_T_D: torch.Tensor,
        crossattn_emb: torch.Tensor,
        attn_params: attention.AttentionParams,
        use_fp32: bool = False,
        rope_cos_sin: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
        adaln_lora_B_T_3D: Optional[torch.Tensor] = None,
        extra_per_block_pos_emb: Optional[torch.Tensor] = None,
        adaln_mods: Optional[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
        attn_stash: Optional[list] = None,
        attn_reuse: Optional[tuple] = None,
    ) -> torch.Tensor:
        # attn_stash / attn_reuse: only NoGradFirstPassCheckpointer passes them (--anima_ckpt_reuse_attn): the first pass
        # fills the list with the self-attention's flash output and softmax_lse, the recompute gets them back as a tuple
        if use_fp32:
            # Cast to float32 for better numerical stability in residual connections. Each module will cast back to float16 by enclosing autocast context.
            x_B_T_H_W_D = x_B_T_H_W_D.float()

        if extra_per_block_pos_emb is not None:
            x_B_T_H_W_D = x_B_T_H_W_D + extra_per_block_pos_emb

        # AdaLN modulation parameters: computed here (the module-call math of anima_models.py:936-955 before the hoist,
        # the chunks moved after the three Linears) or taken from the caller (ADALN_HOIST, outside the checkpoint)
        if adaln_mods is None:
            adaln_mods = self.compute_adaln_modulations(emb_B_T_D, adaln_lora_B_T_3D, use_fp32)
        mods_self_attn_B_T_3D, mods_cross_attn_B_T_3D, mods_mlp_B_T_3D = adaln_mods
        shift_self_attn_B_T_D, scale_self_attn_B_T_D, gate_self_attn_B_T_D = mods_self_attn_B_T_3D.chunk(3, dim=-1)
        shift_cross_attn_B_T_D, scale_cross_attn_B_T_D, gate_cross_attn_B_T_D = mods_cross_attn_B_T_3D.chunk(3, dim=-1)
        shift_mlp_B_T_D, scale_mlp_B_T_D, gate_mlp_B_T_D = mods_mlp_B_T_3D.chunk(3, dim=-1)

        # Reshape for broadcasting: (B, T, D) -> (B, T, 1, 1, D)
        shift_self_attn_B_T_1_1_D = shift_self_attn_B_T_D[:, :, None, None, :]
        scale_self_attn_B_T_1_1_D = scale_self_attn_B_T_D[:, :, None, None, :]
        gate_self_attn_B_T_1_1_D = gate_self_attn_B_T_D[:, :, None, None, :]

        shift_cross_attn_B_T_1_1_D = shift_cross_attn_B_T_D[:, :, None, None, :]
        scale_cross_attn_B_T_1_1_D = scale_cross_attn_B_T_D[:, :, None, None, :]
        gate_cross_attn_B_T_1_1_D = gate_cross_attn_B_T_D[:, :, None, None, :]

        shift_mlp_B_T_1_1_D = shift_mlp_B_T_D[:, :, None, None, :]
        scale_mlp_B_T_1_1_D = scale_mlp_B_T_D[:, :, None, None, :]
        gate_mlp_B_T_1_1_D = gate_mlp_B_T_D[:, :, None, None, :]

        B, T, H, W, D = x_B_T_H_W_D.shape
        fn = _CHAINS.get(x_B_T_H_W_D)

        def _adaln_fn(_x, _norm_layer, _scale, _shift):
            if _plain_module(_norm_layer) and _norm_layer.weight is None and _norm_layer.bias is None:
                return fn["adaln_modulate"](_x, _scale, _shift, _norm_layer.eps)
            return _norm_layer(_x) * (1 + _scale) + _shift

        # 1. Self-attention
        normalized_x = _adaln_fn(x_B_T_H_W_D, self.layer_norm_self_attn, scale_self_attn_B_T_1_1_D, shift_self_attn_B_T_1_1_D)
        x_flat = normalized_x.flatten(1, 3)
        if attn_stash is None and attn_reuse is None:
            result = self.self_attn(
                x_flat,
                attn_params,
                x_flat,
                rope_cos_sin=rope_cos_sin,
            ).unflatten(1, (T, H, W))
        else:  # --anima_ckpt_reuse_attn: the first pass stores the flash output, the recompute gets it back
            result = self.self_attn(
                x_flat,
                attn_params,
                x_flat,
                rope_cos_sin=rope_cos_sin,
                stash=attn_stash,
                reuse=attn_reuse,
            ).unflatten(1, (T, H, W))
        x_B_T_H_W_D = fn["gated_residual"](x_B_T_H_W_D, gate_self_attn_B_T_1_1_D, result)

        # 2. Cross-attention
        normalized_x = _adaln_fn(x_B_T_H_W_D, self.layer_norm_cross_attn, scale_cross_attn_B_T_1_1_D, shift_cross_attn_B_T_1_1_D)
        result = self.cross_attn(
            normalized_x.flatten(1, 3),
            attn_params,
            crossattn_emb,
            rope_cos_sin=rope_cos_sin,
        ).unflatten(1, (T, H, W))
        x_B_T_H_W_D = fn["gated_residual"](x_B_T_H_W_D, gate_cross_attn_B_T_1_1_D, result)  # was result * gate + x (same)

        # 3. MLP
        normalized_x = _adaln_fn(x_B_T_H_W_D, self.layer_norm_mlp, scale_mlp_B_T_1_1_D, shift_mlp_B_T_1_1_D)
        result = self.mlp(normalized_x)
        x_B_T_H_W_D = fn["gated_residual"](x_B_T_H_W_D, gate_mlp_B_T_1_1_D, result)

        return x_B_T_H_W_D

    def forward(
        self,
        x_B_T_H_W_D: torch.Tensor,
        emb_B_T_D: torch.Tensor,
        crossattn_emb: torch.Tensor,
        attn_params: attention.AttentionParams,
        use_fp32: bool = False,
        rope_cos_sin: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
        adaln_lora_B_T_3D: Optional[torch.Tensor] = None,
        extra_per_block_pos_emb: Optional[torch.Tensor] = None,
        adaln_mods: Optional[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
    ) -> torch.Tensor:
        if torch.is_grad_enabled() and self.training and self.gradient_checkpointing:
            # Precomputed modulations (ADALN_HOIST, compute_adaln_modulations) go in as three flat tensors after the
            # usual arguments: checkpoint inputs, so their Linears are neither recomputed nor re-run in backward
            if adaln_mods is None:
                forward_fn, mods = self._forward, ()
            else:
                forward_fn, mods = self._forward_hoisted, tuple(adaln_mods)
            if self.unsloth_offload_checkpointing:
                # Unsloth: async non-blocking CPU RAM offload (fastest offload method)
                return unsloth_checkpoint(
                    forward_fn,
                    x_B_T_H_W_D,
                    emb_B_T_D,
                    crossattn_emb,
                    attn_params,
                    use_fp32,
                    rope_cos_sin,
                    adaln_lora_B_T_3D,
                    extra_per_block_pos_emb,
                    *mods,
                )
            elif self.cpu_offload_checkpointing:
                # Standard cpu offload: blocking transfers
                def create_custom_forward(func):
                    def custom_forward(*inputs):
                        # Determine original device from first tensor input
                        device = next(t.device for t in inputs if isinstance(t, torch.Tensor))
                        device_inputs = to_device(inputs, device)
                        outputs = func(*device_inputs)
                        return to_cpu(outputs)
                    return custom_forward

                return checkpoint_block(
                    self,
                    torch_checkpoint,
                    create_custom_forward(forward_fn),
                    x_B_T_H_W_D,
                    emb_B_T_D,
                    crossattn_emb,
                    attn_params,
                    use_fp32,
                    rope_cos_sin,
                    adaln_lora_B_T_3D,
                    extra_per_block_pos_emb,
                    *mods,
                )
            elif CKPT_NOGRAD_MERGED and x_B_T_H_W_D.requires_grad:
                # --anima_ckpt_nograd_merged: no offload, the first pass under no_grad (NoGradFirstPassCheckpointer)
                return nograd_checkpoint(
                    forward_fn,
                    self,
                    x_B_T_H_W_D,
                    emb_B_T_D,
                    crossattn_emb,
                    attn_params,
                    use_fp32,
                    rope_cos_sin,
                    adaln_lora_B_T_3D,
                    extra_per_block_pos_emb,
                    *mods,
                )
            else:
                # Standard gradient checkpointing (no offload)
                return checkpoint_block(
                    self,
                    torch_checkpoint,
                    forward_fn,
                    x_B_T_H_W_D,
                    emb_B_T_D,
                    crossattn_emb,
                    attn_params,
                    use_fp32,
                    rope_cos_sin,
                    adaln_lora_B_T_3D,
                    extra_per_block_pos_emb,
                    *mods,
                )
        else:
            return self._forward(
                x_B_T_H_W_D,
                emb_B_T_D,
                crossattn_emb,
                attn_params,
                use_fp32,
                rope_cos_sin,
                adaln_lora_B_T_3D,
                extra_per_block_pos_emb,
                adaln_mods,
            )


# Main DiT Model: MiniTrainDIT (renamed to Anima)
class Anima(nn.Module):
    """Cosmos-Predict2 DiT model for image/video generation.

    28 transformer blocks with AdaLN-LoRA modulation, 3D RoPE, and optional LLM Adapter.
    """

    LATENT_CHANNELS = 16

    def __init__(
        self,
        max_img_h: int,
        max_img_w: int,
        max_frames: int,
        in_channels: int,
        out_channels: int,
        patch_spatial: int,
        patch_temporal: int,
        concat_padding_mask: bool = True,
        model_channels: int = 768,
        num_blocks: int = 10,
        num_heads: int = 16,
        mlp_ratio: float = 4.0,
        crossattn_emb_channels: int = 1024,
        pos_emb_cls: str = "sincos",
        pos_emb_learnable: bool = False,
        pos_emb_interpolation: str = "crop",
        min_fps: int = 1,
        max_fps: int = 30,
        use_adaln_lora: bool = False,
        adaln_lora_dim: int = 256,
        rope_h_extrapolation_ratio: float = 1.0,
        rope_w_extrapolation_ratio: float = 1.0,
        rope_t_extrapolation_ratio: float = 1.0,
        extra_per_block_abs_pos_emb: bool = False,
        extra_h_extrapolation_ratio: float = 1.0,
        extra_w_extrapolation_ratio: float = 1.0,
        extra_t_extrapolation_ratio: float = 1.0,
        rope_enable_fps_modulation: bool = True,
        use_llm_adapter: bool = False,
        attn_mode: str = "torch",
        split_attn: bool = False,
    ) -> None:
        super().__init__()
        self.max_img_h = max_img_h
        self.max_img_w = max_img_w
        self.max_frames = max_frames
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.patch_spatial = patch_spatial
        self.patch_temporal = patch_temporal
        self.num_heads = num_heads
        self.num_blocks = num_blocks
        self.model_channels = model_channels
        self.concat_padding_mask = concat_padding_mask
        self.pos_emb_cls = pos_emb_cls
        self.pos_emb_learnable = pos_emb_learnable
        self.pos_emb_interpolation = pos_emb_interpolation
        self.min_fps = min_fps
        self.max_fps = max_fps
        self.rope_h_extrapolation_ratio = rope_h_extrapolation_ratio
        self.rope_w_extrapolation_ratio = rope_w_extrapolation_ratio
        self.rope_t_extrapolation_ratio = rope_t_extrapolation_ratio
        self.extra_per_block_abs_pos_emb = extra_per_block_abs_pos_emb
        self.extra_h_extrapolation_ratio = extra_h_extrapolation_ratio
        self.extra_w_extrapolation_ratio = extra_w_extrapolation_ratio
        self.extra_t_extrapolation_ratio = extra_t_extrapolation_ratio
        self.rope_enable_fps_modulation = rope_enable_fps_modulation
        self.use_llm_adapter = use_llm_adapter

        self.attn_mode = attn_mode
        self.split_attn = split_attn

        # Block swap support
        self.blocks_to_swap = None
        self.offloader: Optional[custom_offloading_utils.ModelOffloader] = None
        # --anima_block_compile (library/anima_block_compile.py): the Blocks see the token grid as (B, 1, L, 1, D)
        self._block_compile = False
        self.stream_fp32 = False  # --anima_stream_fp32, see enable_stream_fp32
        self.crossattn_like_inference = False  # --anima_crossattn_like_inference, see fit_crossattn_like_inference

        self.build_patch_embed()
        self.build_pos_embed()
        self.use_adaln_lora = use_adaln_lora
        self.adaln_lora_dim = adaln_lora_dim
        self.t_embedder = nn.Sequential(
            Timesteps(model_channels),
            TimestepEmbedding(model_channels, model_channels, use_adaln_lora=use_adaln_lora),
        )

        if self.use_llm_adapter:
            self.llm_adapter = LLMAdapter(
                source_dim=1024,
                target_dim=1024,
                model_dim=1024,
                num_layers=6,
                self_attn=True,
            )

        self.blocks = nn.ModuleList(
            [
                Block(
                    x_dim=model_channels,
                    context_dim=crossattn_emb_channels,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    use_adaln_lora=use_adaln_lora,
                    adaln_lora_dim=adaln_lora_dim,
                )
                for _ in range(num_blocks)
            ]
        )

        self.final_layer = FinalLayer(
            hidden_size=self.model_channels,
            spatial_patch_size=self.patch_spatial,
            temporal_patch_size=self.patch_temporal,
            out_channels=self.out_channels,
            use_adaln_lora=self.use_adaln_lora,
            adaln_lora_dim=self.adaln_lora_dim,
        )

        self.t_embedding_norm = RMSNorm(model_channels, eps=1e-6)
        self.init_weights()

    def init_weights(self) -> None:
        self.x_embedder.init_weights()
        self.pos_embedder.reset_parameters()
        if self.extra_per_block_abs_pos_emb:
            self.extra_pos_embedder.reset_parameters()
        self.t_embedder[1].init_weights()
        for block in self.blocks:
            block.init_weights()
        self.final_layer.init_weights()
        self.t_embedding_norm.reset_parameters()

    def enable_gradient_checkpointing(self, cpu_offload: bool = False, unsloth_offload: bool = False, skip_blocks: int = 0):
        """Keep the last skip_blocks blocks' activations instead of recomputing them in backward."""
        if not 0 <= skip_blocks <= self.num_blocks:
            raise ValueError(f"skip_blocks must be between 0 and {self.num_blocks} (the number of blocks), got {skip_blocks}")
        num_checkpointed = self.num_blocks - skip_blocks
        for i, block in enumerate(self.blocks):
            if i < num_checkpointed:
                block.enable_gradient_checkpointing(cpu_offload=cpu_offload, unsloth_offload=unsloth_offload)
            else:
                block.disable_gradient_checkpointing()
        self._ckpt_skip_blocks = skip_blocks
        logger.debug(
            "Anima: Gradient checkpointing enabled. cpu_offload: %s, unsloth_offload: %s, checkpointed blocks: %s/%s",
            cpu_offload, unsloth_offload, num_checkpointed, self.num_blocks,
        )

    def disable_gradient_checkpointing(self):
        for block in self.blocks:
            block.disable_gradient_checkpointing()

    def enable_stream_fp32(self):
        """Run the residual stream, adaLN modulation, q / k norms, RoPE, embedders and final layer in fp32 around the Blocks'
        attention and MLP Linears.

        Those Linears stay in the training dtype (they are most of the weights, and LoRA wraps them) and autocast rounds
        their inputs. llm_adapter stays too: its output only feeds them. Call this after the trainer's last whole-model
        ``.to(dtype)``."""
        for name, parameter in self.named_parameters():
            if not (name.startswith("llm_adapter.") or _STREAM_BLOCK_LINEARS.match(name)):
                parameter.data = parameter.data.float()
        for block in self.blocks:
            block.self_attn.stream_fp32 = block.cross_attn.stream_fp32 = True
        self.stream_fp32 = True

    def _around_blocks(self, device: torch.device):
        """Autocast off for what runs in fp32: under bf16 autocast those Linears would hand back a bf16 stream."""
        return torch.autocast(device.type, enabled=False) if self.stream_fp32 else contextlib.nullcontext()

    @property
    def device(self):
        return next(self.parameters()).device

    @property
    def dtype(self):
        return next(self.parameters()).dtype

    def build_patch_embed(self) -> None:
        in_channels = self.in_channels + 1 if self.concat_padding_mask else self.in_channels
        self.x_embedder = PatchEmbed(
            spatial_patch_size=self.patch_spatial,
            temporal_patch_size=self.patch_temporal,
            in_channels=in_channels,
            out_channels=self.model_channels,
        )

    def build_pos_embed(self) -> None:
        if self.pos_emb_cls == "rope3d":
            cls_type = VideoRopePosition3DEmb
        else:
            raise ValueError(f"Unknown pos_emb_cls {self.pos_emb_cls}")

        kwargs = dict(
            model_channels=self.model_channels,
            len_h=self.max_img_h // self.patch_spatial,
            len_w=self.max_img_w // self.patch_spatial,
            len_t=self.max_frames // self.patch_temporal,
            max_fps=self.max_fps,
            min_fps=self.min_fps,
            is_learnable=self.pos_emb_learnable,
            interpolation=self.pos_emb_interpolation,
            head_dim=self.model_channels // self.num_heads,
            h_extrapolation_ratio=self.rope_h_extrapolation_ratio,
            w_extrapolation_ratio=self.rope_w_extrapolation_ratio,
            t_extrapolation_ratio=self.rope_t_extrapolation_ratio,
            enable_fps_modulation=self.rope_enable_fps_modulation,
        )
        self.pos_embedder = cls_type(**kwargs)

        if self.extra_per_block_abs_pos_emb:
            kwargs["h_extrapolation_ratio"] = self.extra_h_extrapolation_ratio
            kwargs["w_extrapolation_ratio"] = self.extra_w_extrapolation_ratio
            kwargs["t_extrapolation_ratio"] = self.extra_t_extrapolation_ratio
            self.extra_pos_embedder = LearnablePosEmbAxis(**kwargs)

    def prepare_embedded_sequence(
        self,
        x_B_C_T_H_W: torch.Tensor,
        fps: Optional[torch.Tensor] = None,
        padding_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        if self.concat_padding_mask:
            if padding_mask is None:
                raise ValueError("padding_mask must be provided when concat_padding_mask is True")
            if padding_mask.ndim != 4:
                raise ValueError(f"padding_mask must be 4D (B, 1, H, W), got shape {tuple(padding_mask.shape)}")
            if padding_mask.shape[-2:] != x_B_C_T_H_W.shape[-2:]:
                from torchvision import transforms
                padding_mask = transforms.functional.resize(
                    padding_mask, list(x_B_C_T_H_W.shape[-2:]), interpolation=transforms.InterpolationMode.NEAREST
                )
            # (B, 1, H, W) -> (B, 1, T, H, W) without materializing a repeated tensor
            padding_mask_B_1_T_H_W = padding_mask.unsqueeze(2).expand(-1, -1, x_B_C_T_H_W.shape[2], -1, -1)
            x_B_C_T_H_W = torch.cat([x_B_C_T_H_W, padding_mask_B_1_T_H_W], dim=1)
        x_B_T_H_W_D = self.x_embedder(x_B_C_T_H_W)

        if self.extra_per_block_abs_pos_emb:
            extra_pos_emb = self.extra_pos_embedder(x_B_T_H_W_D, fps=fps)
        else:
            extra_pos_emb = None

        if "rope" in self.pos_emb_cls.lower():
            return x_B_T_H_W_D, self.pos_embedder(x_B_T_H_W_D, fps=fps), extra_pos_emb
        x_B_T_H_W_D = x_B_T_H_W_D + self.pos_embedder(x_B_T_H_W_D)

        return x_B_T_H_W_D, None, extra_pos_emb

    def unpatchify(self, x_B_T_H_W_M: torch.Tensor) -> torch.Tensor:
        B, T, H, W, M = x_B_T_H_W_M.shape
        p1 = self.patch_spatial
        p2 = self.patch_spatial
        pt = self.patch_temporal
        C = M // (p1 * p2 * pt)
        # (B,T,H,W, p1*p2*pt*C) → (B,T,H,W, p1,p2,pt,C) → (B,C, T,pt, H,p1, W,p2)
        #                                                    → (B,C, T*pt, H*p1, W*p2)
        x_B_C_Tt_Hp_Wp = (
            x_B_T_H_W_M.unflatten(-1, (p1, p2, pt, C))
            .permute(0, 7, 1, 6, 2, 4, 3, 5)
            .reshape(B, C, T * pt, H * p1, W * p2)
        )
        return x_B_C_Tt_Hp_Wp

    def enable_block_swap(self, num_blocks: int, device: torch.device):
        self.blocks_to_swap = num_blocks

        assert (
            self.blocks_to_swap <= self.num_blocks - 2
        ), f"Cannot swap more than {self.num_blocks - 2} blocks. Requested: {self.blocks_to_swap} blocks."

        self.offloader = custom_offloading_utils.ModelOffloader(self.blocks, self.blocks_to_swap, device)
        logger.info(f"Anima: Block swap enabled. Swapping {num_blocks} blocks, total blocks: {self.num_blocks}, device: {device}.")

    def move_to_device_except_swap_blocks(self, device: torch.device):
        # Move all modules to device except blocks (which are managed by offloader)
        if self.blocks_to_swap:
            save_blocks = self.blocks
            self.blocks = None  # Use None to skip .to() on blocks (consistent with flux_models.py)

        self.to(device)

        if self.blocks_to_swap:
            self.blocks = save_blocks

    def switch_block_swap_for_inference(self):
        if self.blocks_to_swap is None or self.blocks_to_swap == 0:
            return
        self.offloader.set_forward_only(True)
        self.prepare_block_swap_before_forward()
        print(f"Anima: Block swap set to forward only.")

    def switch_block_swap_for_training(self):
        if self.blocks_to_swap is None or self.blocks_to_swap == 0:
            return
        self.offloader.set_forward_only(False)
        self.prepare_block_swap_before_forward()
        print(f"Anima: Block swap set to forward and backward.")

    def prepare_block_swap_before_forward(self, free_cache: bool = True):
        if self.blocks_to_swap is None or self.blocks_to_swap == 0:
            return
        try:
            self.offloader.prepare_block_devices_before_forward(self.blocks, free_cache=free_cache)
        except TypeError:  # local fix: this fork's ModelOffloader (custom_offloading_utils.py) has no free_cache parameter
            self.offloader.prepare_block_devices_before_forward(self.blocks)

    def forward_mini_train_dit(
        self,
        x_B_C_T_H_W: torch.Tensor,
        timesteps_B_T: torch.Tensor,
        crossattn_emb: torch.Tensor,
        fps: Optional[torch.Tensor] = None,
        padding_mask: Optional[torch.Tensor] = None,
        source_attention_mask: Optional[torch.Tensor] = None,
        t5_input_ids: Optional[torch.Tensor] = None,
        t5_attn_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            x_B_C_T_H_W: (B, C, T, H, W) noisy latents
            timesteps_B_T: (B,) or (B, T) timesteps
            crossattn_emb: (B, N, D) cross-attention embeddings (or raw Qwen3 prompt_embeds if t5_input_ids provided)
            fps: Optional frames per second
            padding_mask: Optional padding mask
            source_attention_mask: Optional attention mask for Qwen3 embeddings (used with LLM adapter)
            t5_input_ids: Optional T5 token IDs (triggers LLM adapter when provided)
            t5_attn_mask: Optional T5 attention mask
        """
        # Run LLM adapter inside forward for correct DDP gradient synchronization
        if t5_input_ids is not None and self.use_llm_adapter and hasattr(self, "llm_adapter"):
            crossattn_emb = self.llm_adapter(
                source_hidden_states=crossattn_emb,
                target_input_ids=t5_input_ids,
                target_attention_mask=t5_attn_mask,
                source_attention_mask=source_attention_mask,
            )
            if t5_attn_mask is not None:
                crossattn_emb[~t5_attn_mask.bool()] = 0
                if self.crossattn_like_inference:
                    crossattn_emb = fit_crossattn_like_inference(crossattn_emb, t5_attn_mask)

        if self.stream_fp32:  # iLECO, ADDifT and the adaptive sampler may pass the training dtype
            x_B_C_T_H_W, timesteps_B_T = x_B_C_T_H_W.float(), timesteps_B_T.float()

        with self._around_blocks(x_B_C_T_H_W.device):
            x_B_T_H_W_D, rope_cos_sin, extra_pos_emb = self.prepare_embedded_sequence(
                x_B_C_T_H_W,
                fps=fps,
                padding_mask=padding_mask,
            )

            if timesteps_B_T.ndim == 1:
                timesteps_B_T = timesteps_B_T.unsqueeze(1)
            t_embedding_B_T_D, adaln_lora_B_T_3D = self.t_embedder(timesteps_B_T)
            t_embedding_B_T_D = self.t_embedding_norm(t_embedding_B_T_D)

        # Cast RoPE cos/sin to the block compute dtype once. Without this, every
        # block's apply_rotary_pos_emb_qk re-materializes the fp32 cache in bf16.
        if rope_cos_sin is not None:
            compute_dtype = x_B_T_H_W_D.dtype
            rope_cos_sin = (
                rope_cos_sin[0].to(compute_dtype),
                rope_cos_sin[1].to(compute_dtype),
            )

        block_kwargs = {
            "rope_cos_sin": rope_cos_sin,
            "adaln_lora_B_T_3D": adaln_lora_B_T_3D,
            "extra_per_block_pos_emb": extra_pos_emb,
        }

        attn_params = attention.AttentionParams.create_attention_params(self.attn_mode, self.split_attn)

        # Determine whether to use float32 for block computations based on input dtype (use float32 for better stability when input is float16)
        use_fp32 = x_B_T_H_W_D.dtype == torch.float16

        # ADALN_HOIST: a checkpointed Block gets its adaLN modulations computed here, outside the checkpoint (see the
        # switch's comment). Not with block swap: the Block's weights may still be on their way to the device.
        hoist_adaln = ADALN_HOIST and not self.blocks_to_swap and torch.is_grad_enabled()

        # Block compile (library/anima_block_compile.py): the Blocks see the token grid as (B, 1, L, 1, D), so a compiled
        # Block graph keys on the token count alone, not on H and W separately. Block._forward's flatten / unflatten are
        # the same ops on the fake shape (bit-exact); this reshape and its inverse run outside the compiled graphs.
        flat_grid = None
        if self._block_compile and extra_pos_emb is None and x_B_T_H_W_D.dim() == 5:
            flat_grid = tuple(x_B_T_H_W_D.shape[1:4])
            x_B_T_H_W_D = x_B_T_H_W_D.flatten(1, 3).unsqueeze(1).unsqueeze(3)

        for block_idx, block in enumerate(self.blocks):
            if self.blocks_to_swap:
                self.offloader.wait_for_block(block_idx)

            adaln_mods = None
            if hoist_adaln and block.training and block.gradient_checkpointing:  # Block.forward's checkpoint condition
                emb_in, lora_in = t_embedding_B_T_D, adaln_lora_B_T_3D
                if block.unsloth_offload_checkpointing or (CKPT_NOGRAD_MERGED and not block.cpu_offload_checkpointing):
                    # UnslothOffloadedGradientCheckpointer.backward sums the Block's three modulation gradients into its
                    # emb / adaln_lora inputs before they join the sum over Blocks; a view per Block keeps that order
                    # (bit-identical grads when t_embedder trains). torch_checkpoint(use_reentrant=False) sums flat.
                    # NoGradFirstPassCheckpointer (--anima_ckpt_nograd_merged) sums per Block like the Unsloth one.
                    emb_in, lora_in = _per_block_grad_sum(emb_in), _per_block_grad_sum(lora_in)
                adaln_mods = block.compute_adaln_modulations(emb_in, lora_in, use_fp32)
            x_B_T_H_W_D = block(
                x_B_T_H_W_D, t_embedding_B_T_D, crossattn_emb, attn_params, use_fp32, adaln_mods=adaln_mods, **block_kwargs
            )

            if self.blocks_to_swap:
                self.offloader.submit_move_blocks(self.blocks, block_idx)

        if flat_grid is not None:
            x_B_T_H_W_D = x_B_T_H_W_D.squeeze(3).squeeze(1).unflatten(1, flat_grid)

        with self._around_blocks(x_B_T_H_W_D.device):
            x_B_T_H_W_O = self.final_layer(x_B_T_H_W_D, t_embedding_B_T_D, adaln_lora_B_T_3D=adaln_lora_B_T_3D, use_fp32=use_fp32)
        x_B_C_Tt_Hp_Wp = self.unpatchify(x_B_T_H_W_O)
        return x_B_C_Tt_Hp_Wp

    def forward(
        self,
        x: torch.Tensor,
        timesteps: torch.Tensor,
        context: Optional[torch.Tensor] = None,
        fps: Optional[torch.Tensor] = None,
        padding_mask: Optional[torch.Tensor] = None,
        target_input_ids: Optional[torch.Tensor] = None,
        target_attention_mask: Optional[torch.Tensor] = None,
        source_attention_mask: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> torch.Tensor:
        anima38_conditioner = self.__dict__.get("anima38_conditioner")  # only set by --anima38_connector (library/anima38)
        if anima38_conditioner is not None:
            # Anima-3.8B v1.1: the frozen Semantic Connector v2 replaces the llm_adapter output, using this call's timesteps
            context = anima38_conditioner(
                context,
                timesteps,
                target_input_ids,
                target_attention_mask,
                source_attention_mask,
                kwargs.pop("semantic_hidden_states", None),
                kwargs.pop("semantic_attention_mask", None),
            )
        else:
            context = self._preprocess_text_embeds(context, target_input_ids, target_attention_mask, source_attention_mask)
        return self.forward_mini_train_dit(x, timesteps, context, fps=fps, padding_mask=padding_mask, **kwargs)

    def _preprocess_text_embeds(
        self, source_hidden_states, target_input_ids, target_attention_mask=None, source_attention_mask=None
    ):
        if target_input_ids is not None:
            context = self.llm_adapter(
                source_hidden_states,
                target_input_ids,
                target_attention_mask=target_attention_mask,
                source_attention_mask=source_attention_mask,
            )
            context[~target_attention_mask.bool()] = 0  # zero out padding tokens
            if self.crossattn_like_inference:
                context = fit_crossattn_like_inference(context, target_attention_mask)
            return context
        else:
            return source_hidden_states


# LLM Adapter: Bridges Qwen3 embeddings to T5-compatible space
class LLMAdapterRMSNorm(nn.Module):
    """RMSNorm specifically for the LLM Adapter (T5-style, no mean subtraction)."""

    def __init__(self, hidden_size, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states):
        variance = hidden_states.to(torch.float32).pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        hidden_states = hidden_states.to(self.weight.dtype)
        return self.weight * hidden_states


def _adapter_rotate_half(x):
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def _adapter_apply_rotary_pos_emb(x, cos, sin, unsqueeze_dim=1):
    cos = cos.unsqueeze(unsqueeze_dim)
    sin = sin.unsqueeze(unsqueeze_dim)
    x_embed = (x * cos) + (_adapter_rotate_half(x) * sin)
    return x_embed


class AdapterRotaryEmbedding(nn.Module):
    """Rotary embedding for LLM Adapter."""

    def __init__(self, head_dim):
        super().__init__()
        self.rope_theta = 10000
        inv_freq = 1.0 / (self.rope_theta ** (torch.arange(0, head_dim, 2, dtype=torch.int64).to(dtype=torch.float) / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    @torch.no_grad()
    def forward(self, x, position_ids):
        inv_freq_expanded = self.inv_freq[None, :, None].float().expand(position_ids.shape[0], -1, 1).to(x.device)
        position_ids_expanded = position_ids[:, None, :].float()

        device_type = x.device.type if isinstance(x.device.type, str) and x.device.type != "mps" else "cpu"
        with torch.autocast(device_type=device_type, enabled=False):
            freqs = (inv_freq_expanded.float() @ position_ids_expanded.float()).transpose(1, 2)
            emb = torch.cat((freqs, freqs), dim=-1)
            cos = emb.cos()
            sin = emb.sin()

        return cos.to(dtype=x.dtype), sin.to(dtype=x.dtype)


class LLMAdapterAttention(nn.Module):
    """Attention module for LLM Adapter with QK-norm and separate RoPE for query/key."""

    def __init__(self, query_dim, context_dim, n_heads, head_dim):
        super().__init__()

        inner_dim = head_dim * n_heads
        self.n_heads = n_heads
        self.head_dim = head_dim
        self.query_dim = query_dim
        self.context_dim = context_dim

        self.q_proj = nn.Linear(query_dim, inner_dim, bias=False)
        self.q_norm = LLMAdapterRMSNorm(self.head_dim)

        self.k_proj = nn.Linear(context_dim, inner_dim, bias=False)
        self.k_norm = LLMAdapterRMSNorm(self.head_dim)

        self.v_proj = nn.Linear(context_dim, inner_dim, bias=False)

        self.o_proj = nn.Linear(inner_dim, query_dim, bias=False)

    def forward(
        self,
        x,
        q_mask=None,
        kv_mask=None,
        context=None,
        position_embeddings=None,
        position_embeddings_context=None,
    ):
        """
        Args:
            x: Query input [B, L_q, D].
            q_mask: Optional 2-D bool mask [B, L_q] — True = valid token.
            kv_mask: Optional 2-D bool mask [B, L_kv] — True = valid token.
            context: Key/Value input [B, L_kv, D]. Defaults to x (self-attention).
            position_embeddings: (cos, sin) for query RoPE.
            position_embeddings_context: (cos, sin) for key RoPE.
        """
        context = x if context is None else context
        input_shape = x.shape[:-1]
        q_shape = (*input_shape, self.n_heads, self.head_dim)
        context_shape = context.shape[:-1]
        kv_shape = (*context_shape, self.n_heads, self.head_dim)

        # [B, L, H, D] layout — native for flash_attn
        query_states = self.q_norm(self.q_proj(x).view(q_shape))
        key_states = self.k_norm(self.k_proj(context).view(kv_shape))
        value_states = self.v_proj(context).view(kv_shape)

        if position_embeddings is not None:
            assert position_embeddings_context is not None
            # RoPE expects [B, H, L, D] layout
            cos, sin = position_embeddings
            query_states = _adapter_apply_rotary_pos_emb(
                query_states.transpose(1, 2), cos, sin
            ).transpose(1, 2)
            cos, sin = position_embeddings_context
            key_states = _adapter_apply_rotary_pos_emb(
                key_states.transpose(1, 2), cos, sin
            ).transpose(1, 2)

        can_use_flash = (
            attention.flash_attn_varlen_func is not None
            and query_states.dtype in (torch.float16, torch.bfloat16)
            and torch.cuda.is_available()
            and torch.cuda.get_device_capability(query_states.device) >= (8, 0)
        )

        if can_use_flash and q_mask is None and kv_mask is None:
            # No masking — simple flash attention, [B, L, H, D] layout
            attn_output = attention.flash_attn_func(
                query_states, key_states, value_states
            )
        elif can_use_flash:
            # Varlen flash attention: pack valid tokens, attend, unpack
            B, L_q = query_states.shape[:2]
            L_kv = key_states.shape[1]

            eff_q_mask = (
                q_mask
                if q_mask is not None
                else query_states.new_ones(B, L_q, dtype=torch.bool)
            )
            eff_kv_mask = (
                kv_mask
                if kv_mask is not None
                else key_states.new_ones(B, L_kv, dtype=torch.bool)
            )

            q_seqlens = eff_q_mask.sum(dim=1, dtype=torch.int32)
            kv_seqlens = eff_kv_mask.sum(dim=1, dtype=torch.int32)

            cu_seqlens_q = F.pad(q_seqlens.cumsum(0, dtype=torch.int32), (1, 0))
            cu_seqlens_kv = F.pad(kv_seqlens.cumsum(0, dtype=torch.int32), (1, 0))

            # Pack by removing padding: [B, L, H, D] -> [total_valid, H, D]
            q_packed = query_states[eff_q_mask]
            k_packed = key_states[eff_kv_mask]
            v_packed = value_states[eff_kv_mask]

            out_packed = attention.flash_attn_varlen_func(
                q_packed,
                k_packed,
                v_packed,
                cu_seqlens_q,
                cu_seqlens_kv,
                L_q,
                L_kv,
            )

            # Unpack: [total_valid_q, H, D] -> [B, L_q, H, D]
            attn_output = query_states.new_zeros(B, L_q, self.n_heads, self.head_dim)
            attn_output[eff_q_mask] = out_packed
        else:
            # Fallback to PyTorch SDPA: needs [B, H, L, D] layout
            # Expand kv_mask to 4D for SDPA broadcasting: [B, L] -> [B, 1, 1, L]
            sdpa_mask = kv_mask[:, None, None, :] if kv_mask is not None else None
            attn_output = F.scaled_dot_product_attention(
                query_states.transpose(1, 2),
                key_states.transpose(1, 2),
                value_states.transpose(1, 2),
                attn_mask=sdpa_mask,
            )
            attn_output = attn_output.transpose(1, 2)

        attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        attn_output = self.o_proj(attn_output)
        return attn_output


class LLMAdapterTransformerBlock(nn.Module):
    """Transformer block for LLM Adapter: optional self-attn + cross-attn + MLP."""

    def __init__(self, source_dim, model_dim, num_heads=16, mlp_ratio=4.0, self_attn=False, layer_norm=False):
        super().__init__()
        self.has_self_attn = self_attn

        if self.has_self_attn:
            self.norm_self_attn = nn.LayerNorm(model_dim) if layer_norm else LLMAdapterRMSNorm(model_dim)
            self.self_attn = LLMAdapterAttention(
                query_dim=model_dim,
                context_dim=model_dim,
                n_heads=num_heads,
                head_dim=model_dim // num_heads,
            )

        self.norm_cross_attn = nn.LayerNorm(model_dim) if layer_norm else LLMAdapterRMSNorm(model_dim)
        self.cross_attn = LLMAdapterAttention(
            query_dim=model_dim,
            context_dim=source_dim,
            n_heads=num_heads,
            head_dim=model_dim // num_heads,
        )

        self.norm_mlp = nn.LayerNorm(model_dim) if layer_norm else LLMAdapterRMSNorm(model_dim)
        self.mlp = nn.Sequential(
            nn.Linear(model_dim, int(model_dim * mlp_ratio)), nn.GELU(), nn.Linear(int(model_dim * mlp_ratio), model_dim)
        )

    def forward(
        self,
        x,
        context,
        target_attention_mask=None,
        source_attention_mask=None,
        position_embeddings=None,
        position_embeddings_context=None,
    ):
        if self.has_self_attn:
            # Self-attention: target_attention_mask is not expected to be all zeros
            normed = self.norm_self_attn(x)
            attn_out = self.self_attn(
                normed,
                q_mask=target_attention_mask,
                kv_mask=target_attention_mask,
                position_embeddings=position_embeddings,
                position_embeddings_context=position_embeddings,
            )
            x = x + attn_out

        normed = self.norm_cross_attn(x)
        attn_out = self.cross_attn(
            normed,
            q_mask=target_attention_mask,
            kv_mask=source_attention_mask,
            context=context,
            position_embeddings=position_embeddings,
            position_embeddings_context=position_embeddings_context,
        )
        x = x + attn_out

        x = x + self.mlp(self.norm_mlp(x))
        return x

    def init_weights(self):
        torch.nn.init.zeros_(self.mlp[2].weight)


class LLMAdapter(nn.Module):
    """Bridge module: Qwen3 embeddings (source) → T5-compatible space (target).

    Uses T5 token IDs as target input, embeds them, and cross-attends to Qwen3 hidden states.
    """

    def __init__(
        self, source_dim, target_dim, model_dim, num_layers=6, num_heads=16, embed=None, self_attn=False, layer_norm=False
    ):
        super().__init__()
        if embed is not None:
            self.embed = nn.Embedding.from_pretrained(embed.weight)
        else:
            self.embed = nn.Embedding(32128, target_dim)
        if model_dim != target_dim:
            self.in_proj = nn.Linear(target_dim, model_dim)
        else:
            self.in_proj = nn.Identity()
        self.rotary_emb = AdapterRotaryEmbedding(model_dim // num_heads)
        self.blocks = nn.ModuleList(
            [
                LLMAdapterTransformerBlock(source_dim, model_dim, num_heads=num_heads, self_attn=self_attn, layer_norm=layer_norm)
                for _ in range(num_layers)
            ]
        )
        self.out_proj = nn.Linear(model_dim, target_dim)
        self.norm = LLMAdapterRMSNorm(target_dim)

    def forward(self, source_hidden_states, target_input_ids, target_attention_mask=None, source_attention_mask=None):
        # Keep masks as 2D [B, L] bool tensors — the attention layer handles
        # expansion to 4D for SDPA or packing for flash_attn_varlen_func.
        if target_attention_mask is not None:
            target_attention_mask = target_attention_mask.to(torch.bool)
            if target_attention_mask.ndim == 4:
                target_attention_mask = target_attention_mask.squeeze(1).squeeze(1)

        if source_attention_mask is not None:
            source_attention_mask = source_attention_mask.to(torch.bool)
            if source_attention_mask.ndim == 4:
                source_attention_mask = source_attention_mask.squeeze(1).squeeze(1)

        x = self.in_proj(self.embed(target_input_ids))
        context = source_hidden_states
        position_ids = torch.arange(x.shape[1], device=x.device).unsqueeze(0)
        position_ids_context = torch.arange(context.shape[1], device=x.device).unsqueeze(0)
        position_embeddings = self.rotary_emb(x, position_ids)
        position_embeddings_context = self.rotary_emb(x, position_ids_context)
        for block in self.blocks:
            x = block(
                x,
                context,
                target_attention_mask=target_attention_mask,
                source_attention_mask=source_attention_mask,
                position_embeddings=position_embeddings,
                position_embeddings_context=position_embeddings_context,
            )
        return self.norm(self.out_proj(x))

