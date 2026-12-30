"""CPU tests for the MOSS Qwen3.5 DeltaNet CUDA-graph path and --moss_cache_only (no GPU, no model files).

Run: CUDA_VISIBLE_DEVICES=-1 venv_t214/Scripts/python.exe tests/test_moss_qwen35_graph.py   (or with pytest if installed)
The GPU bit-equality check against real caches is a separate manual script (it needs the 9B text encoder).
"""
import argparse
import os

import torch
from torch.nn import functional as F

from library.moss import qwen35, strategy


def _reference_chunk_rule(query, key, value, g, beta, chunk_size=64):
    """chunk_gated_delta_rule exactly as it was before the core was split out (2026-12-30), for bit-equality."""
    initial_dtype = query.dtype
    query = qwen35.l2norm(query, dim=-1, eps=1e-6)
    key = qwen35.l2norm(key, dim=-1, eps=1e-6)
    query, key, value, beta, g = [x.transpose(1, 2).contiguous().to(torch.float32) for x in (query, key, value, beta, g)]
    batch, heads, length, k_dim = key.shape
    v_dim = value.shape[-1]
    pad = (chunk_size - length % chunk_size) % chunk_size
    query, key, value = (F.pad(t, (0, 0, 0, pad)) for t in (query, key, value))
    beta, g = F.pad(beta, (0, pad)), F.pad(g, (0, pad))
    total = length + pad
    query = query * (1 / (query.shape[-1] ** 0.5))
    v_beta = value * beta.unsqueeze(-1)
    k_beta = key * beta.unsqueeze(-1)
    query, key, value, k_beta, v_beta = [t.reshape(t.shape[0], t.shape[1], -1, chunk_size, t.shape[-1])
                                         for t in (query, key, value, k_beta, v_beta)]
    g = g.reshape(g.shape[0], g.shape[1], -1, chunk_size).cumsum(dim=-1)
    upper = torch.triu(torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=query.device), diagonal=0)
    decay = ((g.unsqueeze(-1) - g.unsqueeze(-2)).tril().exp().float()).tril()
    attn = -((k_beta @ key.transpose(-1, -2)) * decay).masked_fill(upper, 0)
    for i in range(1, chunk_size):
        row = attn[..., i, :i].clone()
        sub = attn[..., :i, :i].clone()
        attn[..., i, :i] = row + (row.unsqueeze(-1) * sub).sum(-2)
    attn = attn + torch.eye(chunk_size, dtype=attn.dtype, device=attn.device)
    value = attn @ v_beta
    k_cumdecay = attn @ (k_beta * g.exp().unsqueeze(-1))
    state = torch.zeros(batch, heads, k_dim, v_dim, dtype=value.dtype, device=value.device)
    out = torch.zeros_like(value)
    for i in range(total // chunk_size):
        q_i, k_i, v_i = query[:, :, i], key[:, :, i], value[:, :, i]
        a = q_i @ k_i.transpose(-1, -2) * decay[:, :, i]
        v_new = v_i - k_cumdecay[:, :, i] @ state
        out[:, :, i] = (q_i * g[:, :, i, :, None].exp()) @ state + a @ v_new
        state = state * g[:, :, i, -1, None, None].exp() + (
            k_i * (g[:, :, i, -1, None] - g[:, :, i]).exp()[..., None]).transpose(-1, -2) @ v_new
    out = out.reshape(out.shape[0], out.shape[1], -1, out.shape[-1])[:, :, :length]
    return out.transpose(1, 2).contiguous().to(initial_dtype)


def _inputs(length, dtype, seed, batch=1, heads=4, k_dim=16, v_dim=8):
    gen = torch.Generator().manual_seed(seed)
    q = torch.randn(batch, length, heads, k_dim, generator=gen).to(dtype)
    k = torch.randn(batch, length, heads, k_dim, generator=gen).to(dtype)
    v = torch.randn(batch, length, heads, v_dim, generator=gen).to(dtype)
    g = -torch.rand(batch, length, heads, generator=gen) * 2.0  # float32 like GatedDeltaNet
    beta = torch.rand(batch, length, heads, generator=gen).to(dtype)
    return q, k, v, g, beta


def test_split_core_is_bit_identical_to_the_old_function():
    for dtype in (torch.float32, torch.bfloat16):
        for n, length in enumerate((1, 7, 63, 64, 65, 130, 200)):
            args = _inputs(length, dtype, seed=n)
            ours = qwen35.chunk_gated_delta_rule(*args)
            ref = _reference_chunk_rule(*args)
            assert ours.dtype == ref.dtype and ours.shape == ref.shape
            assert torch.equal(ours, ref), (dtype, length, (ours.float() - ref.float()).abs().max())


def test_core_shapes_depend_only_on_the_chunk_count():
    seen = []
    orig = qwen35._chunk_core

    def spy(*inputs):
        seen.append(tuple(tuple(t.shape) for t in inputs))
        return orig(*inputs)

    qwen35._chunk_core = spy
    try:
        for length in (65, 100, 128):  # all 2 chunks
            qwen35.chunk_gated_delta_rule(*_inputs(length, torch.float32, seed=length))
    finally:
        qwen35._chunk_core = orig
    assert len(set(seen)) == 1, seen


def test_graph_cache_is_not_used_on_cpu_or_with_grad():
    cache = qwen35._ChunkGraphCache()
    assert not cache.usable(torch.zeros(1))
    if torch.cuda.is_available():  # pragma: no cover - CPU test box
        with torch.enable_grad():
            assert not cache.usable(torch.zeros(1, device="cuda"))


def test_env_var_turns_the_graphs_off():
    old = os.environ.get("MOSS_QWEN35_CUDA_GRAPH")
    try:
        for value, enabled in (("0 ", False), ("off", False), ("false", False), ("1", True)):
            os.environ["MOSS_QWEN35_CUDA_GRAPH"] = value
            assert qwen35._ChunkGraphCache().enabled is enabled, value
        del os.environ["MOSS_QWEN35_CUDA_GRAPH"]
        assert qwen35._ChunkGraphCache().enabled
    finally:
        if old is None:
            os.environ.pop("MOSS_QWEN35_CUDA_GRAPH", None)
        else:
            os.environ["MOSS_QWEN35_CUDA_GRAPH"] = old


def test_releasing_the_text_encoder_clears_the_graphs():
    qwen35._CHUNK_GRAPHS.seen.add(("dummy",))
    qwen35._CHUNK_GRAPHS.graphs[("dummy",)] = None
    provider = strategy.MossTextEncoderProvider("unused.safetensors", "cpu", loader=lambda *a, **k: object())
    provider.get()
    assert provider.loaded
    provider.release()
    assert not provider.loaded
    assert not qwen35._CHUNK_GRAPHS.seen and not qwen35._CHUNK_GRAPHS.graphs


def test_cache_only_flag_and_checks():
    import moss_train_network as mtn

    args, _ = mtn.setup_parser().parse_known_args(["--moss_cache_only"])
    assert args.moss_cache_only is True
    args, _ = mtn.setup_parser().parse_known_args([])
    assert args.moss_cache_only is False

    trainer = mtn.MossNetworkTrainer()
    assert trainer.stop_after_caching(argparse.Namespace(moss_cache_only=True)) is True
    assert trainer.stop_after_caching(argparse.Namespace(moss_cache_only=False)) is False
    assert trainer.stop_after_caching(argparse.Namespace()) is False

    full = dict(cache_latents=True, cache_latents_to_disk=True, cache_text_encoder_outputs=True,
                cache_text_encoder_outputs_to_disk=True)
    mtn.check_cache_only_args(argparse.Namespace(moss_cache_only=True, **full))
    mtn.check_cache_only_args(argparse.Namespace(moss_cache_only=False))  # off: nothing to check
    for name in full:
        bad = dict(full, **{name: False})
        try:
            mtn.check_cache_only_args(argparse.Namespace(moss_cache_only=True, **bad))
        except ValueError as e:
            assert name in str(e)
        else:
            raise AssertionError(f"no error without {name}")


def test_base_trainer_never_stops_after_caching():
    import train_network

    assert train_network.NetworkTrainer.stop_after_caching(object(), argparse.Namespace(moss_cache_only=True)) is False


if __name__ == "__main__":
    import sys
    import traceback

    failed = 0
    for name, fn in [(k, v) for k, v in dict(globals()).items() if k.startswith("test_") and callable(v)]:
        try:
            fn()
            print(f"PASS {name}")
        except Exception:
            failed += 1
            print(f"FAIL {name}")
            traceback.print_exc()
    print("failed:", failed)
    sys.exit(1 if failed else 0)
