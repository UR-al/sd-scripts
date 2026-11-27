"""CPU contracts for tail checkpoint skipping (design 2026-11-26)."""
import pytest
import torch
from argparse import Namespace

from library import anima_models
from tests.test_anima_block_compile import TOY


def test_model_tail_flags_bounds_and_reenable():
    model = anima_models.Anima(**{**TOY, "num_blocks": 4})
    for k, expected in ((0, [True]*4), (1, [True]*3+[False]),
                        (2, [True]*2+[False]*2), (3, [True]+[False]*3),
                        (4, [False]*4), (1, [True]*3+[False])):
        model.enable_gradient_checkpointing(cpu_offload=True, skip_blocks=k)
        assert [b.gradient_checkpointing for b in model.blocks] == expected
        assert [b.cpu_offload_checkpointing for b in model.blocks] == expected
        assert model._ckpt_skip_blocks == k
    for k in (-1, 5):
        with pytest.raises(ValueError, match="skip_blocks"):
            model.enable_gradient_checkpointing(skip_blocks=k)
    model.enable_gradient_checkpointing(unsloth_offload=True, skip_blocks=2)
    assert [b.unsloth_offload_checkpointing for b in model.blocks] == [True, True, False, False]


def test_table_parser_boundaries_all_and_errors():
    from anima_train_network import parse_ckpt_skip_table

    assert parse_ckpt_skip_table(None, 4) == ()
    assert parse_ckpt_skip_table(" 1024:all, 4096:2,9216:1 ", 4) == ((1024, 4), (4096, 2), (9216, 1))
    assert parse_ckpt_skip_table("1024:4,4096:all", 4) == ((1024, 4), (4096, 4))
    for spec in ("4096:2,1024:1", "1024:2,1024:1", "1024:1,4096:2", "1024:5",
                 "0:1", "-1:1", "1024:-1", "1024", "1024:1,", "1024:x", "1024:1:2", " ", "1024:3,4096:all"):
        with pytest.raises(ValueError, match="anima_ckpt_skip_blocks_by_tokens"):
            parse_ckpt_skip_table(spec, 4)


def args_for(**kw):
    return Namespace(**{**dict(gradient_checkpointing=True, gradient_checkpointing_skip_blocks=0,
                              anima_ckpt_skip_blocks_by_tokens=None, anima_no_checkpoint_max_tokens=0,
                              anima_half_checkpoint_max_tokens=0, blocks_to_swap=0,
                              cpu_offload_checkpointing=False), **kw})


@pytest.mark.parametrize("options", [
    ["--gradient_checkpointing_skip_blocks", "1", "--anima_ckpt_skip_blocks_by_tokens", "1024:all,4096:2"],
    ["--gradient_checkpointing_skip_blocks", "1", "--anima_no_checkpoint_max_tokens", "1024",
     "--anima_half_checkpoint_max_tokens", "4096"],
])
def test_unsloth_implied_checkpointing_preserves_skip_options(options, caplog):
    import anima_train_network as atn

    args = atn.setup_parser().parse_args(["--unsloth_offload_checkpointing"] + options)
    assert not args.gradient_checkpointing
    dataset = Namespace(verify_bucket_reso_steps=lambda steps: None)
    atn.AnimaNetworkTrainer().assert_extra_args(args, dataset, None)
    assert args.gradient_checkpointing
    assert args.gradient_checkpointing_skip_blocks == 1
    assert [atn.checkpoint_skip_for_tokens(args, t, False, 4) for t in (1024, 4096, 16384)] == [4, 2, 1]
    assert "checkpoint skip options ignored" not in caplog.text


def test_skip_selection_validation_and_parser(caplog):
    import anima_train_network as atn

    args = args_for(gradient_checkpointing_skip_blocks=1, anima_ckpt_skip_blocks_by_tokens="1024:all,4096:2")
    atn.validate_checkpoint_skip_args(args)
    assert [atn.checkpoint_skip_for_tokens(args, t, False, 4) for t in (1024, 1025, 4096, 4097)] == [4, 2, 2, 1]
    assert atn.checkpoint_mode_for_tokens(args, 4097, False, 4) == "partial"
    for n1, n2, expected in ((1024, 4096, [4, 2, 1]), (0, 4096, [2, 2, 1]),
                             (1024, 0, [4, 1, 1]), (1024, 1024, [4, 1, 1])):
        shorthand = args_for(gradient_checkpointing_skip_blocks=1, anima_no_checkpoint_max_tokens=n1,
                             anima_half_checkpoint_max_tokens=n2)
        atn.validate_checkpoint_skip_args(shorthand)
        assert [atn.checkpoint_skip_for_tokens(shorthand, t, False, 4) for t in (1024, 4096, 16384)] == expected
    for overrides in (dict(gradient_checkpointing_skip_blocks=-1),
                      dict(anima_ckpt_skip_blocks_by_tokens="1024:1,4096:2"),
                      dict(anima_ckpt_skip_blocks_by_tokens="1024:all", anima_no_checkpoint_max_tokens=1),
                      dict(anima_ckpt_skip_blocks_by_tokens="1024:all", anima_half_checkpoint_max_tokens=1),
                      dict(anima_no_checkpoint_max_tokens=4096, anima_half_checkpoint_max_tokens=1024),
                      dict(gradient_checkpointing_skip_blocks=1, blocks_to_swap=1),
                      dict(anima_ckpt_skip_blocks_by_tokens="1024:2", blocks_to_swap=1),
                      dict(anima_no_checkpoint_max_tokens=1024, blocks_to_swap=1),
                      dict(anima_half_checkpoint_max_tokens=4096, blocks_to_swap=1)):
        with pytest.raises(ValueError):
            atn.validate_checkpoint_skip_args(args_for(**overrides))
    off = args_for(gradient_checkpointing=False, gradient_checkpointing_skip_blocks=2,
                   anima_ckpt_skip_blocks_by_tokens="1024:all")
    atn.validate_checkpoint_skip_args(off)
    assert off.gradient_checkpointing_skip_blocks == 0 and off.anima_ckpt_skip_blocks_by_tokens is None
    assert atn.checkpoint_skip_for_tokens(off, 1024, False, 4) == 0
    assert "ignored" in caplog.text
    parser = atn.setup_parser()
    defaults = parser.parse_args([])
    assert defaults.gradient_checkpointing_skip_blocks == 0 and defaults.anima_ckpt_skip_blocks_by_tokens is None
    parsed = parser.parse_args(["--gradient_checkpointing_skip_blocks", "1", "--anima_ckpt_skip_blocks_by_tokens", "1024:all"])
    assert parsed.gradient_checkpointing_skip_blocks == 1 and parsed.anima_ckpt_skip_blocks_by_tokens == "1024:all"


def test_fixed_skip_cannot_increase_above_numeric_table_tail():
    import anima_train_network as atn

    for spec, n in (("1024:all,4096:3", 20), ("1024:0", 1)):
        with pytest.raises(ValueError, match="gradient_checkpointing_skip_blocks.*non-increasing"):
            atn.validate_checkpoint_skip_args(args_for(gradient_checkpointing_skip_blocks=n,
                                                       anima_ckpt_skip_blocks_by_tokens=spec))
    for spec, n in (("1024:all,4096:3", 3), ("1024:all,4096:3", 0), ("1024:0", 0), ("1024:all", 20)):
        atn.validate_checkpoint_skip_args(args_for(gradient_checkpointing_skip_blocks=n,
                                                  anima_ckpt_skip_blocks_by_tokens=spec))


@pytest.mark.parametrize("n1", [0, 1024])
def test_prepare_bounds_fixed_skip_by_last_shorthand_tier(monkeypatch, n1):
    import anima_train_network as atn

    prepared, enabled = [], []
    monkeypatch.setattr(atn.train_network.NetworkTrainer, "prepare_unet_with_accelerator",
                        lambda self, args, accelerator, unet: prepared.append(unet) or unet)
    model = Namespace(num_blocks=5, enable_gradient_checkpointing=lambda **kw: enabled.append(kw))
    trainer = atn.AnimaNetworkTrainer()
    trainer.is_swapping_blocks = trainer._use_unsloth_offload_checkpointing = False
    args = args_for(gradient_checkpointing_skip_blocks=3, anima_no_checkpoint_max_tokens=n1,
                    anima_half_checkpoint_max_tokens=4096)
    atn.validate_checkpoint_skip_args(args)  # num_blocks unknown at this point
    with pytest.raises(ValueError, match="gradient_checkpointing_skip_blocks.*non-increasing"):
        trainer.prepare_unet_with_accelerator(args, None, model)
    assert prepared == [] and enabled == []
    args.gradient_checkpointing_skip_blocks = 2  # floor(5 / 2), inclusive
    assert trainer.prepare_unet_with_accelerator(args, None, model) is model
    assert model._anima_ckpt_skip == 2 and enabled[-1]["skip_blocks"] == 2
    # With no active HALF band (N1 == N2), the last effective tier is N1:all.
    args.anima_no_checkpoint_max_tokens = 4096
    args.gradient_checkpointing_skip_blocks = 5
    assert trainer.prepare_unet_with_accelerator(args, None, model) is model
    assert enabled[-1]["skip_blocks"] == 5


def test_switch_preserves_fallback_and_avoids_repeated_writes():
    from anima_train_network import apply_checkpointing_for_tokens

    class CountingAnima(anima_models.Anima):
        calls = 0

        def enable_gradient_checkpointing(self, *args, **kwargs):
            self.calls += 1
            super().enable_gradient_checkpointing(*args, **kwargs)

    m = CountingAnima(**{**TOY, "num_blocks": 4})
    args = args_for(gradient_checkpointing_skip_blocks=1, anima_ckpt_skip_blocks_by_tokens="1024:all,4096:2")
    for tokens, k, flags in ((16384, 1, [True]*3+[False]), (1024, 4, [False]*4),
                             (4096, 2, [True]*2+[False]*2), (16384, 1, [True]*3+[False])):
        assert apply_checkpointing_for_tokens(m, args, tokens, False, False) == k
        assert [b.gradient_checkpointing for b in m.blocks] == flags
        before = m.calls
        assert apply_checkpointing_for_tokens(m, args, tokens, False, False) == k
        assert m.calls == before
    assert m.calls == 4 and m._anima_ckpt_skip == 1
    fixed = args_for(gradient_checkpointing_skip_blocks=1)
    assert apply_checkpointing_for_tokens(m, fixed, 1024, False, False) == 1
    assert m.calls == 4  # fixed N is applied during prepare, never rewritten each step


def test_skip_announcements_are_info_once_per_k_and_switches_stay_debug(monkeypatch, caplog):
    import logging
    import anima_train_network as atn

    trainer = atn.AnimaNetworkTrainer()
    trainer.is_swapping_blocks = trainer._use_unsloth_offload_checkpointing = False
    # Stop after the checkpoint switch: no diffusion forward, weights or training needed.
    result = object()
    monkeypatch.setattr(trainer, "get_ileco_noise_pred_and_target", lambda *a, **kw: result)
    model = anima_models.Anima(**{**TOY, "num_blocks": 4})
    accelerator = Namespace(unwrap_model=lambda model: model)
    args = args_for(ileco=True, gradient_checkpointing_skip_blocks=1,
                    anima_ckpt_skip_blocks_by_tokens="1024:all,4096:2")
    caplog.set_level(logging.DEBUG)
    for grid in (64, 128, 256, 64, 64):
        assert trainer.get_noise_pred_and_target(
            args, accelerator, None, torch.zeros(1, 16, grid, grid), None, None, None,
            model, None, torch.float32, True,
        ) is result
    announcements = [r for r in caplog.records if r.getMessage().startswith("checkpointed ")]
    assert len(announcements) == 3
    assert all(r.levelno == logging.INFO for r in announcements)
    assert [r.getMessage().split(" for ")[0] for r in announcements] == [
        "checkpointed 0/4 (last 4 kept)", "checkpointed 2/4 (last 2 kept)", "checkpointed 3/4 (last 1 kept)"]
    switches = [r for r in caplog.records if r.getMessage().startswith("Anima: Gradient checkpointing enabled.")]
    assert len(switches) == 4 and all(r.levelno == logging.DEBUG for r in switches)


def test_prepare_reapplies_offloads_and_checks_bounds_before_accelerator(monkeypatch):
    import anima_train_network as atn

    prepared = []
    monkeypatch.setattr(atn.train_network.NetworkTrainer, "prepare_unet_with_accelerator",
                        lambda self, args, accelerator, unet: prepared.append(unet) or unet)
    for unsloth, cpu, n, spec in ((False, True, 1, None), (True, False, 0, None),
                                 (True, False, 2, "1024:all"), (False, False, 0, "1024:2")):
        model = anima_models.Anima(**{**TOY, "num_blocks": 4})
        model.enable_gradient_checkpointing()
        trainer = atn.AnimaNetworkTrainer()
        trainer.is_swapping_blocks = False
        trainer._use_unsloth_offload_checkpointing = unsloth
        args = args_for(gradient_checkpointing_skip_blocks=n, cpu_offload_checkpointing=cpu,
                        anima_ckpt_skip_blocks_by_tokens=spec)
        assert trainer.prepare_unet_with_accelerator(args, None, model) is model
        assert model._anima_ckpt_skip == n and model._ckpt_skip_blocks == n
        assert [b.gradient_checkpointing for b in model.blocks] == [True]*(4-n)+[False]*n
        assert [b.cpu_offload_checkpointing for b in model.blocks] == [cpu]*(4-n)+[False]*n
        assert [b.unsloth_offload_checkpointing for b in model.blocks] == [unsloth]*(4-n)+[False]*n
        # The largest tier's first micro-step must preserve the prepared flags/cache.
        assert atn.apply_checkpointing_for_tokens(model, args, 16384, unsloth, False) == n
    before = len(prepared)
    for overrides in (dict(gradient_checkpointing_skip_blocks=5), dict(anima_ckpt_skip_blocks_by_tokens="1024:5")):
        with pytest.raises(ValueError):
            trainer.prepare_unet_with_accelerator(args_for(**overrides), None, model)
    assert len(prepared) == before


def test_probe_is_opt_in_and_records_each_full_micro_step(monkeypatch, tmp_path):
    import json
    import anima_train_network as atn

    events = []
    for name, value in (("synchronize", None), ("reset_peak_memory_stats", None),
                        ("max_memory_allocated", 1234), ("memory_reserved", 5678)):
        monkeypatch.setattr(torch.cuda, name, lambda *a, _name=name, _value=value, **kw: events.append(_name) or _value)
    args = args_for(output_dir=str(tmp_path), gradient_checkpointing_skip_blocks=1,
                    anima_ckpt_skip_blocks_by_tokens="1024:all,4096:2")
    accelerator = Namespace(device=torch.device("cuda:0"), process_index=0, unwrap_model=lambda m: m)
    model = Namespace(num_blocks=4, patch_spatial=2)
    monkeypatch.delenv("ANIMA_CKPT_SKIP_PROBE", raising=False)
    trainer = atn.AnimaNetworkTrainer()
    # No hook replacement, clocks, CUDA API calls, token calculation or I/O when unset.
    assert "on_micro_step_start" not in trainer.__dict__ and "on_micro_step_end" not in trainer.__dict__
    trainer.on_micro_step_start(args, accelerator, {}, model)
    trainer.on_micro_step_end(args, accelerator)
    assert events == [] and list(tmp_path.iterdir()) == []

    monkeypatch.setenv("ANIMA_CKPT_SKIP_PROBE", "1")
    trainer = atn.AnimaNetworkTrainer()
    trainer.is_swapping_blocks = False  # normally set by model loading
    for rows, grid in ((1, 64), (2, 64), (1, 256)):
        trainer.on_micro_step_start(args, accelerator, {"latents": torch.zeros(rows, 16, grid, grid)}, model)
        assert events[-1] == "reset_peak_memory_stats"
        if rows == 1 and grid == 64:
            assert not list(tmp_path.glob("*.jsonl"))  # no record before first backward
        trainer.on_micro_step_end(args, accelerator)
    paths = list(tmp_path.glob("*.jsonl"))
    assert len(paths) == 1
    records = [json.loads(line) for line in paths[0].read_text().splitlines()]
    assert [(r["tokens"], r["k"]) for r in records] == [(1024, 4), (2048, 2), (16384, 1)]
    assert all(r["max_allocated"] == 1234 and r["reserved"] == 5678 and r["time"] >= 0 for r in records)
    assert events == ["synchronize", "reset_peak_memory_stats", "synchronize", "max_memory_allocated", "memory_reserved"] * 3


@pytest.mark.parametrize("v3", [False, True])
def test_lokr_gradients_match_full_partial_and_no_checkpoint(monkeypatch, v3):
    from library import lycoris_algo_fixes as laf, lycoris_fast
    from tests import test_anima_ckpt_reuse_review as review

    lycoris_fast.install_fast_lokr_forward()
    laf.apply_module_patches()
    monkeypatch.setitem(review.T.TOY, "attn_mode", "torch")
    monkeypatch.setattr(anima_models, "CKPT_NOGRAD_MERGED", v3)
    monkeypatch.setattr(anima_models, "CKPT_REUSE_ATTN", False)
    monkeypatch.setattr(anima_models, "ADALN_HOIST", False)
    dtype = torch.bfloat16 if v3 else torch.float32
    outputs, grads = [], []
    with torch.backends.mkldnn.flags(enabled=False):
        for k in (0, 2, 4):
            model, net, _ = review.build_model(blocks=4, stream=v3, dtype=dtype)
            model.enable_gradient_checkpointing(skip_blocks=k)
            y, _ = review.forward(model, net, review.micro_inputs(16, 3, v3, dtype), dtype if v3 else None)
            y.float().square().mean().backward()
            outputs.append(y.detach().float())
            actual = {name: p.grad.detach().float().clone() for name, p in net.named_parameters() if p.grad is not None}
            assert actual and any(g.abs().max() > 0 for g in actual.values())
            grads.append(actual)
            # Skipped blocks must never create V3 merged caches on a fresh model.
            if v3 and k:
                assert all(lycoris_fast.ckpt_merged_bytes(b) == 0 for b in model.blocks[4-k:])
    for index in (1, 2):
        torch.testing.assert_close(outputs[index], outputs[0], atol=1e-5 if not v3 else 1e-7, rtol=0 if not v3 else 2**-6)
        assert grads[index].keys() == grads[0].keys()
        for name in grads[0]:
            torch.testing.assert_close(grads[index][name], grads[0][name], atol=1e-5 if not v3 else 1e-7,
                                       rtol=0 if not v3 else 2**-6, msg=lambda msg: f"{name}: {msg}")


def test_saved_tensor_peak_tail_and_alternating_below_front():
    import weakref
    from torch.utils.checkpoint import checkpoint

    class Saved:
        def __init__(self, tensor):
            self.tensor = tensor

    def peak_for(pattern):
        live = peak = 0

        def release(size):
            nonlocal live
            live -= size

        def pack(tensor):
            nonlocal live, peak
            size = tensor.numel() * tensor.element_size()
            live += size
            peak = max(peak, live)
            saved = Saved(tensor)
            weakref.finalize(saved, release, size)
            return saved

        def block(x):
            # One large, unique saved activation, small checkpoint boundary.
            expanded = x.unsqueeze(-1).repeat(1, 1, 128)
            return expanded.sin().mean(-1)

        model = anima_models.Anima(**{**TOY, "num_blocks": 6})
        model.enable_gradient_checkpointing(skip_blocks=3)
        if pattern == "alternating":
            for i, b in enumerate(model.blocks):
                b.gradient_checkpointing = i % 2 == 0
        elif pattern == "front":
            for i, b in enumerate(model.blocks):
                b.gradient_checkpointing = i >= 3
        with torch.autograd.graph.saved_tensors_hooks(pack, lambda saved: saved.tensor):
            x = torch.ones(2, 16, requires_grad=True)
            for b in model.blocks:
                x = checkpoint(block, x, use_reentrant=True) if b.gradient_checkpointing else block(x)
            x.sum().backward()
        assert live == 0
        return peak

    tail, alternating, front = [peak_for(pattern) for pattern in ("tail", "alternating", "front")]
    activation_bytes = 2 * 16 * 128 * 4
    assert tail <= alternating < front, (tail, alternating, front)
    assert front - alternating >= activation_bytes * 0.8


@pytest.mark.parametrize("v3", [False, True])
def test_ten_skip_switches_do_not_recompile_after_regime_warmup(monkeypatch, v3):
    from torch._dynamo.testing import CompileCounter
    from library import anima_block_compile as bc, lycoris_algo_fixes as laf, lycoris_fast
    from tests import test_anima_ckpt_reuse_review as review

    lycoris_fast.install_fast_lokr_forward()
    laf.apply_module_patches()
    torch._dynamo.reset()
    monkeypatch.setitem(review.T.TOY, "attn_mode", "torch")
    monkeypatch.setattr(anima_models, "CKPT_NOGRAD_MERGED", v3)
    monkeypatch.setattr(anima_models, "CKPT_REUSE_ATTN", False)
    monkeypatch.setattr(anima_models, "ADALN_HOIST", False)
    counter = CompileCounter()  # eager backend: trace graphs, no GPU code generation
    model, net, _ = review.build_model(blocks=4, stream=True)
    review.T.compile_toy(model, net, backend=counter, stream_fp32=True)
    seen = []
    try:
        with torch.backends.mkldnn.flags(enabled=False):
            for k in (0, 4, 2, 0, 1, 2, 3, 4, 0, 4, 1, 3, 2):
                model.enable_gradient_checkpointing(skip_blocks=k)
                net.zero_grad(set_to_none=True)
                y, _ = review.forward(model, net, review.micro_inputs(16, 3, True, torch.bfloat16), torch.bfloat16)
                y.float().square().mean().backward()
                seen.append(counter.frame_count)
        assert 0 < seen[2] <= (3 if v3 else 2), seen
        assert seen[3:] == [seen[2]] * 10, seen
    finally:
        bc.restore_blocks(model)
        laf.set_block_compile(False)
        torch._dynamo.reset()
