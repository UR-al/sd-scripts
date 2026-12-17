"""CPU tests for --anima_ckpt_skip_budget_by_tokens (2026-12-18): an activation memory budget for the Blocks that skip
gradient checkpointing, per token tier (anima_train_network.py, library/anima_block_compile.py shared_skip_entry).

* the table parser and the per-micro-step lookup; the start-up validation (needs block compile, checkpointing, skipped
  Blocks and torch's region API; a budget below the flash floor is a warning); the compile cache signature;
* the budgeted entry is taken by the grad-mode calls of un-checkpointed Blocks only (not by a checkpointed Block's first
  pass or recompute, not by validation) and gives eager's output and gradients - under the plain checkpoint, the unsloth
  offload checkpoint and the no-grad first pass with the reused flash attention (the production regime);
* the partitioner receives the budget on the budgeted graph only and saves less there;
* a tier cycle (skip count and budget both changing, the 1024 -> 2048 -> 1536 -> 1024 order) compiles nothing after
  every regime was seen once;
* the trainer sets the budget from the tokens of every micro-step, also when the skip count did not change;
* where dynamo runs the budgeted entry as plain Python (past the recompile limit, a graph break in the Block such as
  --split_attn's) the Block still runs, without a budget, counted and warned about once - the region call would raise
  there; the start-up validation refuses --split_attn and the eager backend, and warns about a budget row whose token
  range has no Block that skips checkpointing.

Run: CUDA_VISIBLE_DEVICES=-1 venv_t214/Scripts/python.exe -B -m pytest tests/test_anima_ckpt_skip_budget.py
"""
import logging
from argparse import Namespace

import pytest
import torch
import torch._dynamo

from library import anima_block_compile as bc
from library import anima_models, lycoris_fast
from library import lycoris_algo_fixes as laf
from tests import _fake_flash as fake_flash
from tests import test_anima_block_compile as T

pytestmark = pytest.mark.skipif(not bc.region_budget_available(),
                                reason="torch.autograd.graph.region_activation_memory_budget needs torch >= 2.14")


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    lycoris_fast.install_fast_lokr_forward()  # the order of test_anima_block_compile._env
    laf.apply_module_patches()
    torch._dynamo.reset()
    bc._warned_oob.clear()
    monkeypatch.setattr(anima_models, "CKPT_NOGRAD_MERGED", False)
    monkeypatch.setattr(anima_models, "CKPT_REUSE_ATTN", False)
    monkeypatch.setattr(anima_models, "CKPT_RECOMPUTE_DIFFS", None)
    monkeypatch.setattr(anima_models, "ADALN_HOIST", False)
    with torch.backends.mkldnn.flags(enabled=False):  # oneDNN has no bf16 backward on some CPUs
        yield
    laf.set_block_compile(False)
    assert lycoris_fast._CKPT_PASS == 0, "a checkpoint pass left lycoris_fast._CKPT_PASS set"
    torch._dynamo.reset()


def production_regime(monkeypatch):
    """--anima_ckpt_nograd_merged + --anima_ckpt_reuse_attn with attn_mode flash (the fake kernel)."""
    fake_flash.install(monkeypatch)
    monkeypatch.setitem(T.TOY, "attn_mode", "flash")
    monkeypatch.setattr(anima_models, "CKPT_NOGRAD_MERGED", True)
    monkeypatch.setattr(anima_models, "CKPT_REUSE_ATTN", True)
    monkeypatch.setattr(anima_models, "CKPT_RECOMPUTE_DIFFS", [])


def perturb(net, seed: int = 7, scale: float = 0.02) -> None:
    """LoKr starts with a zero delta: move every trained parameter so each one matters to the gradients."""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in net.parameters():
            if p.requires_grad and p.is_floating_point():
                p.add_(torch.randn(p.shape, generator=g).to(p.dtype) * scale)


def build(skip: int, num_blocks: int = 4, unsloth: bool = False):
    unet, net, _ = T.build("lokr_dora", num_blocks=num_blocks)
    perturb(net)
    unet.enable_gradient_checkpointing(unsloth_offload=unsloth, skip_blocks=skip)
    return unet, net


def skip_args(**kw):
    return Namespace(**{**dict(gradient_checkpointing=True, gradient_checkpointing_skip_blocks=0,
                              anima_ckpt_skip_blocks_by_tokens="1024:all,4096:24,9216:10",
                              anima_ckpt_skip_budget_by_tokens="1024:1.0,9216:0.7", anima_no_checkpoint_max_tokens=0,
                              anima_half_checkpoint_max_tokens=0, blocks_to_swap=0, cpu_offload_checkpointing=False,
                              anima_block_compile=True), **kw})


# ------------------------------------------------------------------------------------------------- table and validation


def test_budget_table_parser_and_lookup():
    import anima_train_network as atn

    assert atn.parse_ckpt_skip_budget_table(None) == () and atn.parse_ckpt_skip_budget_table("") == ()
    assert atn.parse_ckpt_skip_budget_table(" 1024:1.0, 9216:0.7 ") == ((1024, 1.0), (9216, 0.7))
    assert atn.parse_ckpt_skip_budget_table("4096:0.8,9216:0.7,16384:1") == ((4096, 0.8), (9216, 0.7), (16384, 1.0))
    for spec in ("9216:0.7,1024:1.0", "1024:0.7,1024:0.8", "1024:0", "1024:1.5", "1024:-0.1", "0:0.7", "-1:0.7",
                 "1024", "1024:0.7,", "1024:x", "1024:0.7:1", " ", "1024:nan", "1024.5:0.7", 0.7):
        with pytest.raises(ValueError, match="anima_ckpt_skip_budget_by_tokens"):
            atn.parse_ckpt_skip_budget_table(spec)
    # the agreed table: 512 tier off, 1024 and 1536 tiers 0.7, 2048 tier off (above the last ceiling)
    args = skip_args()
    lookup = [atn.checkpoint_skip_budget_for_tokens(args, t) for t in (256, 1024, 1025, 4096, 4097, 9216, 9217, 16384)]
    assert lookup == [1.0, 1.0, 0.7, 0.7, 0.7, 0.7, 1.0, 1.0]
    assert atn.checkpoint_skip_budget_for_tokens(skip_args(anima_ckpt_skip_budget_by_tokens=None), 4096) == 1.0


def test_budget_validation_and_parser(monkeypatch, caplog):
    import anima_train_network as atn

    atn.validate_checkpoint_skip_args(skip_args())  # the agreed combination
    atn.validate_checkpoint_skip_args(skip_args(anima_ckpt_skip_blocks_by_tokens=None,
                                                gradient_checkpointing_skip_blocks=2))  # a fixed skip count is enough
    for overrides, match in ((dict(anima_block_compile=False), "anima_block_compile"),
                             (dict(anima_ckpt_skip_blocks_by_tokens=None), "skip checkpointing"),
                             (dict(anima_ckpt_skip_budget_by_tokens="1024:2"), "budgets in"),
                             (dict(blocks_to_swap=1), "blocks_to_swap")):
        with pytest.raises(ValueError, match=match):
            atn.validate_checkpoint_skip_args(skip_args(**overrides))
    monkeypatch.setattr(bc, "region_budget_available", lambda: False)
    with pytest.raises(ValueError, match="region_activation_memory_budget"):
        atn.validate_checkpoint_skip_args(skip_args())
    monkeypatch.undo()

    # the budgeted entry has to be one whole graph with a forward / backward split
    for overrides, match in ((dict(split_attn=True), "split_attn"), (dict(anima_block_compile_backend="eager"), "eager")):
        with pytest.raises(ValueError, match=match):
            atn.validate_checkpoint_skip_args(skip_args(**overrides))
        atn.validate_checkpoint_skip_args(skip_args(anima_ckpt_skip_budget_by_tokens="9216:1.0", **overrides))  # all off
    atn.validate_checkpoint_skip_args(skip_args(anima_block_compile_backend="aot_eager"))

    caplog.set_level(logging.WARNING)
    atn.validate_checkpoint_skip_args(skip_args())
    assert "flash" not in caplog.text and "has no effect" not in caplog.text
    # a budget row whose token range has no skipped Block does nothing: said at start-up, per row
    for overrides, rows in ((dict(anima_ckpt_skip_blocks_by_tokens="1024:all"), ["9216:0.7"]),
                            (dict(anima_ckpt_skip_blocks_by_tokens="1024:all,4096:8,9216:0",
                                  anima_ckpt_skip_budget_by_tokens="4096:0.8,9216:0.7,16384:0.9"), ["9216:0.7", "16384:0.9"]),
                            (dict(anima_ckpt_skip_blocks_by_tokens="1024:all", gradient_checkpointing_skip_blocks=2), []),
                            (dict(anima_ckpt_skip_blocks_by_tokens=None, anima_no_checkpoint_max_tokens=1024,
                                  anima_half_checkpoint_max_tokens=4096,
                                  anima_ckpt_skip_budget_by_tokens="4096:0.7,9216:0.8"), ["9216:0.8"]),
                            (dict(anima_ckpt_skip_budget_by_tokens="512:0.7,1024:0.8,16384:0.9"), [])):
        caplog.clear()
        atn.validate_checkpoint_skip_args(skip_args(**overrides))
        warned = [record.getMessage().split("anima_ckpt_skip_budget_by_tokens ")[1].split(" ")[0]
                  for record in caplog.records if "has no effect" in record.getMessage()]
        assert warned == rows, (overrides, caplog.text)
    caplog.clear()
    atn.validate_checkpoint_skip_args(skip_args(anima_ckpt_skip_budget_by_tokens="9216:0.5"))
    assert "below 0.6" in caplog.text and "flash" in caplog.text
    caplog.clear()
    off = skip_args(gradient_checkpointing=False, anima_block_compile=False)  # without checkpointing: dropped, not refused
    atn.validate_checkpoint_skip_args(off)
    assert off.anima_ckpt_skip_budget_by_tokens is None and "anima_ckpt_skip_budget_by_tokens ignored" in caplog.text

    parser = atn.setup_parser()
    assert parser.parse_args([]).anima_ckpt_skip_budget_by_tokens is None
    parsed = parser.parse_args(["--anima_ckpt_skip_budget_by_tokens", "1024:1.0,9216:0.7"])
    assert parsed.anima_ckpt_skip_budget_by_tokens == "1024:1.0,9216:0.7"


def test_compile_signature_takes_only_the_active_budgets(monkeypatch, tmp_path):
    plain = bc.compile_signature([(16, 64)], "inductor", None, "union", True)
    assert bc.compile_signature([(16, 64)], "inductor", None, "union", True, ()) == plain
    assert bc.compile_signature([(16, 64)], "inductor", None, "union", True, [1.0, 1]) == plain  # 1.0 = no budgeted entry
    budgeted = bc.compile_signature([(16, 64)], "inductor", None, "union", True, [1.0, 0.7, 0.7])
    assert budgeted == plain + ";skip_budget=[0.7]"
    assert bc.compile_signature([(16, 64)], "inductor", None, "union", True, [0.8, 0.7]).endswith(";skip_budget=[0.7, 0.8]")
    monkeypatch.setenv("TORCHINDUCTOR_CACHE_DIR", str(tmp_path))
    first = bc.isolate_inductor_cache(plain)
    monkeypatch.setenv("TORCHINDUCTOR_CACHE_DIR", str(tmp_path))
    assert bc.isolate_inductor_cache(budgeted) != first  # a compile cache of its own


def test_compile_blocks_refuses_a_budget_without_the_region_api(monkeypatch):
    unet, net = build(skip=2)
    monkeypatch.setattr(bc, "region_budget_available", lambda: False)
    with pytest.raises(ValueError, match="region_activation_memory_budget"):
        T.compile_toy(unet, net, skip_budgets=[0.7])
    assert unet._block_compile is False
    state = T.compile_toy(unet, net, skip_budgets=[1.0])  # 1.0 needs nothing
    assert state.skip_budget == 1.0


def test_compile_blocks_refuses_a_budget_on_the_eager_backend():
    """The eager backend has no forward / backward split: the budgeted entry would be taken and do nothing."""
    unet, net = build(skip=2)
    with pytest.raises(ValueError, match="eager backend has no partitioner"):
        T.compile_toy(unet, net, backend="eager", skip_budgets=[0.7])
    state = T.compile_toy(unet, net, backend="eager", skip_budgets=[1.0])  # no budget below 1.0: nothing to refuse
    assert state.skip_budget == 1.0
    bc.restore_blocks(unet)


def test_set_skip_budget_needs_a_compiled_model():
    unet, net = build(skip=2)
    bc.set_skip_budget(unet, 0.7)  # no block compile: nothing to set, no error
    assert getattr(unet, "_block_compile_state", None) is None
    state = T.compile_toy(unet, net, skip_budgets=[0.7])
    assert state.skip_budget == 1.0  # off until the trainer sets a tier's budget
    bc.set_skip_budget(unet, 0.7)
    assert state.skip_budget == 0.7
    bc.restore_blocks(unet)
    bc.set_skip_budget(unet, 0.5)
    assert state.skip_budget == 0.7


# -------------------------------------------------------------------------------------------- which calls, same results


@pytest.mark.parametrize("regime", ["plain", "unsloth", "nograd_reuse"])
def test_budgeted_entry_serves_the_skipped_blocks_and_matches_eager(regime, monkeypatch):
    T.bf16_backward_or_skip()
    if regime == "nograd_reuse":
        production_regime(monkeypatch)
    unsloth = regime == "unsloth"
    unet, net = build(skip=2, unsloth=unsloth)
    x, t, ctx, pad = T.inputs(t=[0.3])
    refs = {}  # eager, per skip count (the offload checkpoint's backward rounds differently from an un-checkpointed one)
    for k in (0, 4, 2):
        unet.enable_gradient_checkpointing(unsloth_offload=unsloth, skip_blocks=k)
        refs[k] = T.step(unet, net, x, t, ctx, pad, checkpoint=True)
    ref = refs[2]
    state = T.compile_toy(unet, net, skip_budgets=[0.7])

    off = T.step(unet, net, x, t, ctx, pad, checkpoint=True)
    assert state.budget_calls == 0 and state.eager_calls == 0
    T.assert_same(ref, off, f"{regime}: compiled, budget off")

    bc.set_skip_budget(unet, 0.7)
    calls = state.compiled_calls
    new = T.step(unet, net, x, t, ctx, pad, checkpoint=True)
    # 2 checkpointed Blocks: first pass + recompute; 2 skipped Blocks: one call each, both through the budgeted entry
    assert state.compiled_calls - calls == 6 and state.budget_calls == 2 and state.eager_calls == 0
    T.assert_same(ref, new, f"{regime}: compiled, budget 0.7")
    again = T.step(unet, net, x, t, ctx, pad, checkpoint=True)
    assert state.budget_calls == 4
    T.assert_same(new, again, f"{regime}: second budgeted step")

    with torch.no_grad():  # a no-grad forward of the training-mode model: no partition, so no budgeted entry
        with torch.autocast("cpu", dtype=torch.bfloat16):
            unet(x, t, ctx, padding_mask=pad)
    assert state.budget_calls == 4

    unet.enable_gradient_checkpointing(unsloth_offload=unsloth, skip_blocks=0)  # the 2048 tier: k = 0
    full = T.step(unet, net, x, t, ctx, pad, checkpoint=True)
    assert state.budget_calls == 4  # a budget is set, but no Block skips checkpointing
    T.assert_same(refs[0], full, f"{regime}: every Block checkpointed")

    unet.enable_gradient_checkpointing(unsloth_offload=unsloth, skip_blocks=4)
    bc.set_skip_budget(unet, 1.0)  # the 512 tier: every Block skips, budget off
    T.step(unet, net, x, t, ctx, pad, checkpoint=True)
    assert state.budget_calls == 4
    bc.set_skip_budget(unet, 0.7)
    every = T.step(unet, net, x, t, ctx, pad, checkpoint=True)
    assert state.budget_calls == 8
    T.assert_same(refs[4], every, f"{regime}: every Block skipped, budget 0.7")


def _recording_backend(records):
    """aot_autograd with inductor's decompositions and no codegen; `records` gets (budgets on the forward ops, saved
    bytes) per partitioned (grad) graph."""
    from functorch.compile import min_cut_rematerialization_partition
    from torch._dynamo.backends.common import aot_autograd
    from torch._inductor.decomposition import select_decomp_table
    from torch.fx.traceback import _get_memory_budget_annotation

    def nbytes(node):
        value = node.meta.get("val")
        if not isinstance(value, torch.Tensor):
            return 0
        n = value.element_size()
        for dim in value.shape:
            n *= int(dim.node.hint) if isinstance(dim, torch.SymInt) else int(dim)
        return n

    def partition(joint, joint_inputs, **kw):
        budgets = {_get_memory_budget_annotation(n) for n in joint.graph.nodes if n.op == "call_function"}
        fw, bw = min_cut_rematerialization_partition(joint, joint_inputs, **kw)
        outs = next(n for n in fw.graph.nodes if n.op == "output").args[0][kw["num_fwd_outputs"]:]
        saved = {o for o in outs if hasattr(o, "op") and o.op != "placeholder"}
        records.append((budgets - {None}, sum(nbytes(o) for o in saved)))
        return fw, bw

    def nop(gm, _example_inputs):
        return gm

    return aot_autograd(fw_compiler=nop, bw_compiler=nop, partition_fn=partition, decompositions=select_decomp_table)


def test_partitioner_gets_the_budget_on_the_skipped_blocks_graph_only_and_saves_less():
    """Block 0 checkpointed (the plain checkpoint: a grad first pass through the ordinary entry), Block 1 skipped. Under
    0.7 only the skipped Block's graph carries the budget, and it saves less than the first-pass graph of the same
    forward at the same shapes; under 1.0 no graph carries one (Block 1 is served Block 0's graph)."""
    T.bf16_backward_or_skip()
    for budget in (1.0, 0.7):
        torch._dynamo.reset()
        records = []
        unet, net = build(skip=1, num_blocks=2)
        unet.enable_stream_fp32()  # Block 0 and Block 1 see the same input dtype: one graph per regime
        state = T.compile_toy(unet, net, backend=_recording_backend(records), skip_budgets=[budget])
        bc.set_skip_budget(unet, budget)
        x, t, ctx, pad = T.inputs(latent_hw=(16, 16), t=[0.3])
        T.step(unet, net, x.float(), t.float(), ctx, pad, checkpoint=True)
        budgeted = [saved for budgets, saved in records if budgets]
        if budget == 1.0:
            assert state.budget_calls == 0 and not budgeted, records
        else:
            assert state.budget_calls == 1 and [budgets for budgets, _ in records if budgets] == [{0.7}], records
            assert records[0][0] == set() and 0 < budgeted[0] < records[0][1], records
        bc.restore_blocks(unet)
        laf.set_block_compile(False)


def test_tier_cycle_compiles_nothing_after_every_regime_was_seen(monkeypatch):
    """Skip count and budget change together per micro-step (the 1024 -> 2048 -> 1536 -> 1024 order, then twice more):
    after the first round no new graph, and the budgeted entry is taken exactly by the skipped Blocks of the budgeted
    tiers."""
    from torch._dynamo.testing import CompileCounter

    production_regime(monkeypatch)
    counter = CompileCounter()  # eager backend: dynamo traces, counts frames
    unet, net = build(skip=0)
    unet.enable_stream_fp32()
    state = T.compile_toy(unet, net, backend=counter, stream_fp32=True, skip_budgets=[0.7])
    tiers = {"512": ((4, 4), 4, 1.0), "1024": ((8, 8), 3, 0.7), "1536": ((12, 12), 1, 0.7), "2048": ((16, 16), 0, 1.0)}
    frames, expected_budget_calls = [], 0
    for name in ("1024", "2048", "1536", "1024", "512") + ("1024", "2048", "1536", "1024", "512") * 2:
        hw, k, budget = tiers[name]
        unet.enable_gradient_checkpointing(skip_blocks=k)
        bc.set_skip_budget(unet, budget)
        x, t, ctx, pad = T.inputs(latent_hw=hw, t=[0.3])
        T.step(unet, net, x.float(), t.float(), ctx, pad, checkpoint=True)
        expected_budget_calls += k if budget < 1.0 else 0
        assert state.budget_calls == expected_budget_calls, name
        frames.append(counter.frame_count)
    assert state.eager_calls == 0
    assert frames[5:] == [frames[4]] * 10, frames
    bc.restore_blocks(unet)


@pytest.mark.parametrize("cause", ["recompile_limit", "graph_break"])
def test_a_budgeted_call_dynamo_runs_as_plain_python_keeps_training_without_a_budget(cause, monkeypatch, caplog):
    """region_activation_memory_budget raises outside a compiled region, and dynamo runs the budgeted entry as plain Python
    past its recompile limit and after a graph break inside the region (--split_attn's per-row slice): the Block then runs
    like the ordinary entry does there, eager, with eager's result - no budget, counted, one warning."""
    T.bf16_backward_or_skip()
    caplog.set_level(logging.WARNING)
    if cause == "graph_break":
        monkeypatch.setitem(T.TOY, "split_attn", True)
        grids = [(8, 8), (8, 8)]
    else:
        monkeypatch.setattr(torch._dynamo.config, "recompile_limit", 2)
        grids = [(4, 4), (6, 6), (8, 8), (10, 10), (12, 12)]  # static graphs: one per token count, more than the limit
    unet, net = build(skip=2)
    batches = [T.inputs(latent_hw=hw, t=[0.3]) for hw in grids]
    refs = [T.step(unet, net, *batch, checkpoint=True) for batch in batches]
    laf.prime_module_caches(net)
    laf.plan_block_compile_rows(net, unet, 0)
    state = bc.compile_blocks(unet, bands=[], backend="aot_eager", dynamic="static", recompile_limit=2, isolate_cache=False,
                              skip_budgets=[0.7])
    bc.set_skip_budget(unet, 0.7)
    for hw, batch, ref in zip(grids, batches, refs):
        T.assert_same(ref, T.step(unet, net, *batch, checkpoint=True), f"{cause}: grid {hw}")
    assert state.budget_calls == 2 * len(grids)  # the gate sent every skipped Block to the budgeted entry
    assert 0 < state.unbudgeted_calls <= state.budget_calls
    if cause == "recompile_limit":
        assert state.unbudgeted_calls < state.budget_calls  # the first token counts were compiled under the budget
    assert sum("budget is NOT applied" in record.getMessage() for record in caplog.records) == 1
    bc.restore_blocks(unet)


# ------------------------------------------------------------------------------------------------------- trainer glue


def test_trainer_sets_the_budget_from_every_micro_steps_tokens(monkeypatch, caplog):
    import anima_train_network as atn

    trainer = atn.AnimaNetworkTrainer()
    trainer.is_swapping_blocks = trainer._use_unsloth_offload_checkpointing = False
    trainer._ckpt_skips_logged, trainer._ckpt_budgets_logged = set(), set()
    result = object()  # stop after the checkpoint switch: no diffusion forward
    monkeypatch.setattr(trainer, "get_ileco_noise_pred_and_target", lambda *a, **kw: result)
    model = anima_models.Anima(**{**T.TOY, "num_blocks": 4})
    state = model._block_compile_state = bc.CompiledBlocks()
    accelerator = Namespace(unwrap_model=lambda model: model)
    # 512 and 1024 tiers both skip every Block (the same k): only the tokens tell their budgets apart
    args = skip_args(ileco=True, anima_ckpt_skip_blocks_by_tokens="1024:all,4096:all,9216:2",
                     anima_ckpt_skip_budget_by_tokens="1024:1.0,9216:0.7")

    def micro_step(grid, is_train=True):
        assert trainer.get_noise_pred_and_target(args, accelerator, None, torch.zeros(1, 16, grid, grid), None, None, None,
                                                 model, None, torch.float32, True, is_train=is_train) is result
        return state.skip_budget, model._ckpt_skip_blocks

    caplog.set_level(logging.INFO)
    seen = [micro_step(grid) for grid in (64, 128, 64, 192, 256, 128)]  # 1024 / 4096 / 1024 / 9216 / 16384 / 4096 tokens
    assert seen == [(1.0, 4), (0.7, 4), (1.0, 4), (0.7, 2), (1.0, 0), (0.7, 4)]
    announced = [r.getMessage() for r in caplog.records if r.getMessage().startswith("activation memory budget")]
    assert len(announced) == 2 and announced[0].startswith("activation memory budget 1 ") and "0.7" in announced[1]
    assert micro_step(64, is_train=False) == (0.7, 4)  # validation: not a training micro-step, nothing is switched
    off = skip_args(ileco=True, anima_ckpt_skip_blocks_by_tokens=args.anima_ckpt_skip_blocks_by_tokens,
                    anima_ckpt_skip_budget_by_tokens=None)
    state.skip_budget = 1.0
    trainer.get_noise_pred_and_target(off, accelerator, None, torch.zeros(1, 16, 128, 128), None, None, None, model, None,
                                      torch.float32, True)
    assert state.skip_budget == 1.0
