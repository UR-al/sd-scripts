# CPU unit and integration tests for Routed-LoKr v2 (Option A: library/routed_async_accum.py, library/routed_lokr.py,
# library/routed_group_steps.py, library/routed_lokr_append.py):
#   1) Config parsing, routed_expert_cap_rows, bilingual startup/optimizer refusals, cap unit warning & append factor compat
#   2) RoutedAsyncSampler stratified window-round-robin, cap_rows (700 -> 117 @ G=6), ratio boost & Phase 1 -> 2 switch
#   3) <= 1 expert .grad VRAM invariant across a full multi-route epoch + numerical parity & CAME step/moment freeze
#   4) fp16 inf/nan isolation (shared multi-window grad bit-exact, polluted expert window reset, GradScaler backoff)
#   5) Automatic shared freeze (steps & epoch), requires_grad_(True) guard, exact branch norms & block-compile transition
#   6) Per-group local warmup Tensor-LR identity, mid-window GradScaler save_state/resume & format v1 / append compat

from __future__ import annotations

import argparse
import copy
import json
import logging
import math
from multiprocessing import Value

import lycoris.kohya as kohya
import pytest
import torch

from library import anima_block_compile as bc
from library import lycoris_algo_fixes as laf
from library import lycoris_args, routed_async_accum as raa, routed_group_steps as rgs, routed_lokr, train_util
from tests.test_lycoris_algo_fixes import loss_fn, make_batch, make_model
from tests.test_routed_group_steps import _RoutedRows, _group, _loader
from tests.test_routed_lokr import (  # noqa: F401  (_env autouse fixture, came_cls fixture)
    BASE_NET_KW,
    LOG,
    TOY_ANIMA,
    _env,
    _toy_anima_inputs,
    came_cls,
    make_routed_net,
    perturb_routed_network,
)


def _parse(**overrides) -> routed_lokr.RoutedLokrConfig:
    kw = dict(
        routed_triggers="@a,@b,@c",
        routed_labels="A,B,C",
        shared_factor="8",
        shared_full_matrix="True",
        expert_algo="lokr",
        expert_factor="4",
        expert_full_matrix="True",
        expert_lr_ratio="1.0",
    )
    kw.update(overrides)
    return routed_lokr.parse_config(kw)


# ======================================================================================================================
# 1) config parsing, cap_rows, bilingual startup refusals & append legacy factor tolerance
# ======================================================================================================================


def test_parse_config_and_startup_refusals(tmp_path, caplog):
    cfg = _parse(
        routed_async_accum="True",
        routed_shared_accum="20",
        routed_expert_accum="6",
        routed_shared_freeze_epoch="2",
        routed_local_warmup_steps="35",
        routed_expert_ratio="1,2,1",
        routed_expert_cap_rows="700,0,350",
    )
    assert cfg.async_accum is True
    assert cfg.shared_accum == 20 and cfg.expert_accum == 6
    assert cfg.shared_freeze_epoch == 2 and cfg.shared_freeze_steps == 0
    assert cfg.local_warmup_steps == 35
    assert cfg.expert_ratio == (1.0, 2.0, 1.0)
    assert cfg.expert_cap is None and cfg.expert_cap_rows == (700, 0, 350)
    # 700 rows @ G=6 -> ceil(700/6) = 117 windows (702 rows); @ G=10 -> 70 windows (700 rows)
    assert rgs.effective_expert_cap(cfg, 6) == (117, 0, 59)
    assert rgs.effective_expert_cap(cfg, 10) == (70, 0, 35)

    # Default effective_shared_accum = max(grad_accum_base, K_trainable * G_expert) when omitted
    auto_shared = _parse(routed_async_accum=True, routed_expert_accum=6)
    assert raa.effective_shared_accum(auto_shared, grad_accum_base=10) == 18  # 3 trainable experts * 6
    assert raa.effective_shared_accum(cfg, grad_accum_base=10) == 20  # explicit override wins

    # Defaults unchanged when omitted
    plain = _parse()
    assert plain.async_accum is False and plain.shared_accum is None and plain.expert_accum is None
    assert plain.shared_freeze_steps == 0 and plain.shared_freeze_epoch == 0 and plain.local_warmup_steps == 0
    assert plain.expert_cap is None and plain.expert_cap_rows is None

    # Mutual exclusions & value range errors (bilingual)
    bad_cases = [
        (dict(routed_async_accum=True, routed_group_steps=True), "cannot be combined with routed_group_steps"),
        (dict(routed_shared_accum=10), "routed_shared_accum needs routed_async_accum=true"),
        (dict(routed_expert_accum=6), "routed_expert_accum needs routed_async_accum=true"),
        (dict(routed_local_warmup_steps=10), "routed_local_warmup_steps needs routed_async_accum=true"),
        (dict(routed_async_accum=True, routed_shared_accum=0), "routed_shared_accum=0"),
        (dict(routed_async_accum=True, routed_expert_accum=-1), "routed_expert_accum=-1"),
        (dict(routed_async_accum=True, routed_local_warmup_steps=-2), "routed_local_warmup_steps=-2"),
        (dict(routed_shared_freeze_steps=-1), "routed_shared_freeze_steps=-1"),
        (dict(routed_shared_freeze_epoch=-1), "routed_shared_freeze_epoch=-1"),
        (dict(routed_shared_freeze_steps=50, routed_shared_freeze_epoch=2), "at most one"),
        (dict(routed_expert_ratio="1,1,1"), "needs routed_group_steps=true"),
        (dict(routed_expert_cap="5,5,5"), "needs routed_group_steps=true"),
        (dict(routed_expert_cap_rows="700,700,700"), "needs routed_group_steps=true"),
        (dict(routed_async_accum=True, routed_expert_cap="70,70,70", routed_expert_cap_rows="700,700,700"), "at most one"),
        (dict(routed_async_accum=True, routed_expert_cap_rows="700,700"), "has 2 values, expected 3"),
    ]
    for kw, match in bad_cases:
        with pytest.raises(ValueError, match=match) as exc:
            _parse(**kw)
        assert " / routed-lokr: " in str(exc.value)

    # routed_parent cannot combine with shared_freeze_*, AND generic "factor=4" in config_anima29_routed.toml
    # does NOT falsely block appending onto a shared_factor=8 parent (explicit shared_factor=4 still refuses!).
    parent_net = make_routed_net(
        make_model(seed=1),
        routed_triggers="@a,@b",
        routed_labels="A,B",
        shared_factor="8",
        shared_full_matrix="True",
        expert_factor="4",
        expert_full_matrix="True",
    )
    parent_file = str(tmp_path / "parent_f8.safetensors")
    parent_net.save_weights(parent_file, torch.float16, {})
    with pytest.raises(ValueError, match="routed_parent"):
        routed_lokr.parse_config({"routed_parent": parent_file, "routed_triggers": "@c", "routed_shared_freeze_epoch": "1"})

    app_cfg = routed_lokr.parse_config(
        {
            "routed_parent": parent_file,
            "routed_triggers": "@c",
            "factor": "4",
            "full_matrix": "True",
            "expert_factor": "4",
            "expert_full_matrix": "True",
        }
    )
    assert app_cfg.shared_factor == 8 and app_cfg.expert_factor == 4 and app_cfg.frozen_experts == 2

    with pytest.raises(ValueError, match="disagree"):
        routed_lokr.parse_config({"routed_parent": parent_file, "routed_triggers": "@c", "shared_factor": "4"})

    # check_args refusals (including float lr_warmup_steps = 0.2 double-warmup check & cap unit warning!)
    group = _group()
    ok_args = argparse.Namespace(
        step_rows=0,
        batch_loss_norm_rows=0,
        dataset_class=None,
        lr_warmup_steps=0,
        scale_weight_norms=None,
        gradient_accumulation_steps=10,
        network_args=[],
    )
    async_cfg = _parse(routed_async_accum=True, routed_local_warmup_steps=20)
    raa.check_args(ok_args, group, async_cfg, num_processes=1, seed_given=True)

    # Window-unit cap + G_expert=6 != grad_accum=10 emits a clear warning recommending routed_expert_cap_rows
    win_cap_cfg = _parse(routed_async_accum=True, routed_expert_accum=6, routed_expert_cap="70,70,70")
    with caplog.at_level(logging.WARNING, logger="library.routed_async_accum"):
        raa.check_args(ok_args, group, win_cap_cfg, num_processes=1, seed_given=True)
    assert any("routed_expert_cap_rows" in rec.message for rec in caplog.records)
    summ = raa.summary_lines({0: rgs.RouteCount(0, 500, 70, 0, 0, 84)}, win_cap_cfg, grad_accum_base=10)
    assert any("WARNING" in line and "routed_expert_cap_rows" in line for line in summ)

    for bad_warm in (50, 0.2, "0.15"):
        with pytest.raises(ValueError, match="double warmup"):
            raa.check_args(argparse.Namespace(**{**vars(ok_args), "lr_warmup_steps": bad_warm}), group, async_cfg, 1, True)
        routed_lokr.set_active_config(async_cfg)
        with pytest.raises(ValueError, match="double warmup"):
            laf.check_routed_lokr_args(argparse.Namespace(lr_warmup_steps=bad_warm))

    with pytest.raises(ValueError, match="fixed seed"):
        raa.check_args(ok_args, group, async_cfg, 1, seed_given=False)
    with pytest.raises(ValueError, match="single process"):
        raa.check_args(ok_args, group, async_cfg, num_processes=2, seed_given=True)
    with pytest.raises(ValueError, match="step_rows"):
        raa.check_args(argparse.Namespace(**{**vars(ok_args), "step_rows": 8}), group, async_cfg, 1, True)
    with pytest.raises(ValueError, match="batch_loss_norm_rows"):
        raa.check_args(argparse.Namespace(**{**vars(ok_args), "batch_loss_norm_rows": 8}), group, async_cfg, 1, True)
    with pytest.raises(ValueError, match="scale_weight_norms"):
        raa.check_args(argparse.Namespace(**{**vars(ok_args), "scale_weight_norms": 1.0}), group, async_cfg, 1, True)
    with pytest.raises(ValueError, match="weight_noise_sigma"):
        raa.check_args(
            argparse.Namespace(**{**vars(ok_args), "network_args": ["weight_noise_sigma=0.01"]}),
            group,
            async_cfg,
            1,
            True,
        )

    # check_optimizer refusals (step_func & Schedule-Free counters)
    class _StepFuncOpt:
        param_groups = [{"params": []}]

        def step_func(self, loss):
            pass

    class _SchedFreeOpt:
        param_groups = [{"params": [], "k": 0, "weight_sum": 0.0}]

    with pytest.raises(ValueError, match="step_func"):
        raa.check_optimizer(_StepFuncOpt(), async_cfg)
    with pytest.raises(ValueError, match="weight_sum"):
        raa.check_optimizer(_SchedFreeOpt(), async_cfg)


# ======================================================================================================================
# 2) RoutedAsyncSampler: window-round-robin, cap_rows, ratio boost & Phase 1 -> Phase 2 switch
# ======================================================================================================================


def test_shared_order_is_opt_in_for_async_routed_lokr_only():
    args = argparse.Namespace(network_module="lycoris.kohya", network_args=["algo=lokr", "dora_wd=True"])
    assert routed_lokr.config_from_args(args) is None
    args.network_args = ["algo=routed-lokr", "routed_triggers=@a,@b", "routed_async_accum=True"]
    default = routed_lokr.config_from_args(args)
    assert default.shared_order == "stratified"
    args.network_args.append("routed_shared_order=balanced")
    balanced = routed_lokr.config_from_args(args)
    assert balanced.shared_order == "balanced"
    counts = rgs.window_counts({0: 10, 1: 12}, 2)
    assert any("routed_shared_order=balanced" in line for line in raa.summary_lines(counts, balanced, 2))
    info = json.loads(raa.metadata(counts, balanced, 2, seed=42)["ss_routed_group_windows"])
    assert info["shared_order"] == "balanced"
    assert "shared_order" not in json.loads(raa.metadata(counts, default, 2)["ss_routed_group_windows"])
    with pytest.raises(ValueError, match="routed_shared_order needs routed_async_accum"):
        _parse(routed_group_steps=True, routed_shared_order="balanced")
    with pytest.raises(ValueError, match="routed_shared_order"):
        _parse(routed_async_accum=True, routed_shared_order="misspelled")


def test_balanced_shared_order_spreads_base_windows_and_preserves_expert_work():
    # Six frequent routes and one rare route, 43 base windows per epoch.
    # A shared update spans 7 windows, so the update boundaries drift each epoch.
    sizes = [13, 15, 20, 21, 19, 2, 30]
    rows = [[r] * size for r, size in enumerate(sizes)]
    options = dict(
        routed_triggers="a,b,c,d,e,f,g", routed_labels="A,B,C,D,E,F,G",
        routed_async_accum=True, routed_expert_accum=2, routed_shared_accum=14,
        routed_expert_cap="7,7,7,7,7,0,7", routed_expert_ratio="7,7,7,7,7,3,7",
    )
    epoch = Value("i", 1)

    def sampler(**overrides):
        ds = _RoutedRows(rows, seed=42, prefix="artists")
        return raa.RoutedAsyncSampler(train_util.DatasetGroup([ds]), _parse(**options, **overrides), 2, 42, epoch)

    original = sampler()
    balanced = sampler(routed_shared_order="balanced")
    shared_routes = []
    for ep in range(1, 8):
        epoch.value = ep
        default = list(original)
        planned = original.plan_windows(ep)
        assert [item[:3] for item in default] == rgs.flatten(raa.interleave_route_windows(planned, 42, ep))
        ordered = list(balanced)
        assert ordered == list(balanced)
        assert len(ordered) == len(default) == 90
        assert sorted(ordered) == sorted(default)
        assert all(ordered[i] == item for i, item in enumerate(default) if item[2])
        for route in range(7):
            before = [item for item in default if item[1] == route and not item[2]]
            after = [item for item in ordered if item[1] == route and not item[2]]
            assert before == after
        for first, second in zip(ordered[::2], ordered[1::2]):
            assert first[1:3] == second[1:3]
            if not first[2]:
                shared_routes.append(first[1])

    updates = [set(shared_routes[i:i+7]) for i in range(0, len(shared_routes), 7)]
    assert len(updates) == 43
    assert all({0, 1, 2, 3, 4, 6} <= routes for routes in updates)
    assert sum(len(routes) == 7 for routes in updates) == 7

    # A fresh sampler must reproduce an epoch directly, including its carry.
    assert list(sampler(routed_shared_order="balanced")) == ordered
    balanced.set_shared_frozen(True)
    original.set_shared_frozen(True)
    assert list(balanced) == list(original)


def test_sampler_window_round_robin_cap_rows_and_phase_switch():
    ds0 = _RoutedRows([[0] * 14 + [1] * 7, [2] * 5 + [0] * 4], seed=13, prefix="d0")
    ds1 = _RoutedRows([[1] * 5 + [2] * 3 + [None] * 4], seed=13, prefix="d1")
    group = train_util.DatasetGroup([ds0, ds1])
    ev = Value("i", 1)

    # routed_expert_cap_rows="12,0,0":
    #   at G_expert=4 -> ceil(12/4)=3 base windows (12 rows, capped from ceil(18/4)=5)
    #   at G_expert=6 -> ceil(12/6)=2 base windows (12 rows, capped from ceil(18/6)=3)
    cfg4 = _parse(
        routed_async_accum=True,
        routed_shared_accum=12,
        routed_expert_accum=4,
        routed_expert_cap_rows="12,0,0",
        routed_expert_ratio="1,1,1",
        routed_unmatched="shared_only",
    )
    cfg6 = _parse(
        routed_async_accum=True,
        routed_expert_accum=6,
        routed_expert_cap_rows="12,0,0",
        routed_unmatched="shared_only",
    )
    sampler6 = raa.RoutedAsyncSampler(group, cfg6, grad_accum_base=10, seed=99, epoch_value=ev)
    assert sampler6.counts[0].base == 2 and sampler6.counts[0].capped_from == 3

    sampler = raa.RoutedAsyncSampler(group, cfg4, grad_accum_base=10, seed=99, epoch_value=ev)
    expected_len = rgs.steps_per_epoch(sampler.counts) * 4
    assert len(sampler) == expected_len
    assert sampler.counts[0].base == 3 and sampler.counts[0].capped_from == 5
    # unit = max(3, ceil(12/4)=3, ceil(8/4)=2) = 3 -> route 2 gets 1 boost window
    assert sampler.counts[2].boost == 1

    # Determinism: planning epoch 1 twice yields the exact same sequence
    items_e1_a = sampler.plan_items(1)
    items_e1_b = sampler.plan_items(1)
    assert items_e1_a == items_e1_b and len(items_e1_a) == expected_len

    # Phase 1: EVERY 4-item window is contiguous single-route & duplicate-free, while consecutive windows interleave routes!
    win_routes = []
    for start in range(0, len(items_e1_a), 4):
        chunk = items_e1_a[start : start + 4]
        assert len({it[1] for it in chunk}) == 1
        assert len({it[2] for it in chunk}) == 1
        assert len({it[3] for it in chunk}) == 4  # duplicate-free window preserved
        win_routes.append(chunk[0][1])
    assert len(set(win_routes[:3])) >= 2  # consecutive windows cycle across routes

    # Fetch through real DataLoader -> DatasetGroup.__getitem__ verifies every planned key & route
    batches_p1 = list(_loader(group, sampler, ev))
    assert len(batches_p1) == expected_len
    boost_rows = [b for b in batches_p1 if b["routed_expert_only"]]
    assert len(boost_rows) == 4 and all(int(b["route_expert_ids"][0]) == 2 for b in boost_rows)

    # Switch to Phase 2 (shared frozen) for epoch 2: contiguous 4-item route windows, exact same total length!
    sampler.set_shared_frozen(True)
    ev.value = 2
    batches_p2 = list(_loader(group, sampler, ev))
    assert len(batches_p2) == expected_len
    for start in range(0, len(batches_p2), 4):
        w = batches_p2[start : start + 4]
        routes = {int(b["route_expert_ids"][0]) if "route_expert_ids" in b else -1 for b in w}
        flags = {bool(b["routed_expert_only"]) for b in w}
        assert len(routes) == 1 and len(flags) == 1


# ======================================================================================================================
# 3) <= 1 expert .grad VRAM invariant + numerical parity & CAME step/moment freeze
# ======================================================================================================================


def _loss_fp32(model, batch):
    """Exact fp32 forward/loss (no bfloat16 autocast quantization) for 1e-6 numerical parity assertions."""
    h, _ = model(batch["x"].float(), batch["c"].float())
    return torch.nn.functional.mse_loss(h.float(), batch["y"].float())


def _build_net_and_came(came_cls, *, model_dtype=torch.bfloat16, **net_overrides):
    kw = dict(
        routed_triggers="@a,@b,@c",
        routed_labels="A,B,C",
        shared_factor="8",
        shared_full_matrix="True",
        expert_algo="lokr",
        expert_factor="4",
        expert_full_matrix="True",
        expert_lr_ratio="1.0",
        routed_async_accum="True",
    )
    kw.update(net_overrides)
    model = make_model(seed=17, dtype=model_dtype)
    net = make_routed_net(model, **kw)
    cfg = laf._routed_lokr_modules(net)[0].cfg
    perturb_routed_network(net, seed=31, scale=0.05)
    res = net.prepare_optimizer_params(None, 1e-3, 1e-3)
    groups = res[0] if isinstance(res, tuple) else res
    opt = came_cls(groups, lr=1e-3, weight_decay=0.01, state_storage_dtype="float32")
    return model, net, cfg, opt


def test_single_expert_grad_vram_invariant_and_numerical_parity(came_cls):
    # Part A: Full multi-route epoch through RoutedAsyncSampler + RoutedAsyncController proves AT MOST 1 expert
    # holds non-None p.grad at ANY micro-step (preventing +3.87 GiB multi-expert grad OOM on 32 GB GPUs)!
    torch.manual_seed(41)
    ds = _RoutedRows([[0, 0, 0, 1, 1, 1], [2, 2, 2, 0, 0, 0, 1, 1, 1]], seed=7, prefix="v")
    group = train_util.DatasetGroup([ds])
    ev = Value("i", 1)
    model_v, net_v, cfg_v, opt_v = _build_net_and_came(came_cls, routed_expert_accum="3")  # auto G_shared = 3*3 = 9
    assert raa.effective_shared_accum(cfg_v, grad_accum_base=5) == 9
    sampler_v = raa.RoutedAsyncSampler(group, cfg_v, grad_accum_base=5, seed=7, epoch_value=ev)
    ctrl_v = raa.RoutedAsyncController(net_v, opt_v, cfg_v, grad_accum_base=5, sampler=sampler_v)

    for step_idx, batch in enumerate(_loader(group, sampler_v, ev)):
        route = int(batch["route_expert_ids"][0])
        xonly = bool(batch["routed_expert_only"])
        x = make_batch(500 + step_idx, B=1)
        ctrl_v.before_micro_step([route], expert_only=xonly, optimizer=opt_v)
        laf.set_route_experts(net_v, [route], expert_only=xonly)
        (loss_fn(model_v, x) / 5.0).backward()
        laf.clear_route_experts(net_v)
        ctrl_v.after_micro_step(opt_v, max_grad_norm=1.0)
        resident_experts = sum(
            1 for e in range(3) if any(p.grad is not None for p in ctrl_v.target_params[f"expert_{e}"])
        )
        assert resident_experts <= 1, f"step {step_idx}: {resident_experts} experts held .grad simultaneously!"
    ctrl_v.on_epoch_end(1)
    assert all(ctrl_v.acc_count[f"expert_{e}"] == 0 for e in range(3))

    # Part B: Numerical parity (atol=1e-6) against standalone 3-sample CAME update + CAME group['step'] freeze
    torch.manual_seed(123)
    kw_b = dict(
        routed_shared_accum="4",
        routed_expert_accum="3",
        routed_expert_ratio="1,1,1",
    )
    model, net, cfg, opt = _build_net_and_came(came_cls, model_dtype=torch.float32, **kw_b)
    ref_model, ref_net, _, ref_opt = _build_net_and_came(came_cls, model_dtype=torch.float32, **kw_b)
    ref_groups = ref_opt.param_groups

    ctrl = raa.RoutedAsyncController(net, opt, cfg, grad_accum_base=5)
    mods = laf._routed_lokr_modules(net)
    ref_mods = laf._routed_lokr_modules(ref_net)

    def snap_expert(ms, e):
        return [p.detach().clone() for m in ms for p in m.experts[e].parameters()] + [
            m.expert_dora_delta[e].detach().clone() for m in ms
        ]

    def snap_shared(ms):
        return [p.detach().clone() for m in ms for p in m.shared.parameters()] + [
            m.dora_scale.detach().clone() for m in ms
        ]

    e0_init = snap_expert(mods, 0)
    e1_init = snap_expert(mods, 1)
    e2_init = snap_expert(mods, 2)
    s_init = snap_shared(mods)

    # Stream: (0, False), (1, False), (0, True [boost]), (2, False), (0, False)
    # At step 4: expert_0 hits 3 samples & shared hits 4 non-boost samples; experts 1 & 2 stay at CAME step 0.
    stream = [
        (0, False, make_batch(101, B=1)),
        (1, False, make_batch(102, B=1)),
        (0, True, make_batch(103, B=1)),
        (2, False, make_batch(104, B=1)),
        (0, False, make_batch(105, B=1)),
    ]

    for step_idx, (route, xonly, x) in enumerate(stream):
        ctrl.before_micro_step([route], expert_only=xonly, optimizer=opt)
        laf.set_route_experts(net, [route], expert_only=xonly)
        (_loss_fp32(model, x) / 5.0).backward()
        laf.clear_route_experts(net)
        outcome = ctrl.after_micro_step(opt, max_grad_norm=1.0)
        if step_idx < 4:
            assert outcome.stepped == ()
            assert all(torch.equal(a, b) for a, b in zip(snap_expert(mods, 0), e0_init))
            assert all(torch.equal(a, b) for a, b in zip(snap_shared(mods), s_init))
            assert all(g.get("step", 0) == 0 for g in opt.param_groups)
        else:
            assert set(outcome.stepped) == {"shared", "expert_0"}

    assert all(torch.equal(a, b) for a, b in zip(snap_expert(mods, 1), e1_init))
    assert all(torch.equal(a, b) for a, b in zip(snap_expert(mods, 2), e2_init))
    assert ctrl.acc_count["expert_1"] == 1 and ctrl.acc_count["expert_2"] == 1
    assert ctrl.acc_count["expert_0"] == 0 and ctrl.acc_count["shared"] == 0
    assert ctrl.local_step["expert_0"] == 1 and ctrl.local_step["shared"] == 1
    assert ctrl.local_step["expert_1"] == 0 and ctrl.local_step["expert_2"] == 0
    for grp in ctrl.target_groups["expert_1"] + ctrl.target_groups["expert_2"]:
        assert grp.get("step", 0) == 0 and all(p.grad is not None for p in grp["params"])
    for grp in ctrl.target_groups["expert_0"] + ctrl.target_groups["shared"]:
        assert grp.get("step", 0) == 1 and all(p.grad is None for p in grp["params"])

    ref_net.zero_grad(set_to_none=True)
    for route, _, x in (stream[0], stream[2], stream[4]):
        laf.set_route_experts(ref_net, [route], expert_only=True)
        (_loss_fp32(ref_model, x) / 3.0).backward()
        laf.clear_route_experts(ref_net)
    ref_e0_params = [p for grp in ref_groups if "expert_0" in grp["name"] for p in grp["params"]]
    torch.nn.utils.clip_grad_norm_(ref_e0_params, 1.0)
    ref_opt.step()

    for got, expected in zip(snap_expert(mods, 0), snap_expert(ref_mods, 0)):
        assert torch.allclose(got, expected, atol=1e-6, rtol=1e-6)


# ======================================================================================================================
# 4) fp16 inf/nan isolation (shared stashed bit-exact, expert in-place cleanly reset) & GradScaler backoff
# ======================================================================================================================


def test_fp16_inf_nan_isolation_and_grad_scaler_backoff(came_cls):
    model, net, cfg, opt = _build_net_and_came(
        came_cls, model_dtype=torch.float32, routed_shared_accum="4", routed_expert_accum="3"
    )
    scaler = torch.amp.GradScaler("cpu", enabled=True, init_scale=4096.0, backoff_factor=0.5, growth_interval=100)
    _ = scaler.scale(torch.tensor(1.0))
    wrapped_opt = argparse.Namespace(optimizer=opt, scaler=scaler)

    ctrl = raa.RoutedAsyncController(net, wrapped_opt, cfg, grad_accum_base=4)
    batches = [make_batch(200 + i, B=1) for i in range(3)]

    # Reference clean 3-sample unscaled mean gradient for shared
    ref_model, ref_net, _, _ = _build_net_and_came(
        came_cls, model_dtype=torch.float32, routed_shared_accum="4", routed_expert_accum="3"
    )
    ref_net.zero_grad(set_to_none=True)
    for x in batches:
        laf.set_route_experts(ref_net, [0])
        (_loss_fp32(ref_model, x) / 3.0).backward()
        laf.clear_route_experts(ref_net)
    ref_shared_grads = {
        name: p.grad.detach().clone()
        for name, p in ref_net.named_parameters()
        if (".shared." in name or name.endswith(".dora_scale")) and p.grad is not None
    }

    # Accumulate first 2 clean samples under scale=4096.0 and grad_accum_base=4
    for x in batches[:2]:
        ctrl.before_micro_step([0], optimizer=wrapped_opt)
        laf.set_route_experts(net, [0])
        ((_loss_fp32(model, x) / 4.0) * scaler.get_scale()).backward()
        laf.clear_route_experts(net)
        out = ctrl.after_micro_step(wrapped_opt)
        assert not out.overflow and out.stepped == ()

    shared_saved_after_2 = {
        name: p.grad.detach().clone()
        for name, p in net.named_parameters()
        if (".shared." in name or name.endswith(".dora_scale")) and p.grad is not None
    }
    assert len(shared_saved_after_2) > 0 and ctrl.acc_count["expert_0"] == 2

    # Inject inf then nan on micro-step 3:
    #   - shared's stashed 2-sample grad stays 100% bit-identical (multi-window accumulation protected!)
    #   - expert_0's in-place partial window is cleanly reset (acc_count == 0, p.grad is None, zero inf/nan leak)
    #   - GradScaler backs off 4096 -> 2048 -> 1024
    for bad_val, expected_scale in ((float("inf"), 2048.0), (float("nan"), 1024.0)):
        ctrl.before_micro_step([0], optimizer=wrapped_opt)
        laf.set_route_experts(net, [0])
        ((_loss_fp32(model, batches[2]) / 4.0) * scaler.get_scale()).backward()
        laf.clear_route_experts(net)
        ctrl.target_params["expert_0"][0].grad.view(-1)[0] = bad_val
        out = ctrl.after_micro_step(wrapped_opt)
        assert out.overflow is True and out.stepped == ()
        assert scaler.get_scale() == expected_scale
        assert ctrl.acc_count["shared"] == 2
        assert ctrl.acc_count["expert_0"] == 0
        assert all(p.grad is None for p in ctrl.target_params["expert_0"])
        for name, prev_g in shared_saved_after_2.items():
            cur_g = dict(net.named_parameters())[name].grad
            assert cur_g is not None and torch.equal(cur_g, prev_g)

    # Clean 3rd sample at backed-off scale 1024.0 merges exact 3-sample unscaled mean into shared!
    ctrl.before_micro_step([0], optimizer=wrapped_opt)
    laf.set_route_experts(net, [0])
    ((_loss_fp32(model, batches[2]) / 4.0) * scaler.get_scale()).backward()
    laf.clear_route_experts(net)
    out = ctrl.after_micro_step(wrapped_opt)
    assert not out.overflow and ctrl.acc_count["shared"] == 3 and ctrl.acc_count["expert_0"] == 1
    for name, exp_g in ref_shared_grads.items():
        got_g = dict(net.named_parameters())[name].grad
        # shared accumulated with alpha = 4/(scale*4) -> sum of 3 samples divided by 4; multiply by 4/3 -> mean of 3!
        assert torch.allclose(got_g * (4.0 / 3.0), exp_g, atol=1e-6, rtol=1e-6)

    # Overflow remainder alignment at the planned window boundary, before changing routes:
    # expert_0 saw 2 clean + 1 inf (dropped 3) + 1 nan (dropped 1) + 1 clean -> acc_count=1, epoch_overflows=4.
    # One more clean sample completes the damaged window. Neither expert window should be stepped.
    ctrl.before_micro_step([0], optimizer=wrapped_opt)
    laf.set_route_experts(net, [0])
    ((_loss_fp32(model, batches[0]) / 4.0) * scaler.get_scale()).backward()
    laf.clear_route_experts(net)
    ctrl.after_micro_step(wrapped_opt)
    assert ctrl.acc_count["expert_0"] == 0 and ctrl.epoch_overflows["expert_0"] == 6
    assert ctrl.local_step["expert_0"] == 0 and ctrl.local_step["shared"] == 1
    assert all(p.grad is None for p in ctrl.target_params["expert_0"])
    ctrl.on_epoch_end(1)
    assert ctrl.acc_count["expert_0"] == 0

    # Without an overflow, a non-zero expert remainder at epoch end raises RuntimeError
    ctrl.acc_count["expert_1"] = 1
    ctrl.epoch_overflows["expert_1"] = 0
    with pytest.raises(RuntimeError, match="acc_count=1/3"):
        ctrl.on_epoch_end(2)


@pytest.mark.parametrize("bad_rows", [(1,), (2,), (3,), (2, 5), (1, 2)])
def test_overflow_does_not_carry_expert_gradients_into_the_next_window(tmp_path, came_cls, bad_rows):
    model, net, cfg, opt = _build_net_and_came(
        came_cls, model_dtype=torch.float32, routed_expert_accum="3", routed_shared_accum="4"
    )
    scaler = torch.amp.GradScaler("cpu", init_scale=4096.0, growth_interval=100)
    wrapped = argparse.Namespace(optimizer=opt, scaler=scaler)
    ctrl = raa.RoutedAsyncController(net, wrapped, cfg, grad_accum_base=3)

    # A damaged A window, an expert-only B window, then intact C and A windows.
    for row, route in enumerate([0] * 3 + [1] * 3 + [2] * 3 + [0] * 3, 1):
        boost = route == 1
        ctrl.before_micro_step([route], expert_only=boost, optimizer=wrapped)
        laf.set_route_experts(net, [route], expert_only=boost)
        scaler.scale(_loss_fp32(model, make_batch(500 + row, B=1)) / 3.0).backward()
        laf.clear_route_experts(net)
        if row in bad_rows:
            ctrl.target_params[f"expert_{route}"][0].grad.view(-1)[0] = float("inf")
        result = ctrl.after_micro_step(wrapped, max_grad_norm=1.0)
        assert result.overflow == (row in bad_rows)
        for e in range(3):
            if e != route or row % 3 == 0:
                assert all(p.grad is None for p in ctrl.target_params[f"expert_{e}"]), (row, e)
                assert ctrl.acc_count[f"expert_{e}"] == 0
                assert f"expert_{e}" not in ctrl.expert_accum_scale
        if row == 2:
            # Resume inside the first window, before its last row settles the overflow.
            ctrl.save_state(str(tmp_path))
            ctrl = raa.RoutedAsyncController(net, wrapped, cfg, grad_accum_base=3)
            assert ctrl.load_state(str(tmp_path))

    # Only the affected expert windows are lost. Shared keeps every finite, non-boost row.
    good_shared = 9 - sum(row <= 3 for row in bad_rows)
    assert ctrl.local_step == {"shared": good_shared // 4, "expert_0": 1, "expert_1": int(5 not in bad_rows), "expert_2": 1}
    assert ctrl.acc_count["shared"] == good_shared % 4
    assert scaler.get_scale() == 4096.0 / (2 ** len(bad_rows))
    ctrl.on_epoch_end(1)


def test_resume_old_overflow_state_drops_stale_expert_tail_but_keeps_shared(tmp_path, came_cls):
    model, net, cfg, opt = _build_net_and_came(came_cls, model_dtype=torch.float32, routed_expert_accum="3")
    ctrl = raa.RoutedAsyncController(net, opt, cfg, grad_accum_base=3)
    ctrl.before_micro_step([0], optimizer=opt)
    laf.set_route_experts(net, [0])
    (_loss_fp32(model, make_batch(77, B=1)) / 3.0).backward()
    laf.clear_route_experts(net)
    ctrl.after_micro_step(opt)
    expected = next(p.grad.clone() for p in ctrl.target_params["shared"] if p.grad is not None)
    ctrl.save_state(str(tmp_path))

    # A v1 checkpoint after two dropped rows and one good row used to keep the
    # good row's partial expert gradient even though the next route was due.
    state_path = tmp_path / raa.STATE_JSON_FILE
    state = json.loads(state_path.read_text(encoding="utf-8"))
    state["epoch_overflows"]["expert_0"] = 2
    state_path.write_text(json.dumps(state), encoding="utf-8")
    resumed = raa.RoutedAsyncController(net, opt, cfg, grad_accum_base=3)
    assert resumed.load_state(str(tmp_path))
    assert resumed.acc_count["expert_0"] == 0
    assert all(p.grad is None for p in resumed.target_params["expert_0"])
    assert resumed.acc_count["shared"] == 1
    assert torch.equal(next(p.grad for p in resumed.target_params["shared"] if p.grad is not None), expected)


# ======================================================================================================================
# 5) automatic shared freeze (steps & epoch), exact branch norms & block compile transition
# ======================================================================================================================


def test_shared_auto_freeze_norms_and_block_compile(came_cls):
    # A) Step-based mid-epoch freeze + exact branch_norms_summary check (LoKr & LoRA experts)
    model, net, cfg, opt = _build_net_and_came(
        came_cls,
        routed_shared_accum="2",
        routed_expert_accum="2",
        routed_shared_freeze_steps="1",
    )
    ds = _RoutedRows([[0, 0, 1, 1]], seed=5, prefix="d")
    group = train_util.DatasetGroup([ds])
    ev = Value("i", 1)
    sampler = raa.RoutedAsyncSampler(group, cfg, grad_accum_base=2, seed=5, epoch_value=ev)
    ctrl = raa.RoutedAsyncController(net, opt, cfg, grad_accum_base=2, sampler=sampler)
    mods = laf._routed_lokr_modules(net)

    items_ep1 = sampler.plan_items(1)
    assert sampler.last_phase_contiguous is False
    shared_after_freeze = None

    for idx, (_, route, xonly, _) in enumerate(items_ep1):
        x = make_batch(300 + idx, B=1)
        ctrl.before_micro_step([route], expert_only=xonly, optimizer=opt)
        laf.set_route_experts(net, [route], expert_only=xonly)
        (loss_fn(model, x) / 2.0).backward()
        laf.clear_route_experts(net)
        out = ctrl.after_micro_step(opt)
        if idx == 1:
            assert out.frozen_shared_now is True and ctrl.shared_frozen is True
            assert routed_lokr.is_shared_frozen(mods)
            shared_after_freeze = [p.detach().clone() for m in mods for p in m.shared.parameters()] + [
                m.dora_scale.detach().clone() for m in mods
            ]
            # Calling network.requires_grad_(True) MUST NOT unfreeze runtime-frozen shared tensors!
            net.requires_grad_(True)
            assert routed_lokr.is_shared_frozen(mods)
            assert all(not p.requires_grad for m in mods for p in m.shared.parameters())
            assert all(not m.dora_scale.requires_grad for m in mods)
            assert sampler.shared_frozen is False

    shared_end_ep1 = [p.detach().clone() for m in mods for p in m.shared.parameters()] + [
        m.dora_scale.detach().clone() for m in mods
    ]
    assert all(torch.equal(a, b) for a, b in zip(shared_after_freeze, shared_end_ep1))
    assert all(grp.get("step", 0) == 1 for grp in ctrl.target_groups["shared"])

    metrics = ctrl.on_epoch_end(1)
    assert metrics["routed/shared_frozen"] == 1.0
    assert sampler.shared_frozen is True
    _ = sampler.plan_items(2)
    assert sampler.last_phase_contiguous is True

    # Exact branch_norms_summary vs materialized delta_weight() for both LoKr and LoRA experts
    norms = routed_lokr.branch_norms_summary(mods)
    expected_s = torch.sqrt(sum(m.shared.delta_weight().float().pow(2).sum() for m in mods)).item()
    assert math.isclose(norms["shared"], expected_s, rel_tol=1e-6, abs_tol=1e-6)
    for e in range(cfg.num_experts):
        exp_e = torch.sqrt(sum(m.experts[e].delta_weight().float().pow(2).sum() for m in mods)).item()
        assert math.isclose(norms[f"expert_{e}"], exp_e, rel_tol=1e-6, abs_tol=1e-6)

    lora_net = make_routed_net(
        make_model(seed=19),
        routed_triggers="@a,@b",
        routed_labels="A,B",
        expert_algo="lora",
        expert_dim="8",
        expert_alpha="4",
    )
    lora_cfg = laf._routed_lokr_modules(lora_net)[0].cfg
    perturb_routed_network(lora_net, seed=77, scale=0.1)
    lora_mods = laf._routed_lokr_modules(lora_net)
    lora_norms = routed_lokr.branch_norms_summary(lora_mods)
    for e in range(lora_cfg.num_experts):
        exp_e = torch.sqrt(sum(m.experts[e].delta_weight().float().pow(2).sum() for m in lora_mods)).item()
        assert math.isclose(lora_norms[f"expert_{e}"], exp_e, rel_tol=1e-6, abs_tol=1e-6)

    # B) Block compile Phase 1 (trainable shared) -> Phase 2 (frozen shared) transition without eager fallback
    from library import anima_models

    torch.manual_seed(9)
    unet = anima_models.Anima(**{**TOY_ANIMA, "num_blocks": 2}).to(torch.bfloat16)
    unet.requires_grad_(False)
    unet.train()
    net_args = [
        "algo=routed-lokr",
        "preset=anima-exp",
        "routed_triggers=@a,@b",
        "routed_labels=A,B",
        "shared_factor=8",
        "shared_full_matrix=True",
        "expert_factor=4",
        "expert_full_matrix=True",
        "dora_wd=True",
        "wd_on_output=True",
        "routed_async_accum=True",
        "routed_shared_freeze_epoch=1",
    ]
    args = argparse.Namespace(
        network_args=net_args,
        network_dim=10000,
        network_alpha=10000,
        network_module="lycoris.kohya",
        network_dropout=None,
        lycoris_stock=False,
    )
    net_kw = lycoris_args.fix_lycoris_bool_kwargs(args.network_module, dict(i.split("=", 1) for i in net_args))
    ckw = laf.prepare_network_kwargs("routed-lokr", dict(net_kw), LOG)
    ckw.setdefault("dropout", 0.0)
    laf.set_block_compile(True)
    bc_net = kohya.create_network(1.0, 10000, 10000, None, None, unet, neuron_dropout=None, **ckw)
    bc_net.apply_to(None, unet, False, True)
    laf.after_network_created(bc_net, args, LOG)
    bc_net.requires_grad_(True)
    bc_net.train()
    perturb_routed_network(bc_net, seed=12, scale=0.05)
    unet.enable_gradient_checkpointing()
    laf.prime_module_caches(bc_net)

    bc_mods = laf._routed_lokr_modules(bc_net)
    counts = {0: rgs.RouteCount(0, 4, 1, 0, 0), 1: rgs.RouteCount(1, 4, 1, 0, 0)}
    assert raa.compile_variants(counts, bc_mods[0].cfg) == 4
    state = bc.compile_blocks(
        unet,
        bands=bc.plan_bands([16, 36], "union"),
        backend="aot_eager",
        dynamic="union",
        recompile_limit=64,
        soft_marks=True,
        skip_call=laf.mixed_block_compile_chunk,
        isolate_cache=False,
    )
    for phase_freeze in (False, True):
        if phase_freeze:
            routed_lokr.freeze_shared_branch(bc_mods)
        for route in (0, 1):
            bc_net.zero_grad(set_to_none=True)
            laf.set_route_experts(bc_net, [route])
            x, t, ctx, pad = _toy_anima_inputs(batch=1, seed=40 + route)
            with torch.autocast("cpu", dtype=torch.bfloat16):
                y = unet(x.requires_grad_(True), t, ctx, padding_mask=pad)
            y.float().square().mean().backward()
            laf.clear_route_experts(bc_net)
            assert all((p.grad is None) == phase_freeze for m in bc_mods for p in m.shared.parameters())
            assert all(p.grad is not None for m in bc_mods for p in m.experts[route].parameters())
    assert state.compiled_calls > 0 and state.eager_calls == 0


# ======================================================================================================================
# 6) local warmup Tensor-LR identity, mid-window GradScaler save_state/resume & format v1 / append compatibility
# ======================================================================================================================


def _run_async_training(tmp_path, came_cls, *, stop_at_global=None, resume_at_global=None, **network_args):
    from accelerate import Accelerator
    from accelerate.state import AcceleratorState, GradientState

    AcceleratorState._reset_state(True)
    GradientState._reset_state()

    # g_base=2, G_expert=3, G_shared=5 -> stopping at global_step=1 (after 2 micro-batches) hits MID-WINDOW
    # with BOTH acc_count[expert_e] == 2 > 0 AND acc_count["shared"] == 2 > 0 under an active GradScaler!
    g_base = 2
    acc = Accelerator(cpu=True, gradient_accumulation_steps=g_base)
    ds = _RoutedRows([[0, 0, 0, 1, 1, 1], [2, 2, 2, 0, 0, 0]], seed=21, prefix="r")
    group = train_util.DatasetGroup([ds])
    ev = Value("i", 0)
    group.attach_epoch_value(ev)

    torch.manual_seed(77)
    model, net, cfg, opt = _build_net_and_came(
        came_cls,
        routed_shared_accum="5",
        routed_expert_accum="3",
        routed_shared_freeze_epoch="1",
        routed_local_warmup_steps="3",
        **network_args,
    )
    lr_tensor_ids_before = [id(g["lr"]) for g in opt.param_groups if isinstance(g.get("lr"), torch.Tensor)]
    assert len(lr_tensor_ids_before) == len(opt.param_groups)

    sampler = raa.RoutedAsyncSampler(group, cfg, grad_accum_base=g_base, seed=21, epoch_value=ev)
    loader = torch.utils.data.DataLoader(
        group,
        batch_size=1,
        shuffle=False,
        sampler=sampler,
        collate_fn=train_util.collator_class(ev, Value("i", 0), group),
        num_workers=0,
    )
    sch = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lambda step: max(0.5, 1.0 - 0.05 * step))
    net, opt, loader, sch = acc.prepare(net, opt, loader, sch)

    # Attach an active CPU GradScaler to exercise mid-window expert_accum_scale save/resume too
    scaler = torch.amp.GradScaler("cpu", enabled=True, init_scale=256.0, backoff_factor=0.5, growth_interval=4)
    _ = scaler.scale(torch.tensor(1.0))
    opt.scaler = scaler

    ctrl = raa.RoutedAsyncController(acc.unwrap_model(net), opt, cfg, grad_accum_base=g_base, sampler=sampler)
    state_dir = str(tmp_path / "async_ckpt")

    def _save_hook(models, weights, output_dir):
        ctrl.save_state(output_dir)
        torch.save(scaler.state_dict(), f"{output_dir}/cpu_scaler.pt")

    def _load_hook(models, input_dir):
        ctrl.load_state(input_dir)
        scaler.load_state_dict(torch.load(f"{input_dir}/cpu_scaler.pt", weights_only=True))

    acc.register_save_state_pre_hook(_save_hook)
    acc.register_load_state_pre_hook(_load_hook)

    initial_step = 0
    if resume_at_global is not None:
        acc.load_state(state_dir)
        ctrl.refresh_optimizer_groups()
        initial_step = int(resume_at_global)

    feats = {k: make_batch(55 + i, B=1) for i, k in enumerate(sorted(ds.image_data))}

    epoch_to_start, skip = rgs.resume_start(initial_step, len(loader), g_base, True)
    global_step = initial_step
    seen_lrs = []

    for epoch in range(epoch_to_start, 2):
        ev.value = epoch + 1
        dl = loader
        if skip > 0:
            dl = acc.skip_first_batches(loader, skip - 1)
            skip = 1
        for batch in dl:
            if skip > 0:
                skip -= 1
                continue
            key = batch["keys"][0]
            route = int(batch["route_expert_ids"][0])
            xonly = bool(batch["routed_expert_only"])
            with acc.accumulate(net):
                ctrl.before_micro_step([route], expert_only=xonly, optimizer=opt)
                laf.set_route_experts(acc.unwrap_model(net), [route], expert_only=xonly)
                loss = loss_fn(model, feats[key])
                acc.backward(scaler.scale(loss))
                laf.clear_route_experts(acc.unwrap_model(net))
                raw_opt = getattr(opt, "optimizer", opt)
                lr_ids_pre = [id(g["lr"]) for g in raw_opt.param_groups if isinstance(g.get("lr"), torch.Tensor)]
                sched_lr_now = float(raw_opt.param_groups[0]["lr"])
                out = ctrl.after_micro_step(opt, max_grad_norm=1.0)
                lr_ids_post = [id(g["lr"]) for g in raw_opt.param_groups if isinstance(g.get("lr"), torch.Tensor)]
                assert lr_ids_post == lr_ids_pre  # local warmup mutates Tensor LR in-place via .fill_()
                if out.stepped:
                    for t in out.stepped:
                        seen_lrs.append((t, ctrl.local_step[t], ctrl.last_effective_lr[t], sched_lr_now))
                sch.step()
            if acc.sync_gradients:
                global_step += 1
                if stop_at_global is not None and global_step == stop_at_global:
                    acc.save_state(state_dir)
                    return None, ctrl, seen_lrs
        ctrl.on_epoch_end(ev.value)

    return acc.unwrap_model(net), ctrl, seen_lrs


@pytest.mark.parametrize("options", [{}, {"routed_shared_order": "balanced"}], ids=["default", "balanced"])
def test_local_warmup_resume_and_saved_format_compat(tmp_path, came_cls, options):
    full_net, full_ctrl, seen_lrs = _run_async_training(tmp_path, came_cls, **options)
    assert full_ctrl.shared_frozen is True
    # Every stepped target must receive exact `scheduled_lr * min(1.0, local_step / 3.0)` (W=3 local warmup composed with LambdaLR)
    assert len(seen_lrs) > 0
    for _t, st, eff_lr, sched_lr in seen_lrs:
        expected_eff = sched_lr * min(1.0, float(st) / 3.0)
        assert math.isclose(eff_lr, expected_eff, rel_tol=1e-5, abs_tol=1e-9)
    first_e0 = [eff_lr / sched_lr for t, st, eff_lr, sched_lr in seen_lrs if t == "expert_0" and st == 1][0]
    third_e0 = [eff_lr / sched_lr for t, st, eff_lr, sched_lr in seen_lrs if t == "expert_0" and st == 3][0]
    assert math.isclose(first_e0, 1.0 / 3.0, rel_tol=1e-5) and math.isclose(third_e0, 1.0, rel_tol=1e-5)

    # Stop mid-window (global_step=1 -> 2 micro-batches of a 3-sample expert window & 5-sample shared window)
    _, stopped_ctrl, _ = _run_async_training(tmp_path, came_cls, stop_at_global=1, **options)
    assert stopped_ctrl.acc_count["shared"] == 2
    assert any(stopped_ctrl.acc_count[f"expert_{e}"] == 2 for e in range(3))
    assert (tmp_path / "async_ckpt" / raa.STATE_GRADS_FILE).is_file()

    resumed_net, resumed_ctrl, _ = _run_async_training(tmp_path, came_cls, resume_at_global=1, **options)
    assert resumed_ctrl.local_step == full_ctrl.local_step
    assert resumed_ctrl.shared_frozen is True

    full_sd = dict(full_net.named_parameters())
    for name, p in resumed_net.named_parameters():
        assert torch.allclose(p, full_sd[name], atol=1e-6, rtol=1e-6), name

    # Verify saved .safetensors is 100% format v1 compatible AND usable as routed_parent (even with legacy factor=4!)
    saved_v2 = str(tmp_path / "v2_out.safetensors")
    md = raa.metadata(full_ctrl.sampler.counts, full_ctrl.cfg, grad_accum_base=2, seed=21)
    full_net.save_weights(saved_v2, torch.float16, md)

    from safetensors import safe_open

    with safe_open(saved_v2, framework="pt", device="cpu") as f:
        header = f.metadata()
        keys = set(f.keys())
    assert header["ss_lycoris_algo"] == "routed-lokr"
    assert header["ss_saved_format"] == "routed-lokr-native"
    assert header["ss_routed_async_accum"] == "true"
    rc = json.loads(header["ss_routed_lokr"])
    assert rc["version"] == 1 and rc["triggers"] == ["@a", "@b", "@c"]
    assert any(".shared.lokr_w1" in k for k in keys)
    assert any(".experts.2.lokr_w1" in k for k in keys)
    assert any(".expert_dora_delta" in k for k in keys)

    # Append a 4th artist (@d) onto the v2 output with legacy factor=4 in network_args!
    append_cfg = routed_lokr.parse_config(
        {"routed_parent": saved_v2, "routed_triggers": "@d", "routed_labels": "D", "factor": "4", "full_matrix": "True"}
    )
    assert append_cfg.triggers == ("@a", "@b", "@c", "@d") and append_cfg.frozen_experts == 3 and append_cfg.shared_factor == 8


def test_resume_does_not_mix_different_shared_orders_or_balanced_seeds(tmp_path, came_cls):
    def controller(seed, **kwargs):
        _, net, cfg, opt = _build_net_and_came(came_cls, routed_expert_accum="3", **kwargs)
        ds = _RoutedRows([[0, 0, 0, 1, 1, 1, 2, 2, 2]], seed=seed, prefix="resume")
        sampler = raa.RoutedAsyncSampler(train_util.DatasetGroup([ds]), cfg, 2, seed, Value("i", 1))
        return raa.RoutedAsyncController(net, opt, cfg, grad_accum_base=2, sampler=sampler)

    original = controller(42)
    balanced = controller(42, routed_shared_order="balanced")
    original.save_state(str(tmp_path))
    with pytest.raises(ValueError, match="routed_shared_order"):
        balanced.load_state(str(tmp_path))
    balanced.save_state(str(tmp_path))
    with pytest.raises(ValueError, match="routed_shared_order"):
        original.load_state(str(tmp_path))
    with pytest.raises(ValueError, match="seed"):
        controller(41, routed_shared_order="balanced").load_state(str(tmp_path))
