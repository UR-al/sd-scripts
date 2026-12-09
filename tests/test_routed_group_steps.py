# routed_group_steps / routed_expert_ratio (library/routed_group_steps.py): the window planner and sampler on a real
# train_util.DatasetGroup + DataLoader, the start-up refusals, and the expert-only (boost) step on a routed network
# (shared branch and dora_scale untouched, their optimizer group step frozen), eager and under block compile. CPU only.

from __future__ import annotations

import argparse
import json
import math
import random
import types
from collections import Counter
from multiprocessing import Value

import pytest
import torch

from library import anima_block_compile as bc
from library import lycoris_args, dora_lr, routed_group_steps as rgs, routed_lokr, train_util
from library import lycoris_algo_fixes as laf
from tests.test_lycoris_algo_fixes import loss_fn, make_batch, make_model
from tests.test_routed_lokr import (  # noqa: F401  (_env: autouse fixture, came_cls: fixture)
    BASE_NET_KW,
    LOG,
    TOY_ANIMA,
    _env,
    _toy_anima_inputs,
    came_cls,
    make_routed_net,
    perturb_routed_network,
)

EXAMPLE_ROWS = {0: 220, 1: 311, 2: 37, -1: 135}  # kuritake, yakoutake, enoki, shared_only


# ======================================================================================================================
# planner
# ======================================================================================================================


def test_example_window_counts():
    c = rgs.window_counts(EXAMPLE_ROWS, 10)
    assert [(c[r].base, c[r].top_up, c[r].boost) for r in (0, 1, 2, -1)] == [(22, 0, 0), (32, 9, 0), (4, 3, 0), (14, 5, 0)]
    assert rgs.steps_per_epoch(c) == 72

    c = rgs.window_counts(EXAMPLE_ROWS, 10, (1.0, 1.0, 1.0), (0, 1, 2))
    assert [c[r].boost for r in (0, 1, 2, -1)] == [10, 0, 28, 0]
    assert [c[r].windows for r in (0, 1, 2, -1)] == [32, 32, 32, 14]
    assert rgs.steps_per_epoch(c) == 110

    c = rgs.window_counts(EXAMPLE_ROWS, 10, (2.0, 1.0, 0.5), (0, 1, 2))  # unit = max(22/2, 32/1, 4/0.5) = 32
    assert [c[r].windows for r in (0, 1, 2)] == [64, 32, 16]


def test_window_counts_refusals():
    with pytest.raises(ValueError, match="gradient_accumulation_steps"):
        rgs.window_counts(EXAMPLE_ROWS, 0)
    with pytest.raises(ValueError, match="2 weights for 3"):
        rgs.window_counts(EXAMPLE_ROWS, 10, (1.0, 1.0), (0, 1, 2))
    with pytest.raises(ValueError, match=r"expert\(s\) \[3\] have no training rows"):
        rgs.window_counts(EXAMPLE_ROWS, 10, (1.0, 1.0, 1.0, 1.0), (0, 1, 2, 3))


def _check_plan(rows_by_route, G, windows, ratio, trainable):
    counts = rgs.window_counts({r: len(v) for r, v in rows_by_route.items()}, G, ratio, trainable)
    assert len(windows) == rgs.steps_per_epoch(counts)
    route_of = {i: r for r, rows in rows_by_route.items() for i in rows}
    for r, rows in rows_by_route.items():
        base = [w for w in windows if w.route == r and not w.expert_only]
        boost = [w for w in windows if w.route == r and w.expert_only]
        assert len(base) == counts[r].base and len(boost) == counts[r].boost
        if r < 0:
            assert not boost
        used = Counter(i for w in base for i in w.rows)
        assert set(used) == set(rows)  # every row in the base pass
        assert sum(used.values()) - len(rows) == counts[r].top_up  # only the top-up repeats
        drawn = Counter(i for w in boost for i in w.rows)
        if drawn:
            assert max(drawn.values()) - min(drawn.get(i, 0) for i in rows) <= 1  # boost: balanced passes
        for w in base + boost:
            assert len(w.rows) == G and all(route_of[i] == r for i in w.rows)
            if len(rows) >= G:
                assert len(set(w.rows)) == G  # no repeated row inside a window while the route has G rows


def test_plan_epoch_properties_and_determinism():
    rnd = random.Random(3)
    idx = list(range(60))
    rnd.shuffle(idx)
    rows_by_route = {0: sorted(idx[:23]), 1: sorted(idx[23:30]), 2: sorted(idx[30:33]), 3: sorted(idx[33:49]),
                     -1: sorted(idx[49:])}
    ratio, trainable, G = (1.0, 1.0, 2.0, 0.5), (0, 1, 2, 3), 5
    plans = {}
    for seed, epoch in ((1, 1), (1, 2), (2, 1)):
        w = rgs.plan_epoch(rows_by_route, G, seed, epoch, ratio, trainable)
        _check_plan(rows_by_route, G, w, ratio, trainable)
        plans[seed, epoch] = w
    assert rgs.plan_epoch(rows_by_route, G, 1, 1, ratio, trainable) == plans[1, 1]
    assert plans[1, 1] != plans[1, 2] and plans[1, 1] != plans[2, 1]
    # windows of all routes are interleaved, not route blocks
    assert len({w.route for w in plans[1, 1][:8]}) > 1
    _check_plan(rows_by_route, G, rgs.plan_epoch(rows_by_route, G, 5, 3), None, ())


# ======================================================================================================================
# sampler on a real DatasetGroup + DataLoader
# ======================================================================================================================


class _RoutedRows(train_util.BaseDataset):
    """A train_util.BaseDataset with the bucket structure make_buckets leaves (real set_current_epoch / shuffle_buckets /
    sync_epoch), image_data with route_expert_id, and the route_expert_ids example key of BaseDataset.__getitem__."""

    def __init__(self, routes_per_bucket, seed, prefix, batch_size=1, repeats=1):
        super().__init__((512, 512), 1.0, False, False)
        self.batch_size = batch_size
        self.image_data = {}
        self.batch_buckets = []
        for b, routes in enumerate(routes_per_bucket):
            keys = [f"{prefix}_b{b}_{i}" for i in range(len(routes))]
            for k, r in zip(keys, routes):
                self.image_data[k] = types.SimpleNamespace(route_expert_id=r)
            self.batch_buckets.append([k for k in keys for _ in range(repeats)])  # num_repeats: the key repeated
        self.num_train_images = sum(len(b) for b in self.batch_buckets)
        self.num_reg_images = self.num_val_images = 0
        self.batch_bucket_jitter_resos = [None] * len(self.batch_buckets)
        self.batch_bucket_weights = [None] * len(self.batch_buckets)
        self.buckets_indices = [train_util.BucketBatchIndex(b, batch_size, k)
                                for b, bucket in enumerate(self.batch_buckets)
                                for k in range(math.ceil(len(bucket) / batch_size))]
        self.all_buckets_indices = list(self.buckets_indices)
        self.set_seed(seed)
        self.shuffle_buckets()
        self._length = len(self.buckets_indices)

    def __getitem__(self, index):
        self.sync_epoch()
        bbi = self.buckets_indices[index]
        bucket = self.batch_buckets[bbi.bucket_index]
        keys = bucket[bbi.batch_index * bbi.bucket_batch_size:(bbi.batch_index + 1) * bbi.bucket_batch_size]
        routes = [self.image_data[k].route_expert_id for k in keys]
        example = {"keys": keys, "epoch": self.current_epoch}
        if any(r is not None for r in routes):
            example["route_expert_ids"] = torch.tensor([-1 if r is None else int(r) for r in routes], dtype=torch.long)
        return example


def _group(seed=7):
    rnd = random.Random(11)

    def buckets(n_rows, routes, n_buckets):
        rows = [rnd.choice(routes) for _ in range(n_rows)]
        cuts = sorted(rnd.sample(range(1, n_rows), n_buckets - 1))
        return [rows[a:b] for a, b in zip([0] + cuts, cuts + [n_rows])]

    ds0 = _RoutedRows(buckets(37, [0, 1, 2, None], 5), seed, "d0")
    ds1 = _RoutedRows(buckets(21, [0, 2, None], 3), seed, "d1")
    return train_util.DatasetGroup([ds0, ds1])


def _cfg(ratio=(1.0, 2.0, 1.0)):
    return types.SimpleNamespace(group_steps=True, expert_ratio=ratio, trainable_experts=(0, 1, 2),
                                 triggers=("kuritake", "yakoutake", "enoki"))


def _loader(group, sampler, epoch_value, num_workers=0):
    collator = train_util.collator_class(epoch_value, Value("i", 0), group)
    return torch.utils.data.DataLoader(group, batch_size=1, shuffle=sampler is None, sampler=sampler,
                                       collate_fn=collator, num_workers=num_workers,
                                       persistent_workers=num_workers > 0)


def _windows(batches, G):
    out = []
    for k in range(0, len(batches), G):
        w = batches[k:k + G]
        routes = {int(b["route_expert_ids"][0]) if "route_expert_ids" in b else -1 for b in w}
        flags = {b["routed_expert_only"] for b in w}
        assert len(w) == G and len(routes) == 1 and len(flags) == 1, (k, routes, flags)
        out.append((routes.pop(), flags.pop(), tuple(b["keys"][0] for b in w)))
    return out


@pytest.mark.parametrize("ratio", [None, (1.0, 2.0, 1.0)])
def test_sampler_yields_same_route_windows_every_epoch(ratio):
    group, G, epoch_value = _group(), 4, Value("i", 0)
    group.attach_epoch_value(epoch_value)
    sampler = rgs.RoutedWindowSampler(group, _cfg(ratio), G, 42, epoch_value)
    loader = _loader(group, sampler, epoch_value)
    assert len(loader) == len(sampler) == rgs.steps_per_epoch(sampler.counts) * G
    routes_of_key = {k: (-1 if v.route_expert_id is None else v.route_expert_id) for k, v in group.image_data.items()}
    layouts, epochs = [], []
    for epoch in (1, 2, 3):
        epoch_value.value = epoch  # as the trainer does before iterating
        batches = list(loader)
        assert len(batches) == len(sampler) and {b["epoch"] for b in batches} == {epoch}
        windows = _windows(batches, G)
        epochs.append(windows)
        layouts.append(rgs.index_routes(group))
        assert all(routes_of_key[k] == r for r, _, keys in windows for k in keys)
        for r, c in sampler.counts.items():
            base = [w for w in windows if w[0] == r and not w[1]]
            assert len(base) == c.base and len([w for w in windows if w[0] == r and w[1]]) == c.boost
            assert {k for w in base for k in w[2]} == {k for k, rr in routes_of_key.items() if rr == r}
    assert layouts[0] != layouts[1]  # the bucket layout moves every epoch, the plan follows it
    assert epochs[0] != epochs[1] != epochs[2]
    if ratio is None:
        assert not any(w[1] for e in epochs for w in e)
    else:
        assert any(w[1] for w in epochs[0]) and not any(w[1] and w[0] < 0 for e in epochs for w in e)


def test_sampler_resume_skips_whole_windows_and_continues_the_same_sequence():
    from accelerate.data_loader import skip_first_batches

    G = 4
    full = []
    for resumed in (False, True):
        group, epoch_value = _group(), Value("i", 0)
        group.attach_epoch_value(epoch_value)
        sampler = rgs.RoutedWindowSampler(group, _cfg(), G, 42, epoch_value)
        loader = _loader(group, sampler, epoch_value)
        epoch_value.value = 1
        list(loader)  # epoch 1
        epoch_value.value = 2
        if not resumed:
            full = [b["keys"][0] for b in loader]
        else:  # a fresh process resuming in epoch 2 after 3 optimizer steps: the trainer skips 3 * G micro-batches
            group2, epoch_value2 = _group(), Value("i", 2)
            group2.attach_epoch_value(epoch_value2)
            sampler2 = rgs.RoutedWindowSampler(group2, _cfg(), G, 42, epoch_value2)
            skipped = skip_first_batches(_loader(group2, sampler2, epoch_value2), 3 * G)
            batches = list(skipped)
            assert [b["keys"][0] for b in batches] == full[3 * G:]
            _windows(batches, G)


def test_sampler_with_persistent_workers():
    group, G, epoch_value = _group(), 4, Value("i", 0)
    group.attach_epoch_value(epoch_value)
    sampler = rgs.RoutedWindowSampler(group, _cfg(), G, 42, epoch_value)
    loader = _loader(group, sampler, epoch_value, num_workers=2)
    ref_group, ref_value = _group(), Value("i", 0)
    ref_group.attach_epoch_value(ref_value)
    ref_sampler = rgs.RoutedWindowSampler(ref_group, _cfg(), G, 42, ref_value)
    ref_loader = _loader(ref_group, ref_sampler, ref_value)
    for epoch in (1, 2):
        epoch_value.value = ref_value.value = epoch
        got = _windows(list(loader), G)  # the workers' datasets agree with the plan (fetch_example checks each row)
        assert got == _windows(list(ref_loader), G)


def test_fetch_checks_the_planned_route():
    group = _group()
    idx = rgs.index_routes(group).index(1)
    assert group[(idx, 1, True)]["routed_expert_only"] is True
    assert "routed_expert_only" not in group[idx]  # a plain index: unchanged
    with pytest.raises(RuntimeError, match="the plan expected \\[0\\]"):
        group[(idx, 0, False)]
    shared = rgs.index_routes(group).index(-1)
    assert group[(shared, -1, False)]["routed_expert_only"] is False


def test_sampler_refuses_a_changed_window_count():
    group, epoch_value = _group(), Value("i", 1)
    sampler = rgs.RoutedWindowSampler(group, _cfg(), 4, 42, epoch_value)
    sampler._len += 4
    with pytest.raises(RuntimeError, match="were counted"):
        list(sampler)


# ======================================================================================================================
# start-up refusals, config, log and metadata
# ======================================================================================================================


def test_check_args_refusals():
    ok = argparse.Namespace(step_rows=0, dataset_class=None)
    rgs.check_args(ok, _group(), _cfg(), 1)
    rgs.check_args(argparse.Namespace(step_rows=8), _group(), types.SimpleNamespace(group_steps=False))  # off: no checks
    with pytest.raises(ValueError, match="step_rows"):
        rgs.check_args(argparse.Namespace(step_rows=8, dataset_class=None), _group(), _cfg())
    with pytest.raises(ValueError, match="dataset_class"):
        rgs.check_args(argparse.Namespace(step_rows=0, dataset_class="x.Y"), _group(), _cfg())
    with pytest.raises(ValueError, match="single process"):
        rgs.check_args(ok, _group(), _cfg(), 2)
    two = train_util.DatasetGroup([_RoutedRows([[0, 1, 1], [2, 2]], 1, "a", batch_size=2)])
    with pytest.raises(ValueError, match=r"batch size must be 1.*\[1, 2\]|batch size must be 1.*\[2\]"):
        rgs.check_args(ok, two, _cfg())
    jit = _group()
    jit.datasets[1].has_resolution_jitter = True
    with pytest.raises(ValueError, match="dataset 1: resolution jitter"):
        rgs.check_args(ok, jit, _cfg())


def _parse(**kw):
    return routed_lokr.parse_config({k: str(v) for k, v in {**BASE_NET_KW, **kw}.items()})


def test_parse_config_keys():
    off = _parse()
    assert off.group_steps is False and off.expert_ratio is None
    assert _parse(routed_group_steps=True).group_steps is True
    cfg = _parse(routed_group_steps=True, routed_expert_ratio="1,1,2.5,1")
    assert cfg.expert_ratio == (1.0, 1.0, 2.5, 1.0) and cfg.trainable_experts == (0, 1, 2, 3)
    assert _parse(routed_group_steps=True, routed_expert_ratio="none").expert_ratio is None
    with pytest.raises(ValueError, match="needs routed_group_steps=true"):
        _parse(routed_expert_ratio="1,1,1,1")
    with pytest.raises(ValueError, match="has 3 weights, expected 4"):
        _parse(routed_group_steps=True, routed_expert_ratio="1,1,1")
    for bad in ("1,0,1,1", "1,-1,1,1", "1,nan,1,1", "1,inf,1,1"):
        with pytest.raises(ValueError, match="finite number > 0"):
            _parse(routed_group_steps=True, routed_expert_ratio=bad)
    with pytest.raises(ValueError, match="comma-separated numbers"):
        _parse(routed_group_steps=True, routed_expert_ratio="1,a,1,1")


def test_example_start_up_lines_and_metadata():
    cfg = _cfg((1.0, 1.0, 1.0))
    counts = rgs.window_counts(EXAMPLE_ROWS, 10, cfg.expert_ratio, cfg.trainable_experts)
    lines = rgs.summary_lines(counts, cfg, 10)
    assert any("enoki: 37 rows -> base 4 windows (+3 top-up rows) + boost 28 = 32 steps, 320 rows per epoch" in s
               for s in lines)
    assert "steps per epoch: 110 (base 72 + boost 38); micro-batches per epoch: 1100" in lines[-1]
    md = rgs.metadata(counts, cfg, 10, 42)
    assert set(md) == set(rgs.METADATA_KEYS) and md["ss_routed_expert_ratio"] == "1,1,1"
    win = json.loads(md["ss_routed_group_windows"])
    assert win["steps_per_epoch"] == 110 and win["routes"]["shared_only"]["steps"] == 14 and win["seed"] == 42
    assert win["routes"]["yakoutake"] == {"route": 1, "rows": 311, "base": 32, "top_up": 9, "boost": 0, "steps": 32}


# ======================================================================================================================
# expert-only (boost) step on a routed network
# ======================================================================================================================


def _optimizer(net, opt_name, came_cls):
    groups, _ = net.prepare_optimizer_params(text_encoder_lr=None, unet_lr=2e-3, learning_rate=2e-3)
    if opt_name == "came":
        return came_cls(groups, lr=2e-3, state_storage_device="cpu", state_storage_dtype="float32", weight_decay=0.1,
                        weight_decouple=True, betas=(0.9, 0.999, 0.9999), bias_correction=True)
    return torch.optim.AdamW(groups, lr=2e-3, weight_decay=0.1)


def _shared_params(net):
    mods = laf._routed_lokr_modules(net)
    return [p for m in mods for p in m.shared.parameters()] + [m.dora_scale for m in mods]


def _group_step(opt, name):
    g = next(g for g in opt.param_groups if g["name"] == name)
    if "step" in g:
        return g["step"]
    steps = [opt.state[p].get("step") for p in g["params"] if p in opt.state]
    return None if not steps else [float(s) for s in steps]


def _accumulate(net, model, route, expert_only, seeds):
    for s in seeds:
        laf.set_route_experts(net, [route], expert_only=expert_only)
        (loss_fn(model, make_batch(s, B=1)) / len(seeds)).backward()
        laf.clear_route_experts(net)


@pytest.mark.parametrize("opt_name", ["came", "adamw"])
def test_boost_window_trains_only_the_expert(came_cls, opt_name):
    model = make_model(seed=0)
    net = make_routed_net(model, expert_dim=2, expert_alpha=2.0, routed_group_steps=True,
                          routed_expert_ratio="1,1,1,1")
    perturb_routed_network(net, seed=5)
    opt = _optimizer(net, opt_name, came_cls)
    mods = laf._routed_lokr_modules(net)
    shared = _shared_params(net)
    assert all(id(p) in laf._ROUTED_EXPERT_PARAMS for p in shared)

    # a normal (base) window on expert 0 first, so every group has optimizer state
    opt.zero_grad(set_to_none=True)
    _accumulate(net, model, 0, False, (1, 2))
    assert all(p.grad is not None for p in shared)
    opt.step()
    shared_step = _group_step(opt, "unet_shared")
    dora_step = _group_step(opt, "unet_shared_dora")

    # a boost window on expert 1: shared and dora_scale untouched, no group step; expert 1 and its dora delta move
    snap = {id(p): p.detach().clone() for p in net.parameters()}
    opt.zero_grad(set_to_none=True)
    _accumulate(net, model, 1, True, (3, 4))
    assert all(p.grad is None for p in shared)
    for m in mods:
        assert all(p.grad is not None for p in m.experts[1].parameters()) and m.expert_dora_delta[1].grad is not None
    opt.step()
    assert all(torch.equal(p, snap[id(p)]) for p in shared)
    assert _group_step(opt, "unet_shared") == shared_step and _group_step(opt, "unet_shared_dora") == dora_step
    assert all(not torch.equal(m.experts[1].parameters().__next__(), snap[id(next(m.experts[1].parameters()))])
               for m in mods)
    assert any(not torch.equal(m.expert_dora_delta[1], snap[id(m.expert_dora_delta[1])]) for m in mods)
    assert all(torch.equal(p, snap[id(p)]) for m in mods for p in m.experts[2].parameters())

    # the next base window trains the shared branch again
    opt.zero_grad(set_to_none=True)
    _accumulate(net, model, 1, False, (5,))
    opt.step()
    assert all(not torch.equal(p, snap[id(p)]) for p in shared if p.numel() > 1)
    assert _group_step(opt, "unet_shared") != shared_step


def test_boost_forward_value_is_unchanged_and_shared_route_is_refused():
    model = make_model(seed=0)
    net = make_routed_net(model, expert_dim=2, expert_alpha=2.0, routed_group_steps=True,
                          routed_expert_ratio="1,1,1,1")
    perturb_routed_network(net, seed=5)
    b = make_batch(9, B=1)
    with torch.no_grad():
        laf.set_route_experts(net, [2])
        y0 = loss_fn(model, b)
        laf.set_route_experts(net, [2], expert_only=True)
        y1 = loss_fn(model, b)
    assert torch.equal(y0, y1)  # detach only: the forward is the same
    laf.clear_route_experts(net)
    assert not laf.get_route_expert_only(0)
    with pytest.raises(ValueError, match="expert ids >= 0"):
        laf.set_route_experts(net, [-1], expert_only=True)


def test_keys_absent_change_nothing():
    model = make_model(seed=0)
    net = make_routed_net(model, expert_dim=2, expert_alpha=2.0)
    assert net is not None and routed_lokr.ACTIVE_CONFIG.expert_ratio is None
    assert not any(id(p) in laf._ROUTED_EXPERT_PARAMS for p in _shared_params(net))
    laf.set_block_compile(True)
    laf.set_route_experts(net, [1])
    mods = laf._routed_lokr_modules(net)
    assert all(m.__dict__.get("_hx_route") == 1 and "_hx_xonly" not in m.__dict__ for m in mods)
    assert not laf._ROUTED_EXPERT_ONLY


def _toy_anima_with_ratio(seed=0, num_blocks=2):
    import lycoris.kohya as kohya

    from library import anima_models

    torch.manual_seed(seed)
    unet = anima_models.Anima(**{**TOY_ANIMA, "num_blocks": num_blocks}).to(torch.bfloat16)
    unet.requires_grad_(False)
    unet.train()
    net_args = ["algo=routed-lokr", "preset=anima-exp", "shared_factor=4", "shared_full_matrix=True",
                "expert_algo=lokr", "expert_factor=8", "expert_full_matrix=False", "expert_dim=2", "expert_alpha=2",
                "dora_wd=True", "wd_on_output=True", "routed_group_steps=True", "routed_expert_ratio=1,1,1,1"]
    args = argparse.Namespace(network_args=net_args, network_dim=10000, network_alpha=10000,
                              network_module="lycoris.kohya", network_dropout=None, lycoris_stock=False)
    net_kw = lycoris_args.fix_lycoris_bool_kwargs(args.network_module, dict(i.split("=", 1) for i in net_args))
    ckw = laf.prepare_network_kwargs("routed-lokr", dict(net_kw), LOG)
    ckw.setdefault("dropout", 0.0)
    laf.set_block_compile(True)
    network = kohya.create_network(1.0, 10000, 10000, None, None, unet, neuron_dropout=None, **ckw)
    network.apply_to(None, unet, False, True)
    laf.after_network_created(network, args, LOG)
    network.requires_grad_(True)
    network.train()
    perturb_routed_network(network, seed=seed + 3, scale=0.05)
    return unet, network


def test_boost_window_under_block_compile():
    unet, net = _toy_anima_with_ratio()
    unet.enable_gradient_checkpointing()
    laf.prime_module_caches(net)
    state = bc.compile_blocks(unet, bands=bc.plan_bands([16, 36], "union"), backend="aot_eager", dynamic="union",
                              soft_marks=True, skip_call=laf.mixed_block_compile_chunk, isolate_cache=False)
    mods = laf._routed_lokr_modules(net)
    shared = _shared_params(net)
    grads = {}
    for expert_only in (True, False, True):
        net.zero_grad(set_to_none=True)
        laf.set_route_experts(net, [1], expert_only=expert_only)
        assert all(m.__dict__["_hx_xonly"] is expert_only for m in mods)  # the shared branch trains here
        x, t, ctx, pad = _toy_anima_inputs(batch=1, seed=5)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            y = unet(x.requires_grad_(True), t, ctx, padding_mask=pad)
        y.float().square().mean().backward()
        laf.clear_route_experts(net)
        assert all("_hx_xonly" not in m.__dict__ and "_hx_route" not in m.__dict__ for m in mods)
        assert all((p.grad is None) == expert_only for p in shared)
        assert all(p.grad is not None for m in mods for p in m.experts[1].parameters())
        grads[expert_only] = torch.cat([p.grad.float().reshape(-1) for m in mods for p in m.experts[1].parameters()])
    assert state.compiled_calls > 0 and state.eager_calls == 0
    # the expert's gradient is the same with and without the shared branch detached
    assert torch.allclose(grads[True], grads[False], rtol=2e-2, atol=1e-4)


# ======================================================================================================================
# round 2 (REVIEW_opus / REVIEW_neon): resume through a real Accelerator, private layout, refusals, other modes
# ======================================================================================================================


def _trainer_run(tmp_path, G, epochs, workers, stop_at=None, resume_at=None, exact=True, cfg=None):
    """The train_network.py loop in small: a real Accelerator (CPU) with gradient_accumulation_steps=G, the routed
    sampler, accelerator.skip_first_batches(n - 1) plus one `continue` on resume (as the trainer), save_state/load_state.
    Returns (windows of image keys per optimizer step run here, final weights)."""
    from accelerate import Accelerator
    from accelerate.state import AcceleratorState, GradientState

    AcceleratorState._reset_state(True)
    GradientState._reset_state()
    acc = Accelerator(cpu=True, gradient_accumulation_steps=G)
    group, ev = _group(), Value("i", 0)
    group.attach_epoch_value(ev)
    sampler = rgs.RoutedWindowSampler(group, cfg or _cfg(), G, 42, ev)
    loader = torch.utils.data.DataLoader(group, batch_size=1, shuffle=False, sampler=sampler,
                                         collate_fn=train_util.collator_class(ev, Value("i", 0), group),
                                         num_workers=workers, persistent_workers=False)
    gen = torch.Generator().manual_seed(3)
    feats = {k: torch.randn(4, generator=gen) for k in sorted(group.image_data)}
    torch.manual_seed(0)
    model = torch.nn.Linear(4, 1)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    model, opt, loader = acc.prepare(model, opt, loader)
    initial_step = 0
    if resume_at is not None:
        acc.load_state(str(tmp_path / "state"))
        initial_step = resume_at
    epoch_to_start, skip = rgs.resume_start(initial_step, len(loader), G, exact)
    global_step, windows, cur = initial_step, [], []
    for epoch in range(epoch_to_start, epochs):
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
            target = float(batch["route_expert_ids"][0]) if "route_expert_ids" in batch else -1.0
            with acc.accumulate(model):
                loss = (model(feats[key]).squeeze() - target).pow(2)
                acc.backward(loss)
                opt.step()
                opt.zero_grad()
            cur.append(key)
            if acc.sync_gradients:
                global_step += 1
                windows.append(tuple(cur))
                cur = []
                if stop_at is not None and global_step == stop_at:
                    acc.save_state(str(tmp_path / "state"))
                    return windows, None
    assert not cur
    return windows, [p.detach().clone() for p in acc.unwrap_model(model).parameters()]


@pytest.mark.parametrize("workers", [0, 2])
def test_trainer_resume_mid_epoch_continues_the_exact_windows(tmp_path, workers):
    G = 4
    full, w_full = _trainer_run(tmp_path, G, 2, workers)
    per_epoch = len(full) // 2
    stop = per_epoch + 3  # mid epoch 2
    head, _ = _trainer_run(tmp_path, G, 2, workers, stop_at=stop)
    assert head == full[:stop]
    tail, w_tail = _trainer_run(tmp_path, G, 2, workers, resume_at=stop)
    assert tail == full[stop:]
    assert all(torch.equal(a, b) for a, b in zip(w_full, w_tail))  # bit-identical final weights
    if workers == 0:
        # the sd-scripts default without --skip_until_initial_step restarts the epoch: a different run
        restarted, _ = _trainer_run(tmp_path, G, 2, workers, resume_at=stop, exact=False)
        assert restarted != full[stop:]


def test_resume_start_keeps_the_sd_scripts_formulas():
    for step, n, G in ((0, 40, 4), (3, 40, 4), (13, 40, 4), (20, 40, 4), (7, 41, 4)):
        spe = math.ceil(n / G)
        assert rgs.resume_start(step, n, G, False) == ((step // spe, 0) if step else (0, 0))
        assert rgs.resume_start(step, n, G, True) == ((step // spe, (step % spe) * G) if step else (0, 0))


def test_plan_reads_a_private_layout_and_leaves_the_datasets_and_random_alone():
    group, ev = _group(), Value("i", 0)
    group.attach_epoch_value(ev)
    sampler = rgs.RoutedWindowSampler(group, _cfg(), 4, 42, ev)
    layout0 = rgs.index_layout(group)
    random.seed(123)
    state = random.getstate()
    ev.value = 2
    items = list(sampler)
    assert random.getstate() == state  # shuffle_buckets reseeds `random`: restored
    assert rgs.index_layout(group) == layout0 and all(ds.current_epoch == 0 for ds in group.datasets)
    assert all(len(t) == 4 for t in items)
    # the fetch brings each dataset to the epoch (sync_epoch) and reads the planned rows, across both datasets
    got = [group[t]["keys"][0] for t in items]
    assert got == [t[3] for t in items]
    assert all(rgs.index_key(group, n) == k for n, (k, _) in enumerate(rgs.index_layout(group)))


def test_fetch_checks_the_planned_row():
    group = _group()
    layout = rgs.index_layout(group)
    i = next(n for n, (_, r) in enumerate(layout) if r == 0)
    assert group[(i, 0, False, layout[i][0])]["keys"] == [layout[i][0]]
    with pytest.raises(RuntimeError, match="the plan expected 'd0_nope'"):
        group[(i, 0, False, "d0_nope")]


@pytest.mark.parametrize("G", [1, 6])
def test_small_routes_and_group_one(G):
    # route 2 has fewer rows than G=6 (its window repeats rows), G=1 has no top-up at all
    rows_by_route = {0: list(range(0, 9)), 1: list(range(9, 23)), 2: [23, 24], -1: [25, 26, 27]}
    ratio, trainable = (1.0, 1.0, 1.0), (0, 1, 2)
    w = rgs.plan_epoch(rows_by_route, G, 5, 1, ratio, trainable)
    _check_plan(rows_by_route, G, w, ratio, trainable)
    counts = rgs.window_counts({r: len(v) for r, v in rows_by_route.items()}, G, ratio, trainable)
    if G == 1:
        assert all(c.top_up == 0 for c in counts.values()) and [counts[r].boost for r in (0, 1, 2)] == [5, 0, 12]
    else:
        assert counts[2].base == 1 and counts[2].top_up == 4 and all(set(x.rows) == {23, 24} for x in w if x.route == 2)
    group, ev = _group(), Value("i", 1)
    group.attach_epoch_value(ev)
    sampler = rgs.RoutedWindowSampler(group, _cfg(), G, 42, ev)
    _windows(list(_loader(group, sampler, ev)), G)


def test_ratio_rounding_is_exact():
    # 3/0.7 * 0.35 is 1.4999999999999998 in floats; exactly 1.5 -> rounds up to 2 windows (1 boost)
    c = rgs.window_counts({0: 30, 1: 10}, 10, (0.7, 0.35), (0, 1))
    assert (c[0].boost, c[1].boost) == (0, 1)
    assert rgs.round_half_up(2.5) == 3 and rgs.round_half_up(0.49999999999999994) == 0


def test_round2_start_up_refusals(came_cls):
    ok = argparse.Namespace(step_rows=0, dataset_class=None)
    rgs.check_args(ok, _group(), _cfg(), 1, seed_given=True)
    with pytest.raises(ValueError, match="fixed seed"):
        rgs.check_args(ok, _group(), _cfg(), 1, seed_given=False)
    with pytest.raises(ValueError, match="scale_weight_norms"):
        rgs.check_args(argparse.Namespace(step_rows=0, dataset_class=None, scale_weight_norms=1.0), _group(), _cfg())
    noisy = argparse.Namespace(step_rows=0, dataset_class=None, network_args=["algo=routed-lokr", "weight_noise_sigma=0.01"])
    with pytest.raises(ValueError, match="weight_noise_sigma"):
        rgs.check_args(noisy, _group(), _cfg())
    # without the ratio these are fine (nothing to hold still)
    rgs.check_args(noisy, _group(), _cfg(None))
    rgs.check_args(argparse.Namespace(step_rows=0, dataset_class=None, scale_weight_norms=1.0,
                                      network_args=["weight_noise_sigma=0"]), _group(), _cfg(None))

    p = [torch.nn.Parameter(torch.zeros(2))]
    rgs.check_optimizer(torch.optim.AdamW(p), _cfg())
    rgs.check_optimizer(came_cls(p, lr=1e-3), _cfg())
    sf = torch.optim.SGD(p, lr=1e-3)
    sf.step_func = lambda: None
    with pytest.raises(ValueError, match="step_func"):
        rgs.check_optimizer(types.SimpleNamespace(optimizer=sf), _cfg())  # accelerate's AcceleratedOptimizer.optimizer
    k_opt = torch.optim.SGD(p, lr=1e-3)
    k_opt.param_groups[0]["k"] = 0
    with pytest.raises(ValueError, match=r"counters \['k'\]"):
        rgs.check_optimizer(k_opt, _cfg())
    rgs.check_optimizer(k_opt, _cfg(None))

    for bad in ("1,,1,1", "1,1,1,1,", ",1,1,1,1"):
        with pytest.raises(ValueError, match="empty weight"):
            _parse(routed_group_steps=True, routed_expert_ratio=bad)
    assert _parse(routed_group_steps=True, routed_expert_ratio="[1, 1, 1, 1]").expert_ratio == (1.0,) * 4


def test_ratio_refuses_non_routed_modules(monkeypatch):
    model = make_model(seed=0)
    net = make_routed_net(model, expert_dim=2, expert_alpha=2.0, routed_group_steps=True, routed_expert_ratio="1,1,1,1")
    mods = laf._routed_lokr_modules(net)
    monkeypatch.setattr(laf, "_all_loras", lambda n: [*mods, torch.nn.Linear(1, 1)])
    with pytest.raises(ValueError, match=r"routed_expert_ratio: the network also has \['Linear'\]"):
        laf._after_routed_lokr_created(net, argparse.Namespace(), {}, LOG)


def test_boost_shared_branch_runs_without_a_graph():
    model = make_model(seed=0)
    net = make_routed_net(model, expert_dim=2, expert_alpha=2.0, routed_group_steps=True, routed_expert_ratio="1,1,1,1")
    perturb_routed_network(net, seed=5)
    mods = laf._routed_lokr_modules(net)
    seen = []
    for m in mods:
        orig = m.shared.delta_weight

        def wrapped(*a, _orig=orig, **k):
            out = _orig(*a, **k)
            seen.append(out.requires_grad)
            return out

        m.shared.delta_weight = wrapped
    b = make_batch(9, B=1)
    laf.set_route_experts(net, [2])
    y0 = loss_fn(model, b)
    laf.set_route_experts(net, [2], expert_only=True)
    n = len(seen)
    y1 = loss_fn(model, b)
    laf.clear_route_experts(net)
    assert seen[:n] and all(seen[:n]) and seen[n:] and not any(seen[n:])  # no graph through the shared branch
    assert torch.equal(y0, y1) and y1.requires_grad  # same forward value with grad enabled


def _group_steps_of(opt):
    return [float(g["step"]) if torch.is_tensor(g.get("step")) else g.get("step", "absent") for g in opt.param_groups]


@pytest.mark.parametrize("variant", ["dora_shared", "no_dora", "lora_experts", "split_dora_groups"])
def test_boost_first_step_in_other_network_modes(came_cls, variant):
    kw = dict(expert_dim=2, expert_alpha=2.0, routed_group_steps=True, routed_expert_ratio="1,1,1,1")
    if variant == "dora_shared":
        kw["dora_mode"] = "shared"
    elif variant == "no_dora":
        kw["dora_wd"] = False
    elif variant == "lora_experts":
        kw["expert_algo"] = "lora"
    model = make_model(seed=0)
    net = make_routed_net(model, **kw)
    perturb_routed_network(net, seed=5)
    groups, descs = net.prepare_optimizer_params(text_encoder_lr=None, unet_lr=2e-3, learning_rate=2e-3)
    if variant == "split_dora_groups":
        a = argparse.Namespace(learning_rate_DoRA=1e-2, weight_decay_DoRA=0.0)
        groups, _ = dora_lr.split_dora_param_groups(
            net, groups, descs, dora_lr.dora_learning_rate(a), default_lr=2e-3,
            weight_decay=dora_lr.dora_weight_decay(a), decay_keys=("weight_decay",),
        )
    opt = came_cls(groups, lr=2e-3, state_storage_device="cpu", state_storage_dtype="float32", weight_decay=0.1,
                   weight_decouple=True, betas=(0.9, 0.999, 0.9999), bias_correction=True)
    rgs.check_optimizer(opt, routed_lokr.ACTIVE_CONFIG)
    mods = laf._routed_lokr_modules(net)
    shared = [p for m in mods for p in m.shared.parameters()]
    shared += [m.dora_scale for m in mods if getattr(m, "dora_scale", None) is not None]
    sid = {id(p) for p in shared}
    shared_groups = [i for i, g in enumerate(opt.param_groups) if all(id(p) in sid for p in g["params"])]
    assert shared_groups
    steps0 = _group_steps_of(opt)
    snap = {id(p): p.detach().clone() for p in net.parameters()}

    # the very first optimizer step is a boost window (cold optimizer state)
    opt.zero_grad(set_to_none=True)
    _accumulate(net, model, 1, True, (3, 4))
    assert all(p.grad is None for p in shared)
    opt.step()
    assert all(torch.equal(p, snap[id(p)]) for p in shared)
    assert all(not opt.state.get(p) for p in shared)
    steps1 = _group_steps_of(opt)
    assert [steps1[i] for i in shared_groups] == [steps0[i] for i in shared_groups]
    e1 = [p for m in mods for p in m.experts[1].parameters()]
    assert any(not torch.equal(p, snap[id(p)]) for p in e1)
    assert all(torch.equal(p, snap[id(p)]) for m in mods for p in m.experts[2].parameters())

    # then a base window trains the shared branch, its groups count the step
    opt.zero_grad(set_to_none=True)
    _accumulate(net, model, 1, False, (5,))
    opt.step()
    assert any(not torch.equal(p, snap[id(p)]) for p in shared)
    steps2 = _group_steps_of(opt)
    assert all(steps2[i] != steps1[i] for i in shared_groups)


def test_append_mode_with_ratio(tmp_path, came_cls):
    from tests.test_routed_lokr_append import make_append, make_parent

    path, _ = make_parent(tmp_path)
    net, model = make_append(path, triggers="@c,@d", routed_group_steps=True, routed_expert_ratio="1,2")
    mods = laf._routed_lokr_modules(net)
    cfg = mods[0].cfg
    assert cfg.trainable_experts == (2, 3) and cfg.frozen_experts == 2 and cfg.expert_ratio == (1.0, 2.0)
    counts = rgs.window_counts({2: 10, 3: 30, -1: 5}, 5, cfg.expert_ratio, cfg.trainable_experts)
    assert [(counts[r].base, counts[r].boost) for r in (-1, 2, 3)] == [(1, 0), (2, 1), (6, 0)]
    assert rgs.compile_variants(counts, cfg) == 3  # the frozen shared branch: a boost step has the base graph
    win = json.loads(rgs.metadata(counts, cfg, 5, 7)["ss_routed_group_windows"])
    assert set(win["routes"]) == {"@c", "@d", "shared_only"} and win["seed"] == 7
    laf.set_block_compile(True)
    laf.set_route_experts(net, [2], expert_only=True)
    assert all(m.__dict__["_hx_xonly"] is False for m in mods)
    laf.clear_route_experts(net)
    laf.set_block_compile(False)

    groups = net.prepare_optimizer_params(text_encoder_lr=None, unet_lr=2e-3, learning_rate=2e-3)[0]
    opt = came_cls(groups, lr=2e-3, state_storage_device="cpu", state_storage_dtype="float32", weight_decay=0.1,
                   weight_decouple=True, betas=(0.9, 0.999, 0.9999), bias_correction=True)
    rgs.check_optimizer(opt, cfg)
    snap = {id(p): p.detach().clone() for p in net.parameters()}
    for route, boost in ((3, False), (2, True)):  # a base window, then a boost window (expert @c)
        opt.zero_grad(set_to_none=True)
        before = _group_steps_of(opt)
        _accumulate(net, model, route, boost, (1, 2))
        opt.step()
        after = _group_steps_of(opt)
        names = [g["name"] for g in opt.param_groups]
        other = "unet_expert_2" if route == 3 else "unet_expert_3"
        assert after[names.index(other)] == before[names.index(other)]
        assert any(not torch.equal(p, snap[id(p)]) for m in mods for p in m.experts[route].parameters())
    frozen = [p for m in mods for p in m.shared.parameters()] + [m.dora_scale for m in mods]
    assert all(torch.equal(p, snap[id(p)]) for p in frozen)
    laf.check_routed_parent_after_backward(net, LOG)


def test_compile_variants_example():
    cfg = _cfg((1.0, 1.0, 1.0))
    cfg.frozen_experts = 0
    counts = rgs.window_counts(EXAMPLE_ROWS, 10, cfg.expert_ratio, cfg.trainable_experts)
    assert rgs.compile_variants(counts, cfg) == 6  # 4 routes + boosted kuritake and enoki
    assert rgs.compile_variants(rgs.window_counts(EXAMPLE_ROWS, 10), _cfg(None)) == 4


def test_boost_and_base_alternate_under_block_compile_without_new_graphs():
    from torch._dynamo.utils import counters

    unet, net = _toy_anima_with_ratio(num_blocks=3)
    unet.enable_gradient_checkpointing()
    laf.prime_module_caches(net)
    state = bc.compile_blocks(unet, bands=bc.plan_bands([16, 36], "union"), backend="aot_eager", dynamic="union",
                              soft_marks=True, skip_call=laf.mixed_block_compile_chunk, isolate_cache=False)
    shared = _shared_params(net)
    graphs = []
    for expert_only in (False, True, False, True, False):
        net.zero_grad(set_to_none=True)
        laf.set_route_experts(net, [1], expert_only=expert_only)
        x, t, ctx, pad = _toy_anima_inputs(batch=1, seed=5)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            y = unet(x.requires_grad_(True), t, ctx, padding_mask=pad)
        y.float().square().mean().backward()
        laf.clear_route_experts(net)
        assert all((p.grad is None) == expert_only for p in shared)
        graphs.append(counters["stats"]["unique_graphs"])
    assert state.compiled_calls > 0 and state.eager_calls == 0
    assert graphs[1] > graphs[0] and graphs[4] == graphs[1]  # one boost variant, then every graph is reused


# ======================================================================================================================
# routed_expert_cap: a capped expert gets at most C base windows per epoch, from a rotating subset of its rows
# ======================================================================================================================


def test_cap_window_counts():
    c = rgs.window_counts(EXAMPLE_ROWS, 10, None, (0, 1, 2), (0, 20, 0))
    assert [(c[r].base, c[r].top_up, c[r].boost, c[r].capped_from) for r in (0, 1, 2, -1)] == [
        (22, 0, 0, 0), (20, 0, 0, 32), (4, 3, 0, 0), (14, 5, 0, 0)]
    assert rgs.steps_per_epoch(c) == 60
    c = rgs.window_counts(EXAMPLE_ROWS, 10, None, (0, 1, 2), (40, 40, 40))  # a cap above the base changes nothing
    assert all(x.capped_from == 0 for x in c.values()) and c == rgs.window_counts(EXAMPLE_ROWS, 10)
    c = rgs.window_counts(EXAMPLE_ROWS, 10, (1.0, 1.0, 1.0), (0, 1, 2), (0, 20, 0))  # the ratio sees the capped base
    assert [c[r].windows for r in (0, 1, 2)] == [22, 22, 22] and [c[r].boost for r in (0, 1, 2)] == [0, 2, 18]
    with pytest.raises(ValueError, match="2 values for 3"):
        rgs.window_counts(EXAMPLE_ROWS, 10, None, (0, 1, 2), (1, 1))
    with pytest.raises(ValueError, match=">= 0"):
        rgs.window_counts(EXAMPLE_ROWS, 10, None, (0, 1, 2), (1, -1, 1))


def test_cap_slice_rotates_through_every_row():
    ids = list(range(23)) + [5, 7]  # 5 and 7 twice (num_repeats 2)
    mult, need = Counter(ids), 10
    slices = [rgs.cap_slice(ids, need, 42, 3, e) for e in range(1, 11)]  # 100 rows = 4 whole passes of 25
    assert all(len(x) == need for x in slices)
    assert Counter(i for x in slices for i in x) == Counter({k: 4 * v for k, v in mult.items()})
    assert all(n <= mult[k] for x in slices for k, n in Counter(x).items())  # a slice repeats an id only as its repeats
    assert rgs.cap_slice(ids, need, 42, 3, 0) == slices[0]  # epoch 0 (before the first) reads the first slice
    assert rgs.cap_slice(list(reversed(ids)), need, 42, 3, 4) == slices[3]  # the input order does not matter
    assert rgs.cap_slice(ids, need, 43, 3, 1) != slices[0] and rgs.cap_slice(ids, need, 42, 4, 1) != slices[0]
    with pytest.raises(ValueError, match="needs more than"):
        rgs.cap_slice(ids, 25, 42, 3, 1)


@pytest.mark.parametrize("seed", range(6))
def test_cap_slice_never_exceeds_the_repeats_with_heavy_repeats(seed):
    # repeats up to 8 (a num_repeats 8 folder) and a slice close to a whole pass: the pass boundary must not hand a
    # slice more copies of an image than it has repeats (found on the 12-10 dataset: naeun r8, taesol r4)
    rnd = random.Random(seed)
    ids = [i for i in range(40) for _ in range(rnd.choice([1, 1, 2, 4, 6, 8]))]
    mult = Counter(ids)
    for need in (len(ids) - 1, len(ids) * 9 // 10, len(ids) // 2 + 1, 7):
        slices = [rgs.cap_slice(ids, need, seed, 1, e) for e in range(1, 25)]
        assert all(len(x) == need for x in slices)
        assert all(n <= mult[k] for x in slices for k, n in Counter(x).items()), need
        whole = len(slices) * need // len(ids)  # whole passes inside the first 24 slices
        stream = [i for x in slices for i in x][: whole * len(ids)]
        assert Counter(stream) == Counter({k: whole * v for k, v in mult.items()})


def test_plan_epoch_with_cap_rotates_the_capped_route():
    rows_by_route = {0: list(range(0, 15)), 1: list(range(15, 22)), -1: list(range(22, 26))}
    G, cap, trainable = 5, (2, 0), (0, 1)
    counts = rgs.window_counts({r: len(v) for r, v in rows_by_route.items()}, G, None, trainable, cap)
    assert (counts[0].base, counts[0].capped_from, counts[0].top_up) == (2, 3, 0)
    seen, seen_ids = Counter(), Counter()
    for epoch in (1, 2, 3):  # 3 x 10 rows = 2 passes over the 15 rows
        w = rgs.plan_epoch(rows_by_route, G, 9, epoch, None, trainable, cap)
        assert w == rgs.plan_epoch(rows_by_route, G, 9, epoch, None, trainable, cap)
        assert len(w) == rgs.steps_per_epoch(counts)
        cw = [x for x in w if x.route == 0 and not x.expert_only]
        assert len(cw) == 2 and len({i for x in cw for i in x.rows}) == 10  # distinct rows inside an epoch
        seen.update(i for x in cw for i in x.rows)
        assert {i for x in w if x.route == 1 for i in x.rows} == set(rows_by_route[1])  # uncapped: the base pass
        # row ids: route 0 is 5 images x 3 repeats, and which index holds which image moves every epoch (the bucket
        # shuffle); the slice follows the ids
        ids = {i: ("img", (i + epoch) % 5) if i < 15 else ("other", i) for i in range(26)}
        wi = rgs.plan_epoch(rows_by_route, G, 9, epoch, None, trainable, cap, ids)
        got = Counter(ids[i] for x in wi if x.route == 0 for i in x.rows)
        assert sum(got.values()) == 10 and max(got.values()) <= 3
        seen_ids.update(got)
    assert seen == Counter({i: 2 for i in rows_by_route[0]})
    assert seen_ids == Counter({("img", k): 6 for k in range(5)})
    # a cap that caps nothing leaves the plan exactly as without the key
    assert rgs.plan_epoch(rows_by_route, G, 9, 2, None, trainable, (9, 9)) == rgs.plan_epoch(rows_by_route, G, 9, 2)


def _repeat_group(seed=7):
    # the same keys in two datasets (two resolution tiers) and num_repeats 2 in the first
    rnd = random.Random(5)
    routes = [rnd.choice([0, 0, 1, None]) for _ in range(30)]
    ds0 = _RoutedRows([routes[:12], routes[12:]], seed, "img", repeats=2)
    ds1 = _RoutedRows([routes[:12]], seed, "img")
    return train_util.DatasetGroup([ds0, ds1])


def _cap_cfg(cap, ratio=None):
    return types.SimpleNamespace(group_steps=True, expert_ratio=ratio, expert_cap=cap, trainable_experts=(0, 1),
                                 triggers=("a", "b"))


def test_sampler_with_cap_rotates_by_dataset_and_key():
    G = 4
    base = rgs.window_counts({r: len(v) for r, v in rgs.rows_by_route(rgs.index_routes(_repeat_group())).items()}, G)
    C = base[0].base - 2
    group, ev = _repeat_group(), Value("i", 0)
    group.attach_epoch_value(ev)
    sampler = rgs.RoutedWindowSampler(group, _cap_cfg((C, 0)), G, 42, ev)
    assert sampler.counts[0].base == C and sampler.counts[0].capped_from == base[0].base
    ids = [(d, k) for d, (ds, src) in enumerate(rgs._sources(group)) for k in
           (src.batch_buckets[bi.bucket_index][bi.batch_index] for bi in src.buckets_indices)]
    route0 = Counter(i for i, r in zip(ids, rgs.index_routes(group)) if r == 0)
    n = sum(route0.values())
    assert any(v == 2 for v in route0.values()) and len({k for _, k in route0}) < len(route0)  # repeats, shared keys
    m = n // math.gcd(n, C * G)  # epochs for whole passes
    seen = Counter()
    for epoch in range(1, m + 1):
        ev.value = epoch
        rows = list(sampler)
        cum = group.cumulative_sizes
        got = [((0 if i < cum[0] else 1), key) for i, r, _, key in rows if r == 0]
        assert len(got) == C * G and all(v <= route0[k] for k, v in Counter(got).items())
        seen.update(got)
        if epoch <= 2:
            _windows(list(_loader(group, sampler, ev)), G)  # the real fetch agrees with the plan
    assert seen == Counter({k: v * (m * C * G // n) for k, v in route0.items()})


def test_trainer_resume_mid_epoch_with_cap(tmp_path):
    G = 4
    base = rgs.window_counts({r: len(v) for r, v in rgs.rows_by_route(rgs.index_routes(_group())).items()}, G)
    cfg = types.SimpleNamespace(**{**vars(_cfg()), "expert_cap": (base[0].base - 1, 0, 0)})
    full, w_full = _trainer_run(tmp_path, G, 3, 0, cfg=cfg)
    stop = len(full) // 3 * 2 + 2  # mid epoch 3
    head, _ = _trainer_run(tmp_path, G, 3, 0, stop_at=stop, cfg=cfg)
    assert head == full[:stop]
    tail, w_tail = _trainer_run(tmp_path, G, 3, 0, resume_at=stop, cfg=cfg)
    assert tail == full[stop:] and all(torch.equal(a, b) for a, b in zip(w_full, w_tail))


def test_parse_expert_cap():
    assert _parse(routed_group_steps=True).expert_cap is None
    assert _parse(routed_group_steps=True, routed_expert_cap="70,0,70,70").expert_cap == (70, 0, 70, 70)
    assert _parse(routed_group_steps=True, routed_expert_cap="none").expert_cap is None
    assert _parse(routed_group_steps=True, routed_expert_cap="0,0,0,0").expert_cap is None
    with pytest.raises(ValueError, match="needs routed_group_steps=true"):
        _parse(routed_expert_cap="1,1,1,1")
    with pytest.raises(ValueError, match="has 3 values, expected 4"):
        _parse(routed_group_steps=True, routed_expert_cap="1,1,1")
    with pytest.raises(ValueError, match=">= 0"):
        _parse(routed_group_steps=True, routed_expert_cap="1,-1,1,1")
    for bad in ("1,1.5,1,1", "1,a,1,1"):
        with pytest.raises(ValueError, match="whole numbers"):
            _parse(routed_group_steps=True, routed_expert_cap=bad)
    for bad in ("1,,1,1", "1,'',1,1,1", '1,"",1,1', "[1,1,1,1,]"):
        with pytest.raises(ValueError, match="empty value"):
            _parse(routed_group_steps=True, routed_expert_cap=bad)
    with pytest.raises(ValueError, match="empty value"):  # a list value (programmatic callers)
        routed_lokr.parse_config({**{k: str(v) for k, v in BASE_NET_KW.items()}, "routed_group_steps": "True",
                                  "routed_expert_cap": [1, 1, "", 1, 1]})
    assert _parse(routed_group_steps=True, routed_expert_cap=" [ '70', 0 , 70,70 ] ").expert_cap == (70, 0, 70, 70)
    assert _parse(routed_expert_cap="0,0,0,0").expert_cap is None  # all zeros = the key left out, group steps or not


def test_cap_start_up_lines_and_metadata():
    cfg = types.SimpleNamespace(**{**vars(_cfg(None)), "expert_cap": (0, 20, 0)})
    counts = rgs.window_counts(EXAMPLE_ROWS, 10, None, cfg.trainable_experts, cfg.expert_cap)
    lines = rgs.summary_lines(counts, cfg, 10)
    assert any(s.startswith("routed_expert_cap: 0,20,0 (0 = no cap)") for s in lines)
    y = [s for s in lines if "yakoutake" in s]
    assert len(y) == 1 and "311 rows -> base 20 windows (capped from 32: a rotating 200-row subset" in y[0]
    assert "+ boost 0 = 20 steps, 200 rows per epoch" in y[0]
    assert "kuritake: 220 rows -> base 22 windows (+0 top-up rows) + boost 0 = 22 steps" in " ".join(lines)
    win = json.loads(rgs.metadata(counts, cfg, 10, 42)["ss_routed_group_windows"])
    assert win["expert_cap"] == [0, 20, 0] and win["routes"]["yakoutake"]["capped_from"] == 32
    assert "capped_from" not in win["routes"]["kuritake"] and win["steps_per_epoch"] == 60
