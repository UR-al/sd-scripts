"""CPU tests for routed-lokr with the shared branch taken from a plain LyCORIS LoKr file
(`routed_shared_from=<lokr .safetensors>`, library/routed_lokr_shared_from.py) and for `routed_unmatched=skip`.

1. Config: structure read from the file, every refusal (no DoRA, input-axis DoRA, explicit conflicts, shared_only,
   routed_parent together, a routed file, module / shape / alpha / dora_scale mismatches) listed in one error.
2. Equivalence with the plain LoKr: the merged weight of every module for no trigger and for every untrained expert equals
   LyCORIS' fast-path rebuild bit for bit; the network output matches; the export's shared-only diff gives the same
   weight. An optional check on a real file (env ROUTED_SHARED_FROM_REAL=<path>, optionally ROUTED_SHARED_FROM_BASE=<base
   model .safetensors> for the real base weights) samples one module per kind; rows whose DoRA factor s = m / ||V|| is
   outside [0.5, 2] differ from the fast path by its rounding of 1 * (s - 1) + 1 (bounded, see the test).
3. Training: the shared branch and dora_scale are frozen (not in the optimizer, bit-identical after a CAME step), the
   experts train; save / reload / resume keep the source tensors byte-exact; metadata records the source.
4. routed_unmatched=skip drops trigger-less images, rebuilds the buckets and the group index; window counts.
5. Without the new keys nothing changes.

Run: CUDA_VISIBLE_DEVICES=-1 venv_t214/Scripts/python.exe -B -m pytest tests/test_routed_shared_from.py
"""

from __future__ import annotations

import argparse
import json
import os
import re
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from torch import nn

import routed_lokr_export as rle
from library import lycoris_fast, routed_group_steps as rgs, routed_lokr, routed_lokr_append as rla
from library import routed_lokr_shared_from as rsf
from library import train_util
from library import lycoris_algo_fixes as laf
from tests.test_lycoris_algo_fixes import loss_fn, make_batch, make_model, make_net
from tests.test_routed_lokr import (  # noqa: F401  (_env: autouse fixture, came_cls: fixture)
    BASE_NET_KW,
    LOG,
    _env,
    _save_toy_base_safetensors,
    came_cls,
    make_routed_net,
    perturb_routed_network,
)

torch.set_num_threads(4)
torch.backends.mkldnn.enabled = False

PLAIN_ARGS = {"algo": "lokr", "factor": "4", "full_matrix": "True", "dora_wd": "True", "wd_on_output": "True",
              "train_norm": "False", "preset": "anima-exp"}
TRIGGERS = "@a,@b,@c"
BASE_SHA = "a" * 64


def _mods(net):
    return laf._routed_lokr_modules(net)


def _plain_mods(net):
    return {m.lora_name: m for m in net.unet_loras}


def make_plain_file(tmp_path, name="plain-000010.safetensors", seed=3, net_kw=None, args=None, md=None, base_seed=0):
    """A perturbed plain LoKr+DoRA network saved like the trainer does (fp32, ss_network_args etc.), and the network."""
    model = make_model(seed=base_seed)
    kw = {"factor": 4, "full_matrix": True, "dora_wd": True, "wd_on_output": True, **(net_kw or {})}
    net = make_net(model, "lokr", 10000, 10000, **kw)
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for n, p in net.named_parameters():
            if n.endswith("dora_scale"):
                p.mul_(1.0 + 0.05 * torch.randn(p.shape, generator=g))
            else:
                p.copy_(torch.randn(p.shape, generator=g) * 0.05)
    meta = {
        "ss_network_module": "lycoris.kohya",
        "ss_network_dim": "10000",
        "ss_network_alpha": "10000.0",
        "ss_network_args": json.dumps({**PLAIN_ARGS, **(args or {})}),
        "ss_epoch": "10",
        "ss_new_sd_model_hash": BASE_SHA,
        **(md or {}),
    }
    path = str(tmp_path / name)
    net.save_weights(path, torch.float32, meta)
    return path, net, model


def rewrite(path, out, drop=(), add=None, md=None, md_drop=()):
    """Copy of a .safetensors file with tensors dropped / added and metadata changed."""
    with safe_open(path, framework="pt", device="cpu") as f:
        meta = dict(f.metadata() or {})
        sd = {k: f.get_tensor(k) for k in f.keys() if not any(k.startswith(d) for d in drop)}
    sd.update(add or {})
    meta.update(md or {})
    for k in md_drop:
        meta.pop(k, None)
    save_file(sd, out, meta)
    return out


def build_frozen(path, base_seed=0, **kw):
    model = make_model(seed=base_seed)
    net = make_routed_net(model, routed_shared_from=path, routed_triggers=TRIGGERS, routed_labels="A,B,C", **kw)
    return net, model


def forward(net, model, route, batch):
    if route is not None:
        laf.set_route_experts(net, [route])
    try:
        with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
            h, _ = model(batch["x"], batch["c"])
        return h.float()
    finally:
        if route is not None:
            laf.clear_route_experts(net)


def plain_weight(pm, out_dtype=torch.float32):
    """LyCORIS' fast-path merged weight of a plain LoKr module (lycoris_fast._rebuild_weight)."""
    W0 = pm.get_org_weight_for_compute(torch.device("cpu")).detach()
    return lycoris_fast._rebuild_weight(W0, pm.lokr_w1, pm.lokr_w2, float(pm.scale), pm.dora_scale, pm.multiplier_buf,
                                        pm._dora_eps, pm._dora_norm_dims, out_dtype).detach()


# ======================================================================================================================
# 1. config & refusals
# ======================================================================================================================


def test_config_reads_the_structure_from_the_file(tmp_path):
    path, _, _ = make_plain_file(tmp_path)
    cfg = routed_lokr.parse_config({"routed_shared_from": path, "routed_triggers": TRIGGERS})
    assert cfg.shared_factor == 4 and cfg.shared_full_matrix and not cfg.shared_decompose_both
    assert cfg.shared_dim == 10000 and cfg.dora and cfg.wd_on_output
    assert cfg.shared_from_path == os.path.abspath(path) and cfg.shared_frozen and not cfg.parent_path
    assert cfg.trainable_experts == (0, 1, 2) and cfg.frozen_experts == 0
    # explicit values equal to the file's are fine; shared_alpha has no effect with full_matrix
    explicit = {k: str(v) for k, v in BASE_NET_KW.items()}
    cfg2 = routed_lokr.parse_config({**explicit, "routed_shared_from": f"'{path}'", "routed_triggers": TRIGGERS,
                                     "factor": "4", "shared_alpha": "1", "routed_unmatched": "skip"})
    assert cfg2.shared_alpha == 10000.0 and cfg2.unmatched_policy == "skip"
    assert rsf.source_epoch(path, {}) == (10, "file name")
    assert rsf.source_epoch(path, {"ss_epoch": "7"}) == (7, "ss_epoch")


@pytest.mark.parametrize(
    "args, kw, match",
    [
        ({"dora_wd": "False"}, {}, "no DoRA"),
        ({"wd_on_output": "False"}, {}, "input axis"),
        ({"algo": "locon"}, {}, "needs algo=lokr"),
        ({"rs_lora": "True"}, {}, "rs_lora=True"),
        ({}, {"factor": "8"}, r"shared_factor=8 \(file 4\)"),
        ({}, {"shared_full_matrix": "False"}, r"shared_full_matrix=False \(file True\)"),
        ({}, {"routed_unmatched": "shared_only"}, "routed_unmatched=shared_only"),
    ],
)
def test_refusals_from_the_file_metadata(tmp_path, args, kw, match):
    path, _, _ = make_plain_file(tmp_path)
    if args:
        meta = json.loads(safe_open(path, framework="pt", device="cpu").metadata()["ss_network_args"])
        path = rewrite(path, str(tmp_path / "changed.safetensors"), md={"ss_network_args": json.dumps({**meta, **args})})
    with pytest.raises(ValueError, match=match) as exc:
        routed_lokr.parse_config({"routed_shared_from": path, "routed_triggers": TRIGGERS, **kw})
    assert "routed-lokr:" in str(exc.value) and "쓸 수 없습니다" in str(exc.value)


def test_all_problems_listed_in_one_error(tmp_path):
    path, _, _ = make_plain_file(tmp_path)
    path = rewrite(path, str(tmp_path / "x.safetensors"),
                   md={"ss_network_args": json.dumps({**PLAIN_ARGS, "dora_wd": "False"})})
    with pytest.raises(ValueError) as exc:
        routed_lokr.parse_config({"routed_shared_from": path, "routed_triggers": TRIGGERS, "factor": "8",
                                  "routed_unmatched": "shared_only"})
    text = str(exc.value)
    assert "(3):" in text and "no DoRA" in text and "shared_factor=8" in text and "shared_only" in text
    assert "(3개):" in text


def test_other_refusals(tmp_path):
    path, _, _ = make_plain_file(tmp_path)
    with pytest.raises(ValueError, match="cannot be combined"):
        routed_lokr.parse_config({"routed_shared_from": path, "routed_parent": path, "routed_triggers": TRIGGERS})
    with pytest.raises(ValueError, match="file not found"):
        routed_lokr.parse_config({"routed_shared_from": str(tmp_path / "nope.safetensors"), "routed_triggers": TRIGGERS})
    no_args = rewrite(path, str(tmp_path / "no_args.safetensors"), md_drop=("ss_network_args",))
    with pytest.raises(ValueError, match="no ss_network_args"):
        routed_lokr.parse_config({"routed_shared_from": no_args, "routed_triggers": TRIGGERS})
    routed, _ = build_frozen(path)
    routed_path = str(tmp_path / "routed.safetensors")
    routed.save_weights(routed_path, torch.float32, {})
    with pytest.raises(ValueError, match="routed-lokr file, not a plain LoKr.*routed_parent"):
        routed_lokr.parse_config({"routed_shared_from": routed_path, "routed_triggers": TRIGGERS})


def test_module_mismatches_are_listed(tmp_path):
    path, _, _ = make_plain_file(tmp_path)
    # another factorisation under the same metadata: every module's shapes differ
    other, _, _ = make_plain_file(tmp_path, name="f8.safetensors", net_kw={"factor": 8})
    wrong = rewrite(other, str(tmp_path / "f8_as_f4.safetensors"), md={"ss_network_args": json.dumps(PLAIN_ARGS)})
    with pytest.raises(ValueError, match="does not fit") as exc:
        build_frozen(wrong)
    text = str(exc.value)
    assert "shape" in text
    assert "(12):" in text  # mlp1 / mlp2 / ada of both blocks, w1 and w2 (q factorises the same way)

    # missing / extra modules, no dora_scale, another alpha
    t = load_file(path)
    edited = rewrite(
        path, str(tmp_path / "edited.safetensors"),
        drop=("lora_unet_blocks_1_q.",),
        add={"lora_unet_blocks_9_q.lokr_w1": torch.zeros(4, 4), "lora_unet_blocks_9_q.lokr_w2": torch.zeros(8, 8),
             "lora_unet_blocks_9_q.alpha": torch.tensor(10000.0),
             "lora_unet_blocks_0_mlp1.alpha": torch.tensor(5.0)},
    )
    edited = rewrite(edited, str(tmp_path / "edited2.safetensors"), drop=("lora_unet_blocks_0_q.dora_scale",))
    with pytest.raises(ValueError) as exc:
        build_frozen(edited)
    text = str(exc.value)
    assert "1 network modules are not in the file: lora_unet_blocks_1_q" in text
    assert "1 file modules are not in this network: lora_unet_blocks_9_q" in text
    assert "lora_unet_blocks_0_q: no dora_scale in the file" in text
    assert "lora_unet_blocks_0_mlp1.alpha: 5 in the file, 10000 here" in text
    assert "(4):" in text and len(t) == 32


# ======================================================================================================================
# 2. equivalence with the plain LoKr
# ======================================================================================================================


def test_merged_weights_equal_the_plain_lokr_bit_for_bit(tmp_path):
    path, plain, _ = make_plain_file(tmp_path)
    net, _ = build_frozen(path)
    pm = _plain_mods(plain)
    mods = _mods(net)
    assert sorted(m.lora_name for m in mods) == sorted(pm)
    for m in mods:
        ref = plain_weight(pm[m.lora_name])
        for e in (-1, 0, 1, 2):  # no trigger and every (untrained) expert
            got = m.effective_weight_for_expert(e, 1.0, torch.device("cpu"), torch.float32)
            assert torch.equal(got, ref), (m.lora_name, e, float((got - ref).abs().max()))
            assert torch.equal(got.to(torch.bfloat16), plain_weight(pm[m.lora_name], torch.bfloat16))


def test_network_output_matches_the_plain_lokr(tmp_path):
    path, plain, plain_model = make_plain_file(tmp_path)
    net, model = build_frozen(path)
    for seed in (1, 2):
        b = make_batch(seed, B=2)
        ref = forward(plain, plain_model, None, b)
        for route in (-1, 0, 2):
            got = forward(net, model, route, b)
            # the autocast-off adaLN Linear takes LyCORIS' stock forward in the plain network; the other Linears the
            # fast path (bit-identical weights): the outputs agree to bf16 rounding
            assert float((got - ref).abs().max()) <= 2e-2 * float(ref.abs().max()), (route, float((got - ref).abs().max()))


def test_autocast_linears_match_the_plain_lokr_bit_for_bit(tmp_path):
    path, plain, _ = make_plain_file(tmp_path)
    net, _ = build_frozen(path)
    pm = _plain_mods(plain)
    g = torch.Generator().manual_seed(5)
    for m in _mods(net):
        if m.lora_name.endswith("_ada"):
            continue  # runs with autocast off in the toy model (Anima adaLN)
        p = pm[m.lora_name]
        x = torch.randn(3, 5, m.org_module[0].in_features, generator=g).bfloat16()
        with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
            ref = p(x)
            for e in (-1, 1):
                laf.set_route_experts(net, [e])
                got = m(x)
                laf.clear_route_experts(net)
                assert got.dtype == ref.dtype and torch.equal(got, ref), (m.lora_name, e)


def test_export_shared_only_gives_the_plain_weight(tmp_path):
    base = _save_toy_base_safetensors(make_model(seed=0, dtype=torch.float32), str(tmp_path / "base.safetensors"))
    base_sha = rle.sha256_file(base)
    path, plain, model = make_plain_file(tmp_path, md={"ss_new_sd_model_hash": base_sha})
    net, _ = build_frozen(path)
    routed_path = str(tmp_path / "routed_e0.safetensors")
    net.save_weights(routed_path, torch.float32, {"ss_new_sd_model_hash": base_sha})
    out = str(tmp_path / "shared.safetensors")
    rle.export_bake_point(routed_path, base, out, shared_only=True, fmt="diff", save_precision="float")
    diffs = load_file(out)
    pm = _plain_mods(plain)
    worst = 0.0
    for name, p in pm.items():
        ref = plain_weight(p)
        W0 = p.get_org_weight_for_compute(torch.device("cpu")).float()
        got = W0 + diffs[f"{name}.diff"]
        ulp = torch.finfo(torch.float32).eps * float(ref.abs().max())
        # the export's W_final is the plain formula; adding the stored diff back to W0 rounds once more
        worst = max(worst, float((got - ref).abs().max()) / ulp)
    assert worst <= 2.0, worst


# ======================================================================================================================
# 3. frozen shared branch: optimizer, CAME step, save / reload / resume, metadata
# ======================================================================================================================


def test_shared_frozen_and_experts_trained_with_came(tmp_path, came_cls):
    path, _, _ = make_plain_file(tmp_path)
    net, model = build_frozen(path)
    mods = _mods(net)
    src = load_file(path)
    for m in mods:
        assert all(not p.requires_grad for p in m.shared.parameters()) and not m.dora_scale.requires_grad
        assert all(p.requires_grad for e in range(3) for p in m.experts[e].parameters())
        assert all(p.requires_grad for p in m.expert_dora_delta)
    net.requires_grad_(True)  # kohya.py does this before training; the patched requires_grad_ re-freezes the source
    assert all(not p.requires_grad for m in mods for p in list(m.shared.parameters()) + [m.dora_scale])
    assert laf.refreeze_routed_parent(net) == 0
    groups = net.prepare_optimizer_params(text_encoder_lr=None, unet_lr=2e-3, learning_rate=2e-3)[0]
    names = {g["name"] for g in groups}
    assert not any("shared" in n for n in names), names
    in_opt = {id(p) for g in groups for p in g["params"]}
    assert all(id(p) not in in_opt for m in mods for p in list(m.shared.parameters()) + [m.dora_scale])

    opt = came_cls(groups, lr=2e-3, state_storage_device="cpu", state_storage_dtype="float32", weight_decay=0.1,
                   weight_decouple=True, betas=(0.9, 0.999, 0.9999), bias_correction=True)
    snap = {id(p): p.detach().clone() for p in net.parameters()}
    opt.zero_grad(set_to_none=True)
    for seed, e in ((11, 0), (12, 2)):
        laf.set_route_experts(net, [e])
        (loss_fn(model, make_batch(seed, B=1)) * 0.5).backward()
        laf.clear_route_experts(net)
    laf.check_routed_parent_after_backward(net, LOG)
    opt.step()
    for m in mods:
        for k, v in m.shared.state_dict().items():
            assert torch.equal(v, src[f"{m.lora_name}.{k}"]), (m.lora_name, k)
        assert torch.equal(m.dora_scale, src[f"{m.lora_name}.dora_scale"])
        for e, moved in ((0, True), (1, False), (2, True)):
            changed = any(not torch.equal(p, snap[id(p)]) for p in m.experts[e].parameters())
            assert changed == moved, (m.lora_name, e)
    rla.get_parent(net).verify_network(mods, "test")


def test_modified_frozen_tensor_is_caught(tmp_path):
    path, _, _ = make_plain_file(tmp_path)
    net, model = build_frozen(path)
    with torch.no_grad():
        _mods(net)[0].dora_scale.add_(1e-3)
    laf.set_route_experts(net, [0])
    loss_fn(model, make_batch(1, B=1)).backward()
    laf.clear_route_experts(net)
    with pytest.raises(RuntimeError, match="frozen shared tensors were modified"):
        laf.check_routed_parent_after_backward(net, LOG)


def _train(net, model, steps=2, lr=5e-3):
    groups = net.prepare_optimizer_params(text_encoder_lr=None, unet_lr=lr, learning_rate=lr)[0]
    opt = torch.optim.AdamW(groups, lr=lr)
    for s in range(steps):
        opt.zero_grad(set_to_none=True)
        laf.set_route_experts(net, [s % 3])
        loss_fn(model, make_batch(100 + s, B=1)).backward()
        laf.clear_route_experts(net)
        opt.step()
    return opt


def test_save_reload_metadata_and_resume(tmp_path):
    path, _, _ = make_plain_file(tmp_path)
    net, model = build_frozen(path, routed_unmatched="skip")
    opt = _train(net, model)
    out = str(tmp_path / "out" / "frozen-000001.safetensors")
    os.makedirs(os.path.dirname(out))
    net.save_weights(out, torch.float16, {"ss_new_sd_model_hash": BASE_SHA})

    src = load_file(path)
    with safe_open(out, framework="pt", device="cpu") as f:
        md = f.metadata()
        saved = {k: f.get_tensor(k) for k in f.keys()}
    for k, v in src.items():  # the source tensors byte-exact (fp32), not re-cast to the save precision
        nk = rsf.SharedFromPlain.net_key(None, k)
        assert saved[nk].dtype == v.dtype and torch.equal(saved[nk], v), nk
    assert saved["lora_unet_blocks_0_q.experts.0.lokr_w1"].dtype == torch.float16
    assert saved["lora_unet_blocks_0_q.expert_dora_delta"].dtype == torch.float32
    lineage = json.loads(md[rsf.SHARED_FROM_METADATA_KEY])
    assert lineage["file"] == os.path.basename(path) and lineage["sha256"] == rla.file_sha256(path)
    assert lineage["epoch"] == 10 and lineage["epoch_from"] == "ss_epoch" and lineage["frozen"] is True
    assert lineage["base_sha256"] == BASE_SHA and lineage["modules"] == 8
    rc = json.loads(md["ss_routed_lokr"])
    assert rc["unmatched_policy"] == "skip" and rc["triggers"] == ["@a", "@b", "@c"]
    assert "ss_routed_parent" not in md
    assert os.path.dirname(path) not in json.dumps(md)  # no absolute path of the source in the file

    # reload (--network_weights): the experts come back, the shared branch stays the source's and frozen
    net2, model2 = build_frozen(path, routed_unmatched="skip")
    info = net2.load_weights(out)
    assert not info.get("missing keys") and not info.get("unexpected keys")
    mods2 = _mods(net2)
    rla.get_parent(net2).verify_network(mods2, "reload")
    b = make_batch(7, B=1)
    assert torch.equal(forward(net2, model2, -1, b), forward(net, model, -1, b))  # shared branch: byte-exact source
    for m, m2 in zip(_mods(net), mods2):
        for (k, p), (k2, p2) in zip(m.experts.named_parameters(), m2.experts.named_parameters()):
            assert k == k2 and torch.equal(p2, p.detach().half().to(p2.dtype)), (m.lora_name, k)

    # resume (accelerate save_state / load_state go through the module state_dict): same values, still frozen
    state = {k: v.clone() for k, v in net.state_dict().items()}
    net3, model3 = build_frozen(path, routed_unmatched="skip")
    net3.load_state_dict(state, strict=True)
    mods3 = _mods(net3)
    assert all(not p.requires_grad for m in mods3 for p in list(m.shared.parameters()) + [m.dora_scale])
    rla.get_parent(net3).verify_network(mods3, "resume")
    for r in (-1, 0, 1, 2):
        assert torch.equal(forward(net3, model3, r, b), forward(net, model, r, b))
    _train(net3, model3, steps=1)
    rla.get_parent(net3).verify_network(mods3, "after resume")

    # the source file is never overwritten; another base model is refused
    with pytest.raises(ValueError, match="overwrite the source file"):
        net.save_weights(path, torch.float16, {"ss_new_sd_model_hash": BASE_SHA})
    with pytest.raises(ValueError, match="another base model"):
        laf.check_routed_parent_base(net, "b" * 64, LOG)
    laf.check_routed_parent_base(net, BASE_SHA, LOG)


def test_changed_source_file_stops_the_save(tmp_path):
    path, _, _ = make_plain_file(tmp_path)
    net, model = build_frozen(path)
    t = load_file(path)
    t["lora_unet_blocks_0_q.lokr_w2"] = t["lora_unet_blocks_0_q.lokr_w2"] + 1
    meta = safe_open(path, framework="pt", device="cpu").metadata()
    save_file(t, path, meta)
    out = str(tmp_path / "o.safetensors")
    with pytest.raises(ValueError, match="changed during the run"):
        net.save_weights(out, torch.float16, {})
    assert not os.path.exists(out)


def test_trainer_arg_checks(tmp_path):
    path, _, _ = make_plain_file(tmp_path)
    cfg = routed_lokr.parse_config({"routed_shared_from": path, "routed_triggers": TRIGGERS})
    routed_lokr.set_active_config(cfg)
    ok = argparse.Namespace(output_dir=str(tmp_path / "out"), output_name="run", save_model_as="safetensors")
    laf.check_routed_lokr_args(ok)
    with pytest.raises(ValueError, match="full_bf16"):
        laf.check_routed_lokr_args(argparse.Namespace(**{**vars(ok), "full_bf16": True}))
    with pytest.raises(ValueError, match="full_fp16"):
        laf.check_routed_lokr_args(argparse.Namespace(**{**vars(ok), "full_fp16": True}))
    with pytest.raises(ValueError, match="saves or removes"):
        laf.check_routed_lokr_args(argparse.Namespace(**{**vars(ok), "output_dir": str(tmp_path), "output_name": "plain"}))


def test_group_steps_with_ratio_and_frozen_shared(tmp_path, came_cls):
    path, _, _ = make_plain_file(tmp_path)
    net, model = build_frozen(path, routed_group_steps=True, routed_expert_ratio="1,1,1", routed_unmatched="skip")
    cfg = _mods(net)[0].cfg
    counts = rgs.window_counts({0: 220, 1: 311, 2: 37}, 10, cfg.expert_ratio, cfg.trainable_experts)
    assert [(counts[r].base, counts[r].boost) for r in (0, 1, 2)] == [(22, 10), (32, 0), (4, 28)]
    assert rgs.steps_per_epoch(counts) == 96
    assert rgs.compile_variants(counts, cfg) == 3  # frozen shared: a boost step has the base step's graph
    plain_cfg = routed_lokr.parse_config({"routed_triggers": TRIGGERS, "routed_group_steps": "true",
                                          "routed_expert_ratio": "1,1,1"})
    assert rgs.compile_variants(counts, plain_cfg) == 5
    assert any("routed_shared_from" in line for line in rgs.summary_lines(counts, cfg, 10))
    assert not any("routed_shared_from" in line for line in rgs.summary_lines(counts, plain_cfg, 10))
    laf._hoist_route_step(_mods(net), (2,), True)  # block compile: a boost step keeps the base step's graph key
    assert all(m.__dict__["_hx_xonly"] is False for m in _mods(net))
    for m in _mods(net):
        m.__dict__.pop("_hx_xonly", None)
        m.__dict__.pop("_hx_route", None)

    groups = net.prepare_optimizer_params(text_encoder_lr=None, unet_lr=2e-3, learning_rate=2e-3)[0]
    opt = came_cls(groups, lr=2e-3, state_storage_device="cpu", state_storage_dtype="float32", weight_decay=0.1,
                   weight_decouple=True, betas=(0.9, 0.999, 0.9999), bias_correction=True)
    rgs.check_optimizer(opt, cfg)
    src = load_file(path)
    for route, boost in ((1, False), (2, True)):
        opt.zero_grad(set_to_none=True)
        laf.set_route_experts(net, [route], expert_only=boost)
        loss_fn(model, make_batch(route, B=1)).backward()
        laf.clear_route_experts(net)
        opt.step()
    for m in _mods(net):
        assert all(torch.equal(v, src[f"{m.lora_name}.{k}"]) for k, v in m.shared.state_dict().items())
        assert torch.equal(m.dora_scale, src[f"{m.lora_name}.dora_scale"])
    laf.check_routed_parent_after_backward(net, LOG)


# ======================================================================================================================
# 4. routed_unmatched=skip
# ======================================================================================================================


def _subset(repeats=1):
    return types.SimpleNamespace(resolution=None, batch_size=None, flip_aug=False, num_repeats=repeats, img_count=0,
                                 keep_tokens_separator="|||", caption_separator=",")


def _dataset(rows):
    """A real train_util.BaseDataset with buckets: rows = [(key, caption, (w, h), subset)]."""
    ds = train_util.BaseDataset((512, 512), 1.0, False, False)
    ds.batch_size = 1
    ds.enable_bucket = True
    ds.min_bucket_reso, ds.max_bucket_reso, ds.bucket_reso_steps = 256, 1024, 64
    ds.bucket_no_upscale = False
    ds.multires_training = False
    ds.num_train_images = ds.num_reg_images = ds.num_val_images = 0
    subsets = []
    for key, caption, size, subset in rows:
        info = train_util.ImageInfo(key, subset.num_repeats, caption, False, False, key)
        info.image_size = size
        ds.register_image(info, subset)
        ds.num_train_images += subset.num_repeats
        subset.img_count += 1
        if not any(s is subset for s in subsets):
            subsets.append(subset)
    ds.subsets = subsets
    ds.make_buckets()
    return ds


def _rows(prefix, n, trig, size, subset):
    head = f"{trig}, " if trig else ""
    return [(f"{prefix}{i}", f"{head}tag{i} ||| text", size, subset) for i in range(n)]


def test_skip_drops_rows_and_rebuilds_buckets_and_the_group_index():
    sa, sb = _subset(2), _subset(1)
    rows0 = _rows("a", 4, "@a", (512, 512), sa) + _rows("n", 3, "", (768, 512), sa) + _rows("b", 2, "@b", (512, 768), sb)
    rows1 = _rows("c", 3, "@c", (512, 512), _subset(3)) + _rows("m", 2, "", (512, 512), _subset(3))
    group = train_util.DatasetGroup([_dataset(rows0), _dataset(rows1)])
    assert len(group) == 4 * 2 + 3 * 2 + 2 + 3 * 3 + 2 * 3

    cfg = routed_lokr.parse_config({"routed_triggers": TRIGGERS, "routed_unmatched": "skip"})
    summary = train_util.resolve_dataset_route_triggers(group, cfg)
    assert summary == {"@a": 4, "@b": 2, "@c": 3, "skipped": 5}

    kept0 = _dataset(_rows("a", 4, "@a", (512, 512), _subset(2)) + _rows("b", 2, "@b", (512, 768), _subset(1)))
    kept1 = _dataset(_rows("c", 3, "@c", (512, 512), _subset(3)))
    for ds, ref in zip(group.datasets, (kept0, kept1)):
        assert sorted(ds.image_data) == sorted(ref.image_data) and sorted(ds.image_to_subset) == sorted(ds.image_data)
        assert len(ds) == len(ref) and ds.num_train_images == ref.num_train_images
        assert [sorted(b) for b in ds.batch_buckets] == [sorted(b) for b in ref.batch_buckets]
        assert [len(b) for b in ds.bucket_manager.buckets if b] == [len(b) for b in ref.bucket_manager.buckets if b]
    assert sa.img_count == 4 and sb.img_count == 2
    assert group.cumulative_sizes == [len(kept0), len(kept0) + len(kept1)]
    assert len(group) == 4 * 2 + 2 + 3 * 3 and group.num_train_images == 4 * 2 + 2 + 3 * 3
    assert sorted(group.image_data) == sorted([*kept0.image_data, *kept1.image_data])
    routes = rgs.index_routes(group)
    assert sorted(routes) == [0] * 8 + [1] * 2 + [2] * 9
    captions = [info.caption for ds in group.datasets for info in ds.image_data.values()]
    assert all(not c.startswith("@") for c in captions)  # strip_trigger as usual


def test_skip_refuses_an_emptied_dataset_and_keeps_other_errors():
    cfg = routed_lokr.parse_config({"routed_triggers": TRIGGERS, "routed_unmatched": "skip"})
    group = train_util.DatasetGroup([_dataset(_rows("n", 2, "", (512, 512), _subset()))])
    with pytest.raises(ValueError, match="removed every image"):
        train_util.resolve_dataset_route_triggers(group, cfg)
    bad = train_util.DatasetGroup([_dataset([("x", "@a, @b, t ||| s", (512, 512), _subset())])])
    with pytest.raises(ValueError, match="multiple routing triggers"):
        train_util.resolve_dataset_route_triggers(bad, cfg)


def test_skip_with_routed_parent(tmp_path):
    from tests.test_routed_lokr_append import make_parent

    parent, _ = make_parent(tmp_path)
    cfg = routed_lokr.parse_config({"routed_parent": parent, "routed_triggers": "@c", "routed_unmatched": "skip"})
    assert cfg.unmatched_policy == "skip"
    with pytest.raises(ValueError, match="shared_only is not supported with routed_parent"):
        routed_lokr.parse_config({"routed_parent": parent, "routed_triggers": "@c", "routed_unmatched": "shared_only"})


# ======================================================================================================================
# 5. without the new keys
# ======================================================================================================================


def test_without_the_keys_nothing_changes(tmp_path):
    cfg = routed_lokr.parse_config({"routed_triggers": TRIGGERS})
    assert cfg.shared_from_path == "" and not cfg.shared_frozen and cfg.unmatched_policy == "error"
    assert routed_lokr.parse_config({"routed_triggers": TRIGGERS, "routed_shared_from": "none"}).shared_from_path == ""
    net = make_routed_net(make_model(seed=0), routed_triggers=TRIGGERS)
    assert rla.get_parent(net) is None
    assert all(p.requires_grad for m in _mods(net) for p in m.shared.parameters())
    names = {g["name"] for g in net.prepare_optimizer_params(text_encoder_lr=None, unet_lr=1e-3, learning_rate=1e-3)[0]}
    assert "unet_shared" in names and "unet_shared_dora" in names
    path = str(tmp_path / "r.safetensors")
    net.save_weights(path, torch.float16, {})
    assert rsf.SHARED_FROM_METADATA_KEY not in safe_open(path, framework="pt", device="cpu").metadata()
    def group():
        return train_util.DatasetGroup([_dataset(_rows("n", 1, "", (512, 512), _subset()) +
                                                 _rows("a", 1, "@a", (512, 512), _subset()))])

    with pytest.raises(ValueError, match="no routing trigger"):
        train_util.resolve_dataset_route_triggers(group(), cfg)
    shared_only = routed_lokr.parse_config({"routed_triggers": TRIGGERS, "routed_unmatched": "shared_only"})
    g = group()
    assert train_util.resolve_dataset_route_triggers(g, shared_only) == {"@a": 1, "@b": 0, "@c": 0, "shared_only": 1}
    assert len(g.datasets[0].image_data) == 2 and len(g) == 2


# ======================================================================================================================
# real file (optional): ROUTED_SHARED_FROM_REAL=<plain LoKr .safetensors>
# ======================================================================================================================


@pytest.mark.skipif(not os.environ.get("ROUTED_SHARED_FROM_REAL"), reason="set ROUTED_SHARED_FROM_REAL=<lokr file>")
def test_real_file_one_module_per_kind():
    path = os.environ["ROUTED_SHARED_FROM_REAL"]
    cfg = routed_lokr.parse_config({"routed_shared_from": path, "routed_triggers": TRIGGERS, "expert_factor": "4",
                                    "expert_full_matrix": "True"})
    routed_lokr.set_active_config(cfg)
    src = rsf.SharedFromPlain(path, cfg)
    kinds = {}
    for p in src.prefixes:
        kinds.setdefault(re.sub(r"_blocks_\d+_", "_blocks_N_", p), p)
    g = torch.Generator().manual_seed(0)
    base_path = os.environ.get("ROUTED_SHARED_FROM_BASE", "")  # optional: the real base model's weights
    base = safe_open(base_path, framework="pt", device="cpu") if base_path else None
    bmap = rle.build_base_weight_map(list(base.keys())) if base is not None else {}
    mods, plain = [], {}
    with safe_open(path, framework="pt", device="cpu") as f:
        for prefix in kinds.values():
            w1, w2 = f.get_tensor(f"{prefix}.lokr_w1"), f.get_tensor(f"{prefix}.lokr_w2")
            dora = f.get_tensor(f"{prefix}.dora_scale")
            out_dim, in_dim = w1.shape[0] * w2.shape[0], w1.shape[1] * w2.shape[1]
            if base is not None:
                w = base.get_tensor(bmap[prefix])
                assert tuple(w.shape) == (out_dim, in_dim), prefix
            else:
                w = torch.randn(out_dim, in_dim, generator=g)
                w = (w / w.norm(dim=1, keepdim=True) * dora).bfloat16()  # ||W0||_row ~ m: a realistic scale
            lin = nn.Linear(in_dim, out_dim, bias=False).bfloat16()
            lin.weight.data.copy_(w)
            lin.weight.requires_grad_(False)
            m = routed_lokr.get_module_class()(prefix, lin, 1.0, 10000, 10000)
            m.apply_to()
            mods.append(m)
            plain[prefix] = (w, w1, w2, dora)
    src.load_into(mods, partial=True)
    eps = torch.tensor(torch.finfo(torch.float32).eps)
    for m in mods:
        w, w1, w2, dora = plain[m.lora_name]
        ref = lycoris_fast._rebuild_weight(w, w1, w2, 1.0, dora, torch.tensor(1.0), eps, (1,), torch.float32)
        V = w + torch.kron(w1, w2)
        s = dora / (torch.linalg.vector_norm(V, dim=1, keepdim=True) + eps)
        exact = ((s >= 0.5) & (s <= 2.0)).flatten()  # LyCORIS' mult*(s-1)+1 is exact there (Sterbenz)
        # elsewhere the fast path's (s-1)+1 rounds at |s-1| and |s| (routed multiplies by s directly)
        bound = 2 * torch.finfo(torch.float32).eps * V.abs() * (1 + s.abs())
        for e in (-1, 0):
            got = m.effective_weight_for_expert(e, 1.0, torch.device("cpu"), torch.float32)
            assert torch.equal(got[exact], ref[exact]), m.lora_name
            assert bool(((got - ref).abs() <= bound).all()), m.lora_name
        d_eff, _ = rle.apply_dora_formula_fp32(w, torch.kron(w1, w2), dora)  # the export's formula
        ulp = torch.finfo(torch.float32).eps * float(ref.abs().max())
        assert float((d_eff + w.float() - ref).abs().max()) <= 2 * ulp
