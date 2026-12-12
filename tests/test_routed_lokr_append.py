"""CPU tests for Routed-LoKr append mode (`routed_parent=<routed-lokr file>`, library/routed_lokr_append.py).

1. Config: parent triggers + new triggers, labels, structure inherited from the parent, refused conflicts.
2. Network: parent experts are parameter-free placeholders, shared / m_S / parent DoRA rows equal the parent and stay
   frozen through requires_grad_(True); a new expert starts at the parent's shared-only output.
3. Optimizer: only the new experts (and their DoRA rows) are trained; --learning_rate_DoRA keeps the expert ratio.
4. Train -> save -> reload: parent tensors byte-exact in the written file, parent experts reproduce the parent exactly,
   the new expert keeps its trained output; a second append grows the lineage.
5. Integrity: a modified frozen tensor or a changed parent file stops the check / the save (target not written); a
   parent with other layers is refused; images and sample prompts with parent triggers are refused at start.

Run: CUDA_VISIBLE_DEVICES=-1 venv_t214/Scripts/python.exe -B -m pytest tests/test_routed_lokr_append.py
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")

import pytest
import torch
import torch._dynamo
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from library import anima_models, dora_lr, lycoris_fast, routed_lokr, routed_lokr_append, train_util
from library import anima_block_compile as bc
from library import lycoris_algo_fixes as laf
from tests.test_lycoris_algo_fixes import loss_fn, make_batch, make_model
from tests.test_routed_lokr import BASE_NET_KW, make_routed_net, perturb_routed_network

torch.set_num_threads(4)
torch.backends.mkldnn.enabled = False

LOG = logging.getLogger("test_routed_lokr_append")


@pytest.fixture(autouse=True)
def _env():
    lycoris_fast.install_fast_lokr_forward()
    laf.apply_module_patches()
    torch._dynamo.reset()
    bc._warned_oob.clear()
    yield
    laf.clear_route_experts()
    laf.set_block_compile(False)
    routed_lokr.set_active_config(None)
    anima_models.CKPT_NOGRAD_MERGED = False
    anima_models.CKPT_REUSE_ATTN = False
    torch._dynamo.reset()


def _mods(net):
    return laf._routed_lokr_modules(net)


def build(**kw):
    """(routed network, its base model); every base model has the same weights (seed 0)."""
    model = make_model(seed=0)
    return make_routed_net(model, **kw), model


def make_parent(tmp_path, name="parent.safetensors", triggers="@a,@b", labels="A,B", seed=7):
    """A perturbed 2-expert routed file saved in fp16 (DoRA magnitudes fp32), plus (network, model) reloaded from it."""
    net, _ = build(routed_triggers=triggers, routed_labels=labels)
    perturb_routed_network(net, seed=seed)
    path = str(tmp_path / name)
    net.save_weights(path, torch.float16, {})
    ref, ref_model = build(routed_triggers=triggers, routed_labels=labels)
    info = ref.load_weights(path)
    assert not info.get("missing keys") and not info.get("unexpected keys")
    return path, (ref, ref_model)


def make_append(parent_path, triggers="@c", **kw):
    return build(routed_parent=parent_path, routed_triggers=triggers, **kw)


def forward(net, model, route, batch):
    laf.set_route_experts(net, [route])
    try:
        with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
            h, _ = model(batch["x"], batch["c"])
        return h.float()
    finally:
        laf.clear_route_experts(net)


# ======================================================================================================================
# 1. config
# ======================================================================================================================


def test_config_merges_parent_triggers_labels_and_structure(tmp_path):
    path, _ = make_parent(tmp_path)
    explicit = {k: str(v) for k, v in BASE_NET_KW.items()}
    cfg = routed_lokr.parse_config({**explicit, "routed_parent": path, "routed_triggers": "@c,@d", "routed_labels": "C,D"})
    assert cfg.triggers == ("@a", "@b", "@c", "@d")
    assert cfg.labels == ("A", "B", "C", "D")
    assert cfg.frozen_experts == 2 and cfg.parent_path == os.path.abspath(path)
    assert [cfg.is_frozen_expert(e) for e in (-1, 0, 1, 2, 3)] == [False, True, True, False, False]

    # nothing structural given: everything is the parent's
    minimal = routed_lokr.parse_config({"routed_parent": path, "routed_triggers": "@c"})
    for field in ("shared_factor", "shared_full_matrix", "expert_algo", "expert_factor", "expert_full_matrix",
                  "expert_dim", "expert_alpha", "dora", "dora_mode", "axis", "artist", "strip_trigger"):
        assert getattr(minimal, field) == getattr(cfg, field), field
    assert minimal.expert_dim == 4 and minimal.expert_factor == 8 and minimal.labels == ("A", "B", "expert_2")


@pytest.mark.parametrize(
    "extra, match",
    [
        ({"expert_dim": "8"}, "disagree"),
        ({"dora_mode": "shared"}, "disagree"),
        ({"routed_artist": "someone"}, "disagree"),
        ({"routed_triggers": "@a"}, "already"),
        ({"routed_unmatched": "shared_only"}, "shared_only"),
        ({"routed_triggers": ""}, "new triggers"),
        ({"routed_labels": "C,D"}, "routed_labels"),
    ],
)
def test_config_refuses_conflicts(tmp_path, extra, match):
    path, _ = make_parent(tmp_path)
    kw = {"routed_parent": path, "routed_triggers": "@c", **extra}
    with pytest.raises(ValueError, match=match):
        routed_lokr.parse_config(kw)


def test_config_refuses_missing_or_plain_parent(tmp_path):
    with pytest.raises(ValueError, match="not found"):
        routed_lokr.parse_config({"routed_parent": str(tmp_path / "nope.safetensors"), "routed_triggers": "@c"})
    plain = str(tmp_path / "plain.safetensors")
    save_file({"x": torch.zeros(2)}, plain, {"ss_network_module": "lycoris.kohya"})
    with pytest.raises(ValueError, match="not a routed-lokr file"):
        routed_lokr.parse_config({"routed_parent": plain, "routed_triggers": "@c"})


# ======================================================================================================================
# 2. network
# ======================================================================================================================


def test_network_freezes_parent_and_new_expert_starts_at_parent_shared_output(tmp_path):
    path, (ref, ref_model) = make_parent(tmp_path)
    net, model = make_append(path)
    mods, ref_mods = _mods(net), {m.lora_name: m for m in _mods(ref)}
    assert mods and all(m.num_experts == 3 for m in mods)
    for m in mods:
        assert routed_lokr.is_parent_stub(m.experts[0]) and routed_lokr.is_parent_stub(m.experts[1])
        assert not list(m.experts[0].parameters()) and not list(m.experts[1].parameters())
        assert not routed_lokr.is_parent_stub(m.experts[2])
        r = ref_mods[m.lora_name]
        for (n, p), (_, q) in zip(m.shared.state_dict().items(), r.shared.state_dict().items()):
            assert torch.equal(p, q), n
        assert torch.equal(m.dora_scale, r.dora_scale)
        for e in range(2):
            assert torch.equal(m.expert_dora_delta[e], r.expert_dora_delta[e])
        assert not bool(torch.any(m.expert_dora_delta[2] != 0))

    # LyCORIS preparation turns requires_grad on for the whole network: the parent's tensors stay frozen
    for _ in range(2):
        net.requires_grad_(True)
        net.prepare_grad_etc(None, model)
    for m in mods:
        assert all(not p.requires_grad for p in routed_lokr_append.frozen_params(m, 2))
        assert all(p.requires_grad for p in m.experts[2].parameters()) and m.expert_dora_delta[2].requires_grad

    batch = make_batch(3, B=1)
    y_new = forward(net, model, 2, batch)
    y_ref = forward(ref, ref_model, -1, batch)
    assert torch.equal(y_new, y_ref)  # new expert: zero direction and zero DoRA row at step 0
    with pytest.raises(RuntimeError, match="frozen parent"):
        forward(net, model, 0, batch)


# ======================================================================================================================
# 3. optimizer
# ======================================================================================================================


def test_optimizer_trains_only_new_experts_and_dora_lr_keeps_ratio(tmp_path):
    path, _ = make_parent(tmp_path)
    net, _ = make_append(path, triggers="@c,@d")
    groups, descs = net.prepare_optimizer_params(text_encoder_lr=None, unet_lr=2e-6, learning_rate=2e-6)
    names = {g["name"] for g in groups}
    assert names == {"unet_expert_2", "unet_expert_2_dora", "unet_expert_3", "unet_expert_3_dora"}
    allowed = {id(p) for m in _mods(net) for e in (2, 3) for p in [*m.experts[e].parameters(), m.expert_dora_delta[e]]}
    assert all(id(p) in allowed for g in groups for p in g["params"])
    assert sum(len(g["params"]) for g in groups) == len(allowed)

    args_dora = argparse.Namespace(learning_rate_DoRA=1e-5, weight_decay_DoRA=0.0)
    out, _ = dora_lr.split_dora_param_groups(
        net, groups, descs, dora_lr.dora_learning_rate(args_dora), default_lr=2e-6,
        weight_decay=dora_lr.dora_weight_decay(args_dora), decay_keys=("weight_decay",),
    )
    by = {g["name"]: g for g in out}
    # expert lr = shared rate (2e-6) * expert_lr_ratio (0.5); DoRA override scales the shared rate -> 1e-5 * 0.5
    assert float(by["unet_expert_2"]["lr"]) == pytest.approx(1e-6)
    assert float(by["unet_expert_2_dora"]["lr"]) == pytest.approx(5e-6)


# ======================================================================================================================
# 4. train -> save -> reload
# ======================================================================================================================


def _train(net, model, route, steps=4, lr=5e-3):
    groups = net.prepare_optimizer_params(text_encoder_lr=None, unet_lr=lr, learning_rate=lr)[0]
    opt = torch.optim.AdamW(groups, lr=lr, weight_decay=0.1)
    for s in range(steps):
        laf.set_route_experts(net, [route])
        loss = loss_fn(model, make_batch(100 + s, B=1))
        loss.backward()
        laf.clear_route_experts(net)
        if s == 0:
            laf.check_routed_parent_after_backward(net, LOG)
        opt.step()
        opt.zero_grad(set_to_none=True)


def test_train_save_merge_reload_parent_exact_and_new_expert_kept(tmp_path):
    path, (ref, ref_model) = make_parent(tmp_path)
    net, model = make_append(path)
    _train(net, model, 2)
    mods = _mods(net)
    assert any(bool(torch.any(p != 0)) for m in mods for p in m.experts[2].parameters() if p.dim() == 2)
    routed_lokr_append.get_parent(net).verify_network(mods, "test")

    out = str(tmp_path / "append.safetensors")
    net.save_weights(out, torch.float16, {})
    parent = routed_lokr_append.get_parent(net)
    with safe_open(out, framework="pt", device="cpu") as f, safe_open(path, framework="pt", device="cpu") as pf:
        md = f.metadata()
        rc = json.loads(md[routed_lokr.METADATA_CONFIG_KEY])
        assert rc["triggers"] == ["@a", "@b", "@c"] and [k["label"] for k in rc["knots"]] == ["A", "B", "expert_2"]
        lineage = json.loads(md[routed_lokr_append.PARENT_METADATA_KEY])
        assert lineage["experts"] == 2 and lineage["sha256"] == routed_lokr_append.file_sha256(path)
        assert len(lineage["lineage"]) == 1
        keys = set(f.keys())
        assert set(pf.keys()) <= keys
        for k in pf.keys():
            t, r = f.get_tensor(k), pf.get_tensor(k)
            if k.endswith(".expert_dora_delta"):
                assert t.shape[0] == 3 and t.dtype == r.dtype == torch.float32 and torch.equal(t[:2], r)
            else:
                assert routed_lokr_append.tensor_sha256(t) == parent.records[k][2], k
        new = keys - set(pf.keys())
        assert new and all(".experts.2." in k for k in new)
        assert all(f.get_tensor(k).dtype == torch.float16 for k in new if not k.endswith(".alpha"))

    full, full_model = build(routed_triggers="@a,@b,@c", routed_labels="A,B,C")
    info = full.load_weights(out)
    assert not info.get("missing keys") and not info.get("unexpected keys")
    for seed in (5, 6):
        batch = make_batch(seed, B=1)
        for e in (-1, 0, 1):
            assert torch.equal(forward(full, full_model, e, batch), forward(ref, ref_model, e, batch)), e
        y_new, y_trained = forward(full, full_model, 2, batch), forward(net, model, 2, batch)
        assert float((y_new - y_trained).abs().max() / y_trained.abs().max()) < 2e-2


def test_second_append_grows_lineage_and_keeps_first_parent_bytes(tmp_path):
    path, _ = make_parent(tmp_path)
    net, model = make_append(path)
    _train(net, model, 2, steps=2)
    mid = str(tmp_path / "mid.safetensors")
    net.save_weights(mid, torch.float16, {})

    net2, model2 = make_append(mid, triggers="@d")
    assert _mods(net2)[0].cfg.triggers == ("@a", "@b", "@c", "@d") and _mods(net2)[0].cfg.frozen_experts == 3
    _train(net2, model2, 3, steps=2)
    out = str(tmp_path / "final.safetensors")
    net2.save_weights(out, torch.float16, {})
    with safe_open(out, framework="pt", device="cpu") as f, safe_open(path, framework="pt", device="cpu") as pf:
        lineage = json.loads(f.metadata()[routed_lokr_append.PARENT_METADATA_KEY])["lineage"]
        assert [x["experts"] for x in lineage] == [2, 3]
        for k in pf.keys():
            t, r = f.get_tensor(k), pf.get_tensor(k)
            if k.endswith(".expert_dora_delta"):
                assert t.shape[0] == 4 and torch.equal(t[:2], r)
            else:
                assert routed_lokr_append.tensor_sha256(t) == routed_lokr_append.tensor_sha256(r), k


# ======================================================================================================================
# 5. integrity & start-up checks
# ======================================================================================================================


def test_modified_frozen_tensor_stops_check_and_save(tmp_path):
    path, _ = make_parent(tmp_path)
    net, _ = make_append(path)
    m = _mods(net)[0]
    with torch.no_grad():
        next(iter(m.shared.parameters())).add_(1e-3)
    with pytest.raises(RuntimeError, match="frozen parent tensors"):
        laf.check_routed_parent_after_backward(net, LOG)
    out = str(tmp_path / "bad.safetensors")
    with pytest.raises(RuntimeError, match="changed"):
        net.save_weights(out, torch.float16, {})
    assert not os.path.exists(out)


def test_frozen_tensor_with_gradient_stops_save(tmp_path):
    path, _ = make_parent(tmp_path)
    net, _ = make_append(path)
    p = _mods(net)[0].dora_scale
    p.grad = torch.zeros_like(p)
    with pytest.raises(RuntimeError, match="gradient"):
        net.save_weights(str(tmp_path / "bad.safetensors"), torch.float16, {})


def test_parent_file_changed_during_run_stops_save(tmp_path):
    path, _ = make_parent(tmp_path)
    net, _ = make_append(path)
    with safe_open(path, framework="pt", device="cpu") as f:
        md = f.metadata()
    sd = load_file(path)
    k = next(k for k in sd if ".experts.0." in k and sd[k].dim() == 2)
    sd[k] = sd[k] + 1
    save_file(sd, path, md)
    out = str(tmp_path / "bad.safetensors")
    with pytest.raises(ValueError, match="changed during the run"):
        net.save_weights(out, torch.float16, {})
    assert not os.path.exists(out)


def test_parent_with_other_layers_is_refused(tmp_path):
    path, _ = make_parent(tmp_path)
    with safe_open(path, framework="pt", device="cpu") as f:
        md = f.metadata()
    sd = load_file(path)
    drop = sorted({k.split(".", 1)[0] for k in sd})[0]
    cut = str(tmp_path / "cut.safetensors")
    save_file({k: v for k, v in sd.items() if not k.startswith(drop + ".")}, cut, md)
    with pytest.raises(ValueError, match="other layers"):
        make_append(cut)


def test_dataset_images_and_sample_prompts_with_parent_triggers_are_refused(tmp_path):
    path, _ = make_parent(tmp_path)
    cfg = routed_lokr.parse_config({"routed_parent": path, "routed_triggers": "@c"})
    subset = types.SimpleNamespace(keep_tokens_separator="|||", caption_separator=",")
    infos = {
        "new": train_util.ImageInfo("new", 1, "@c, 1boy ||| x", False, False, "D:/set/C/new.png"),
        "old": train_util.ImageInfo("old", 1, "@a, 1girl ||| x", False, False, "D:/set/A/old.png"),
    }
    ds = types.SimpleNamespace(image_data=infos, image_to_subset={k: subset for k in infos})
    with pytest.raises(ValueError, match="frozen parent") as exc:
        train_util.resolve_dataset_route_triggers(types.SimpleNamespace(datasets=[ds]), cfg)
    assert "D:/set/A/old.png" in str(exc.value) and "D:/set/C/new.png" not in str(exc.value)
    ok = {"new": train_util.ImageInfo("new", 1, "@c, 1boy ||| x", False, False, "D:/set/C/new.png")}  # fresh: stripped above
    summary = train_util.resolve_dataset_route_triggers(
        types.SimpleNamespace(datasets=[types.SimpleNamespace(image_data=ok, image_to_subset={"new": subset})]), cfg)
    assert summary == {"@a": 0, "@b": 0, "@c": 1}

    routed_lokr.set_active_config(cfg)
    prompts = tmp_path / "sample.txt"
    prompts.write_text("@c, 1boy, smile --n lowres\n1girl, no trigger\n", encoding="utf-8")
    args = argparse.Namespace(sample_prompts=str(prompts), save_model_as="safetensors")
    laf.check_routed_lokr_args(args)
    prompts.write_text("@c, 1boy\n@a, 1girl --n lowres\n", encoding="utf-8")
    with pytest.raises(ValueError, match="parent triggers"):
        laf.check_routed_lokr_args(args)
    with pytest.raises(ValueError, match="safetensors"):
        laf.check_routed_lokr_args(argparse.Namespace(sample_prompts=None, save_model_as="ckpt"))


# ======================================================================================================================
# 6. review fixes (2026-11-30): start-up base check, parent overwrite, full_bf16, extra modules, alpha rule
# ======================================================================================================================


def _parent_with_hash(tmp_path, sha="a" * 64, name="parent.safetensors", **kw):
    net, _ = build(routed_triggers="@a,@b", routed_labels="A,B", **kw)
    perturb_routed_network(net, seed=7)
    path = str(tmp_path / name)
    net.save_weights(path, torch.float16, {"ss_new_sd_model_hash": sha})
    routed_lokr.set_active_config(None)
    return path


def test_base_model_mismatch_is_refused_at_start_and_the_start_hash_backs_up_saves(tmp_path):
    path = _parent_with_hash(tmp_path)
    net, _ = make_append(path)
    with pytest.raises(ValueError, match="another base model"):
        laf.check_routed_parent_base(net, "b" * 64, LOG)
    laf.check_routed_parent_base(net, "a" * 64, LOG)
    assert routed_lokr_append.get_parent(net).run_base_sha256 == "a" * 64
    net.save_weights(str(tmp_path / "ok.safetensors"), torch.float16, {})  # no hash in md: the start hash is used
    routed_lokr_append.get_parent(net).run_base_sha256 = "b" * 64
    with pytest.raises(ValueError, match="another base model"):
        net.save_weights(str(tmp_path / "bad.safetensors"), torch.float16, {})


def test_parent_file_cannot_be_overwritten_or_named_like_this_runs_outputs(tmp_path):
    path, _ = make_parent(tmp_path, name="run-000004.safetensors")
    net, _ = make_append(path)
    with pytest.raises(ValueError, match="overwrite the parent"):
        net.save_weights(path, torch.float16, {})
    cfg = _mods(net)[0].cfg
    routed_lokr.set_active_config(cfg)
    for output_name in ("run", "RUN"):
        with pytest.raises(ValueError, match="saves or removes"):
            laf.check_routed_lokr_args(argparse.Namespace(output_dir=str(tmp_path), output_name=output_name))
    laf.check_routed_lokr_args(argparse.Namespace(output_dir=str(tmp_path), output_name="run_append"))
    laf.check_routed_lokr_args(argparse.Namespace(output_dir=str(tmp_path / "elsewhere"), output_name="run"))


def test_full_bf16_is_refused_and_full_fp16_needs_an_fp16_parent(tmp_path):
    path, _ = make_parent(tmp_path)  # saved fp16
    routed_lokr.set_active_config(routed_lokr.parse_config({"routed_parent": path, "routed_triggers": "@c"}))
    with pytest.raises(ValueError, match="full_bf16"):
        laf.check_routed_lokr_args(argparse.Namespace(full_bf16=True))
    laf.check_routed_lokr_args(argparse.Namespace(full_fp16=True))
    net, _ = build(routed_triggers="@a,@b", routed_labels="A,B")
    perturb_routed_network(net, seed=7)
    p32 = str(tmp_path / "parent32.safetensors")
    net.save_weights(p32, torch.float32, {})
    routed_lokr.set_active_config(routed_lokr.parse_config({"routed_parent": p32, "routed_triggers": "@c"}))
    with pytest.raises(ValueError, match="full_fp16"):
        laf.check_routed_lokr_args(argparse.Namespace(full_fp16=True))


def test_append_refuses_networks_with_other_module_kinds(tmp_path):
    path, _ = make_parent(tmp_path)
    net, _ = make_append(path)
    with pytest.raises(ValueError, match="only add experts"):
        routed_lokr_append.attach(net, _mods(net), LOG, all_loras=[*_mods(net), torch.nn.Linear(1, 1)])


def test_alpha_of_branches_full_in_every_layer_is_not_compared(tmp_path):
    # toy layers: expert_dim 4 makes every expert branch full (stored alpha = 4 whatever was configured)
    path = _parent_with_hash(tmp_path, expert_alpha=2.0)
    cfg = routed_lokr.parse_config({**{k: str(v) for k, v in BASE_NET_KW.items()}, "expert_alpha": "2",
                                    "routed_parent": path, "routed_triggers": "@c"})
    assert cfg.frozen_experts == 2


def test_alpha_of_low_rank_branches_is_read_from_the_parent_tensors(tmp_path):
    path = _parent_with_hash(tmp_path, expert_dim=2, expert_alpha=3.0)
    with safe_open(path, framework="pt", device="cpu") as f:
        assert any(k.endswith(".experts.0.lokr_w2_a") for k in f.keys())  # low-rank in at least one layer
    with pytest.raises(ValueError, match="expert_alpha"):
        routed_lokr.parse_config({"routed_parent": path, "routed_triggers": "@c", "expert_alpha": "5"})
    assert routed_lokr.parse_config({"routed_parent": path, "routed_triggers": "@c", "expert_alpha": "3"}).expert_alpha == 3.0
    inherited = routed_lokr.parse_config({"routed_parent": path, "routed_triggers": "@c"})
    assert inherited.expert_alpha == 3.0 and inherited.expert_dim == 2
    net, model = build(routed_parent=path, routed_triggers="@c", expert_dim=2, expert_alpha=3.0)  # load_into: per-layer alpha
    _train(net, model, 2, steps=1)
    net.save_weights(str(tmp_path / "out.safetensors"), torch.float16, {})
