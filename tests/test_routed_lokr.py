"""CPU unit tests for Routed-LoKr (`algo=routed-lokr`, library/routed_lokr.py & routed_lokr_export.py).

Covers all 7 verification items from `routed_lokr_impl_brief_1126.md`:
1. Step-0 fp32 numerical parity and bf16 bitwise parity across experts, dora modes, and expert algos (`lokr`, `lora`).
2. Unselected experts have `p.grad is None` (strictly None, including DoRA deltas) + CAME parameter-group step isolation
   (inactive groups keep `step` unincremented, empty state, zero weight decay, zero momentum drift).
3. `B=1` vs mixed `B>1` forward output & backward gradient parity + `micro_batch.split_batch` routing split + fp64 DoRA math.
4. `--anima_block_compile` trace integrity (0 graph breaks, eager/compiled parity with full/partial/no GC, hoisted expert cache,
   mixed-batch eager skip, and automatic disable of `anima_ckpt_nograd_merged` / `anima_ckpt_reuse_attn`).
5. Save / load / `routed_lokr_export.py` (`bake-point` & `slider-bundle` + `resolve_era_slider`) round-trip error bounds.
6. Caption trigger parser & dataset resolver: 0/2+ trigger startup errors with file path, `strip_trigger=True/False`,
   `artistname` preservation, post-separator trigger rejection.

Run: CUDA_VISIBLE_DEVICES=-1 venv_t214/Scripts/python.exe -B -m pytest tests/test_routed_lokr.py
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
from torch import nn
from torch.nn import functional as F

import anima_train_network as atn
import routed_lokr_export as rle
from library import anima_block_compile as bc
from library import anima_models, dora_lr, lycoris_args, lycoris_fast, micro_batch, routed_lokr, train_util
from library import lycoris_algo_fixes as laf
from tests.test_lycoris_algo_fixes import PRESET, loss_fn, make_batch, make_model

torch.set_num_threads(4)
torch.backends.mkldnn.enabled = False

LOG = logging.getLogger("test_routed_lokr")

BASE_NET_KW = {
    "shared_factor": 4,
    "shared_full_matrix": True,
    "expert_algo": "lokr",
    "expert_factor": 8,
    "expert_full_matrix": False,
    "expert_dim": 4,
    "expert_alpha": 4.0,
    "dora_wd": True,
    "wd_on_output": True,
    "dora_mode": "per_expert",
}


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


@pytest.fixture
def came_cls(monkeypatch):
    """Real LoraEasyCustomOptimizer.came.CAME pointed at CPU (same fixture pattern as test_anima_ckpt_reuse_review.py)."""
    custom_opt_root = os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..", "..", "custom_scheduler")
    )
    if os.path.isdir(custom_opt_root):
        monkeypatch.syspath_prepend(custom_opt_root)
    from LoraEasyCustomOptimizer.came import CAME

    monkeypatch.setattr(torch.Tensor, "pin_memory", lambda self, *a, **k: self)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a, **k: None)
    return CAME


def rel(a: torch.Tensor, b: torch.Tensor) -> float:
    a64, b64 = a.double(), b.double()
    return float((a64 - b64).abs().max() / b64.abs().max().clamp_min(1e-30))


def make_single_module(out_dim=64, in_dim=64, dtype=torch.float32, base_dtype=None, bias=True, seed=0, **kw):
    raw = {k: str(v) for k, v in {**BASE_NET_KW, **kw}.items()}
    cfg = routed_lokr.parse_config(raw)
    routed_lokr.set_active_config(cfg)
    torch.manual_seed(seed)
    lin = nn.Linear(in_dim, out_dim, bias=bias)
    if base_dtype is not None:
        lin = lin.to(base_dtype)
    for p in lin.parameters():
        p.requires_grad_(False)
    cls = routed_lokr.get_module_class()
    mod = cls("lora_unet_test", lin, 1.0, 10000, 10000)
    mod.apply_to()
    if dtype != torch.float32:
        mod = mod.to(dtype)
        lin = lin.to(dtype)
    return mod, lin


def perturb_routed_network(net, seed=11, scale=0.08):
    """Move zero-initialized shared/expert factors and expert_dora_delta away from 0 so every branch is active."""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, p in net.named_parameters():
            if "expert_dora_delta" in name:
                p.copy_(torch.randn(p.shape, generator=g, dtype=p.dtype) * 0.05)
            elif "dora_scale" in name:
                p.mul_(1.0 + 0.08 * torch.randn(p.shape, generator=g, dtype=p.dtype))
            elif p.is_floating_point():
                p.copy_(torch.randn(p.shape, generator=g, dtype=p.dtype) * scale)


def make_routed_net(model, **kw):
    from lycoris import kohya

    raw = {"algo": "routed-lokr", **{k: str(v) for k, v in {**BASE_NET_KW, **kw}.items()}}
    ckw = laf.prepare_network_kwargs("routed-lokr", raw, LOG)
    net = kohya.create_network(1.0, 10000, 10000, None, [], model, preset=dict(PRESET), **ckw)
    net.apply_to([], model, apply_text_encoder=False, apply_unet=True)
    args = argparse.Namespace(
        network_args=[f"{k}={v}" for k, v in raw.items()],
        network_dim=10000,
        network_alpha=10000,
        network_module="lycoris.kohya",
        lycoris_stock=False,
        mixed_precision="fp16",
    )
    laf.after_network_created(net, args, LOG)
    net.prepare_grad_etc(None, model)
    return net


# ======================================================================================================================
# 1. Step-0 numerical fp32 parity and bitwise bf16 parity with base model
# ======================================================================================================================


@pytest.mark.parametrize("expert_algo", ["lokr", "lora"])
@pytest.mark.parametrize("dora_mode", ["per_expert", "shared", "none"])
def test_step0_output_matches_base_across_experts_and_modes(expert_algo, dora_mode):
    dora_wd = dora_mode != "none"
    dm = "per_expert" if dora_mode == "none" else dora_mode
    mod, lin = make_single_module(
        out_dim=64,
        in_dim=64,
        expert_algo=expert_algo,
        expert_dim=4,
        expert_alpha=4.0,
        dora_wd=dora_wd,
        dora_mode=dm,
    )
    w0 = lin.weight.detach().clone()
    b0 = lin.bias.detach().clone()
    x = torch.randn(2, 7, 64)
    y_base = F.linear(x, w0, b0)

    # Check every routed expert 0..3 and shared-only (-1) at step 0
    for e in (-1, 0, 1, 2, 3):
        laf._ROUTED_EXPERT_IDS[0] = (e,)
        y = lin(x)
        if not dora_wd:
            assert torch.equal(y, y_base), f"non-DoRA step 0 must be bit-identical for expert {e}"
        else:
            # The eps term allows a small fp32 difference; bf16 bitwise parity is checked separately below.
            assert torch.allclose(y, y_base, rtol=1e-6, atol=1e-6), f"DoRA step 0 mismatch for expert {e}"

    # Under bf16 autocast on bf16 base weights (production setup), step 0 is bit-for-bit identical to base
    mod_bf, lin_bf = make_single_module(
        out_dim=64,
        in_dim=64,
        base_dtype=torch.bfloat16,
        expert_algo=expert_algo,
        expert_dim=4,
        expert_alpha=4.0,
        dora_wd=dora_wd,
        dora_mode=dm,
    )
    x_bf = x.bfloat16()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        y_base_bf = F.linear(x_bf, lin_bf.weight.detach(), lin_bf.bias.detach())
        for e in (0, 1, 2, 3):
            laf._ROUTED_EXPERT_IDS[0] = (e,)
            assert torch.equal(lin_bf(x_bf), y_base_bf)

    # Multiplier 0.0 is always bit-for-bit base even after weights move
    perturb_routed_network(mod)
    mod.multiplier = 0.0
    laf._ROUTED_EXPERT_IDS[0] = (2,)
    assert torch.equal(lin(x), y_base)


def test_step0_network_level_matches_base_model():
    base_model = make_model(seed=42)
    batch = make_batch(7, B=2)
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
        y_base, _ = base_model(batch["x"], batch["c"])

    model = make_model(seed=42)
    net = make_routed_net(model)
    for e in (0, 1, 2, 3):
        laf.set_route_experts(net, [e, e])
        with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
            y_routed, _ = model(batch["x"], batch["c"])
        assert torch.equal(y_routed, y_base)
    laf.clear_route_experts(net)


# ======================================================================================================================
# 2. Unselected experts `grad is None` + CAME parameter-group step isolation + DoRA WD=0
# ======================================================================================================================


@pytest.mark.parametrize("tensor_lr", [False, True])
@pytest.mark.parametrize("net_kw, expert_dora_lr", [({}, 3e-6), ({"shared_lr": 4e-6, "expert_lr": 1e-6}, 1.5e-6)])
def test_dora_lr_override_preserves_routed_expert_ratio(net_kw, expert_dora_lr, tensor_lr, caplog):
    net = make_routed_net(make_model(), **net_kw)
    groups, descs = net.prepare_optimizer_params(text_encoder_lr=None, unet_lr=2e-6, learning_rate=2e-6)
    for group in groups:
        group["lr"] = torch.tensor(float(group["lr"]), dtype=torch.float64) if tensor_lr else float(group["lr"])
    original_lrs = {group["name"]: float(group["lr"]) for group in groups}
    caplog.clear()
    with caplog.at_level(logging.INFO, logger="library.dora_lr"):
        split, _ = dora_lr.split_dora_param_groups(
            net, groups, descs, lr_dora=6e-6, default_lr=2e-6, weight_decay=0.0, decay_keys=("weight_decay",)
        )
    by_name = {group["name"]: group for group in split}
    assert float(by_name["unet_shared_dora"]["lr"]) == pytest.approx(6e-6)
    for expert in range(4):
        group = by_name[f"unet_expert_{expert}_dora"]
        assert float(group["lr"]) == pytest.approx(expert_dora_lr)
        assert group["weight_decay"] == 0
        assert isinstance(group["lr"], torch.Tensor) == tensor_lr
        if tensor_lr:
            assert group["lr"].dtype == torch.float64 and group["lr"].device.type == "cpu"
        assert group["name"] in caplog.text
    for name, rate in original_lrs.items():
        if not name.endswith("_dora"):
            assert float(by_name[name]["lr"]) == rate


@pytest.mark.parametrize("group_shapes", [False, True])
@pytest.mark.parametrize("bias_correction", [False, True])
def test_unselected_experts_grad_none_and_came_group_step_isolation(came_cls, bias_correction, group_shapes):
    # Even with group_shapes=True, CPU parameters take CAME's per-parameter path: _grouped_eligible requires
    # p.is_cuda and no staging. This test does not exercise the grouped CUDA update kernel.
    model = make_model(seed=0)
    net = make_routed_net(model, expert_dim=2, expert_alpha=2.0)
    perturb_routed_network(net, seed=5)

    # Prepare groups via network.prepare_optimizer_params + dora_lr.split_dora_param_groups (exact trainer pipeline)
    groups, descs = net.prepare_optimizer_params(text_encoder_lr=None, unet_lr=2e-6, learning_rate=2e-6)
    args_dora = argparse.Namespace(learning_rate_DoRA=None, weight_decay_DoRA=0.0)
    groups, descs = dora_lr.split_dora_param_groups(
        net,
        groups,
        descs,
        dora_lr.dora_learning_rate(args_dora),
        default_lr=2e-6,
        weight_decay=dora_lr.dora_weight_decay(args_dora),
        decay_keys=("weight_decay",),
    )

    group_by_name = {g["name"]: g for g in groups}
    expected_names = {
        "unet_shared",
        "unet_shared_dora",
        *(f"unet_expert_{e}" for e in range(4)),
        *(f"unet_expert_{e}_dora" for e in range(4)),
    }
    assert set(group_by_name.keys()) == expected_names
    assert float(group_by_name["unet_shared"]["lr"]) == pytest.approx(2e-6)
    assert float(group_by_name["unet_shared_dora"]["lr"]) == pytest.approx(2e-6)
    assert float(group_by_name["unet_shared_dora"]["weight_decay"]) == 0.0
    for e in range(4):
        assert float(group_by_name[f"unet_expert_{e}"]["lr"]) == pytest.approx(1e-6)
        assert float(group_by_name[f"unet_expert_{e}_dora"]["lr"]) == pytest.approx(1e-6)
        assert float(group_by_name[f"unet_expert_{e}_dora"]["weight_decay"]) == 0.0

    # Use noticeable LR & WD so any unintended parameter drift or weight decay is immediately visible
    for g in groups:
        g["lr"] = 2e-3 if "shared" in g["name"] else 1e-3
    opt = came_cls(
        groups,
        lr=2e-3,
        state_storage_device="cpu",
        state_storage_dtype="float32",
        weight_decay=0.1,
        weight_decouple=True,
        fixed_decay=False,
        update_strategy="cautious",
        clip_threshold=1.0,
        eps1=1e-30,
        eps2=1e-16,
        betas=(0.9, 0.999, 0.9999),
        bias_correction=bias_correction,
        group_shapes=group_shapes,
    )

    snap0 = {n: p.detach().clone() for n, p in net.named_parameters()}

    # --- Optimizer step 1: accumulate two B=1 micro-steps touching ONLY expert 0 and expert 2 (experts 1, 3 untouched) ---
    opt.zero_grad(set_to_none=True)
    for micro_seed, ex_id in ((101, 0), (102, 2)):
        b = make_batch(micro_seed, B=1)
        laf.set_route_experts(net, [ex_id])
        (loss_fn(model, b) * 0.5).backward()
        laf.clear_route_experts(net)

    for m in laf._routed_lokr_modules(net):
        # Active: shared, dora_scale, experts 0 & 2, expert_dora_delta 0 & 2
        assert all(p.grad is not None for p in m.shared.parameters())
        assert m.dora_scale.grad is not None
        for active_e in (0, 2):
            assert all(p.grad is not None for p in m.experts[active_e].parameters())
            assert m.expert_dora_delta[active_e].grad is not None
        # Inactive: experts 1 & 3 and their DoRA deltas MUST have `grad is None` (not 0 tensors)
        for idle_e in (1, 3):
            assert all(p.grad is None for p in m.experts[idle_e].parameters())
            assert m.expert_dora_delta[idle_e].grad is None

    opt.step()

    # Step counters & CAME states: shared and experts 0, 2 are at step 1; experts 1, 3 stay unstepped with empty state!
    assert group_by_name["unet_shared"]["step"] == 1
    assert group_by_name["unet_shared_dora"]["step"] == 1
    for active_e in (0, 2):
        assert group_by_name[f"unet_expert_{active_e}"]["step"] == 1
        assert group_by_name[f"unet_expert_{active_e}_dora"]["step"] == 1
        assert all(len(opt.state[p]) > 0 for p in group_by_name[f"unet_expert_{active_e}"]["params"])
    for idle_e in (1, 3):
        assert "step" not in group_by_name[f"unet_expert_{idle_e}"]
        assert "step" not in group_by_name[f"unet_expert_{idle_e}_dora"]
        assert all(len(opt.state[p]) == 0 for p in group_by_name[f"unet_expert_{idle_e}"]["params"])
        assert all(len(opt.state[p]) == 0 for p in group_by_name[f"unet_expert_{idle_e}_dora"]["params"])

    # Parameter values: experts 1 & 3 are bit-identical to snap0; shared and experts 0 & 2 moved
    for n, p in net.named_parameters():
        if ".experts.1." in n or ".experts.3." in n or n.endswith(("expert_dora_delta.1", "expert_dora_delta.3")):
            assert torch.equal(p, snap0[n]), f"inactive parameter {n} moved!"
        else:
            assert not torch.equal(p, snap0[n]), f"active parameter {n} did not move!"

    snap1 = {n: p.detach().clone() for n, p in net.named_parameters()}
    state1_ex0 = {
        id(p): {k: v.clone() for k, v in opt.state[p].items() if torch.is_tensor(v)}
        for p in group_by_name["unet_expert_0"]["params"]
    }

    # --- Optimizer step 2: route ONLY expert 1 -> expert 1's first step is `step == 1`, expert 0 stays at `step == 1`! ---
    opt.zero_grad(set_to_none=True)
    laf.set_route_experts(net, [1])
    loss_fn(model, make_batch(103, B=1)).backward()
    laf.clear_route_experts(net)
    opt.step()

    assert group_by_name["unet_shared"]["step"] == 2
    assert group_by_name["unet_expert_1"]["step"] == 1
    assert group_by_name["unet_expert_1_dora"]["step"] == 1
    assert group_by_name["unet_expert_0"]["step"] == 1
    assert group_by_name["unet_expert_2"]["step"] == 1
    assert "step" not in group_by_name["unet_expert_3"]

    # Expert 0's weights AND CAME moments stayed completely frozen during step 2 (no momentum/WD drift!)
    for p in group_by_name["unet_expert_0"]["params"]:
        for k, prev_buf in state1_ex0[id(p)].items():
            assert torch.equal(opt.state[p][k], prev_buf)
    for n, p in net.named_parameters():
        if ".experts.0." in n or ".experts.2." in n or ".experts.3." in n:
            assert torch.equal(p, snap1[n]), f"{n} drifted when unselected on step 2!"


# ======================================================================================================================
# 3. B=1 vs mixed B>1 parity + fp64 DoRA reference math + micro_batch.split_batch
# ======================================================================================================================


@pytest.mark.parametrize("expert_algo", ["lokr", "lora"])
@pytest.mark.parametrize("dora_wd", [True, False])
def test_fp64_forward_and_grads_match_explicit_dora_formula(expert_algo, dora_wd):
    mod, lin = make_single_module(
        out_dim=32,
        in_dim=24,
        dtype=torch.float64,
        bias=True,
        expert_algo=expert_algo,
        expert_dim=3,
        expert_alpha=4.5,
        dora_wd=dora_wd,
    )
    perturb_routed_network(mod, seed=9)
    W0 = lin.weight.detach().double()
    b0 = lin.bias.detach().double()
    x = torch.randn(3, 5, 24, dtype=torch.float64, requires_grad=True)
    x_ref = x.detach().clone().requires_grad_(True)
    mu = 0.75
    mod.multiplier = mu
    e = 2
    laf._ROUTED_EXPERT_IDS[0] = (e,)
    y = lin(x)

    # Explicit dense fp64 reference: V_e = W0 + dW_S + dW_e, m_e = m_S + dm_e
    w1s = mod.shared.lokr_w1.detach().clone().requires_grad_(True)
    w2s = mod.shared.lokr_w2.detach().clone().requires_grad_(True)
    dW_s = torch.kron(w1s, w2s) * mod.shared.scale
    ex = mod.experts[e]
    if expert_algo == "lokr":
        w1e = ex.lokr_w1.detach().clone().requires_grad_(True)
        if ex.use_w2:
            w2e = ex.lokr_w2.detach().clone().requires_grad_(True)
            dW_e = torch.kron(w1e, w2e) * ex.scale
            ex_leaves = [(ex.lokr_w1, w1e), (ex.lokr_w2, w2e)]
        else:
            w2ae = ex.lokr_w2_a.detach().clone().requires_grad_(True)
            w2be = ex.lokr_w2_b.detach().clone().requires_grad_(True)
            dW_e = torch.kron(w1e, w2ae @ w2be) * ex.scale
            ex_leaves = [(ex.lokr_w1, w1e), (ex.lokr_w2_a, w2ae), (ex.lokr_w2_b, w2be)]
    else:
        upe = ex.lora_up.weight.detach().clone().requires_grad_(True)
        downe = ex.lora_down.weight.detach().clone().requires_grad_(True)
        dW_e = (upe @ downe) * ex.scale
        ex_leaves = [(ex.lora_up.weight, upe), (ex.lora_down.weight, downe)]

    V = W0 + dW_s + dW_e
    if dora_wd:
        m_s = mod.dora_scale.detach().clone().requires_grad_(True)
        dm_e = mod.expert_dora_delta[e].detach().clone().requires_grad_(True)
        D = V * ((m_s + dm_e) / (torch.linalg.vector_norm(V, dim=1, keepdim=True) + torch.finfo(torch.float32).eps))
    else:
        m_s = dm_e = None
        D = V
    W_eff = W0 + mu * (D - W0)
    y_ref = F.linear(x_ref, W_eff, b0)

    assert rel(y, y_ref) < 1e-12
    R = torch.randn_like(y)
    (y * R).sum().backward()
    (y_ref * R).sum().backward()

    assert rel(x.grad, x_ref.grad) < 1e-12
    assert rel(mod.shared.lokr_w1.grad, w1s.grad) < 1e-10
    assert rel(mod.shared.lokr_w2.grad, w2s.grad) < 1e-10
    for mod_p, ref_p in ex_leaves:
        assert rel(mod_p.grad, ref_p.grad) < 1e-10
    if dora_wd:
        assert rel(mod.dora_scale.grad, m_s.grad) < 1e-10
        assert rel(mod.expert_dora_delta[e].grad, dm_e.grad) < 1e-10


@pytest.mark.parametrize("expert_algo", ["lokr", "lora"])
@pytest.mark.parametrize("route_seq", [[2, 0, 2, 1], [0, 0, 1, 1], [1, -1, 0, 1]])
def test_mixed_batch_matches_single_sample_outputs_and_grads(expert_algo, route_seq):
    mod, lin = make_single_module(
        out_dim=48,
        in_dim=32,
        expert_algo=expert_algo,
        expert_dim=3,
        expert_alpha=3.0,
    )
    perturb_routed_network(mod, seed=21)
    B = len(route_seq)
    x = torch.randn(B, 1, 4, 32, requires_grad=True)
    target = torch.randn(B, 1, 4, lin.out_features, dtype=x.dtype, device=x.device)

    # Mixed B>1 forward + backward
    mod.zero_grad(set_to_none=True)
    laf._ROUTED_EXPERT_IDS[0] = tuple(route_seq)
    y_mixed = lin(x)
    F.mse_loss(y_mixed, target).backward()
    grads_mixed = {n: p.grad.clone() for n, p in mod.named_parameters() if p.grad is not None}
    x_grad_mixed = x.grad.clone()

    # Unselected expert 3 was absent from every `route_seq` above -> grad is strictly None
    assert all(p.grad is None for p in mod.experts[3].parameters())
    assert mod.expert_dora_delta[3].grad is None

    # Compare against B=1 per-sample calls
    mod.zero_grad(set_to_none=True)
    rows_single = []
    x_grads_single = []
    for b, e_id in enumerate(route_seq):
        xb = x[b : b + 1].detach().clone().requires_grad_(True)
        laf._ROUTED_EXPERT_IDS[0] = (e_id,)
        yb = lin(xb)
        rows_single.append(yb.detach())
        (F.mse_loss(yb, target[b : b + 1]) / B).backward()
        x_grads_single.append(xb.grad)
    y_single = torch.cat(rows_single, dim=0)
    x_grad_single = torch.cat(x_grads_single, dim=0)
    grads_single = {n: p.grad.clone() for n, p in mod.named_parameters() if p.grad is not None}

    assert torch.allclose(y_mixed, y_single, rtol=0, atol=1e-6)
    assert torch.allclose(x_grad_mixed, x_grad_single, rtol=1e-5, atol=1e-6)
    assert grads_mixed.keys() == grads_single.keys()
    for k in grads_mixed:
        assert torch.allclose(grads_mixed[k], grads_single[k], rtol=1e-5, atol=1e-6), k

    # Mismatched batch size raises bilingual RuntimeError
    laf._ROUTED_EXPERT_IDS[0] = (0, 1, 2)
    with pytest.raises(RuntimeError, match="전문가 인덱스"):
        lin(x)


def test_micro_batch_split_preserves_route_expert_ids():
    batch = {
        "latents": torch.randn(4, 16, 8, 8),
        "captions": ["a", "b", "c", "d"],
        "route_expert_ids": torch.tensor([3, 0, 2, 1], dtype=torch.long),
    }
    chunks = micro_batch.split_batch(batch, [2, 2])
    assert torch.equal(chunks[0]["route_expert_ids"], torch.tensor([3, 0]))
    assert torch.equal(chunks[1]["route_expert_ids"], torch.tensor([2, 1]))
    sliced = micro_batch.slice_batch(batch, 1, 3, copy=True)
    assert torch.equal(sliced["route_expert_ids"], torch.tensor([0, 2]))


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_low_precision_cast_preserves_dora_master_values(dtype):
    mod, _ = make_single_module()
    perturb_routed_network(mod)
    magnitudes = [mod.dora_scale, *mod.expert_dora_delta]
    before = [p.detach().clone() for p in magnitudes]
    mod.to(dtype)
    assert mod.shared.lokr_w1.dtype == dtype
    for p, expected in zip([mod.dora_scale, *mod.expert_dora_delta], before):
        assert p.dtype == torch.float32
        assert torch.equal(p, expected)


def test_homogeneous_route_still_validates_batch_length():
    _, lin = make_single_module()
    laf._ROUTED_EXPERT_IDS[0] = (1, 1, 1)
    with pytest.raises(RuntimeError, match="전문가 인덱스"):
        lin(torch.randn(2, 4, 64))


@pytest.mark.parametrize("expert_algo", ["lokr", "lora"])
def test_native_state_reload_restores_branch_alpha_scale(expert_algo):
    src, _ = make_single_module(expert_algo=expert_algo, expert_dim=2, expert_alpha=3)
    perturb_routed_network(src)
    dst, _ = make_single_module(expert_algo=expert_algo, expert_dim=2, expert_alpha=2)
    dst.load_state_dict(src.state_dict())
    assert torch.equal(dst.experts[0].delta_weight(), src.experts[0].delta_weight())


def test_native_load_rejects_different_trigger_order_before_copy(tmp_path):
    net = make_routed_net(make_model())
    perturb_routed_network(net)
    path = str(tmp_path / "routed.safetensors")
    net.save_weights(path, torch.float32, {})
    other = make_routed_net(make_model(), routed_triggers="era_b,era_a,era_c,doodle")
    before = {k: v.clone() for k, v in other.state_dict().items()}
    with pytest.raises(ValueError, match="triggers"):
        other.load_weights(path)
    assert all(torch.equal(v, before[k]) for k, v in other.state_dict().items())


# ======================================================================================================================
# 4. `--anima_block_compile` trace integrity & ckpt_reuse guard
# ======================================================================================================================


TOY_ANIMA = dict(
    max_img_h=32,
    max_img_w=32,
    max_frames=1,
    in_channels=16,
    out_channels=16,
    patch_spatial=2,
    patch_temporal=1,
    model_channels=64,
    num_blocks=2,
    num_heads=2,
    mlp_ratio=4.0,
    crossattn_emb_channels=32,
    use_adaln_lora=True,
    adaln_lora_dim=16,
    use_llm_adapter=False,
    attn_mode="torch",
    pos_emb_cls="rope3d",
)


def _build_toy_anima_routed(expert_algo="lokr", block_compile=True, seed=0):
    import lycoris.kohya as kohya

    torch.manual_seed(seed)
    unet = anima_models.Anima(**TOY_ANIMA).to(torch.bfloat16)
    unet.requires_grad_(False)
    unet.train()
    net_args = [
        "algo=routed-lokr",
        "preset=anima-exp",
        "shared_factor=4",
        "shared_full_matrix=True",
        f"expert_algo={expert_algo}",
        "expert_factor=8",
        "expert_full_matrix=False",
        "expert_dim=2",
        "expert_alpha=2",
        "dora_wd=True",
        "wd_on_output=True",
    ]
    args = argparse.Namespace(
        network_args=net_args,
        network_dim=10000,
        network_alpha=10000,
        network_module="lycoris.kohya",
        network_dropout=None,
        lycoris_stock=False,
    )
    net_kw = lycoris_args.fix_lycoris_bool_kwargs(
        args.network_module, dict(item.split("=", 1) for item in net_args)
    )
    ckw = laf.prepare_network_kwargs("routed-lokr", dict(net_kw), LOG)
    ckw.setdefault("dropout", 0.0)
    laf.set_block_compile(block_compile)
    network = kohya.create_network(1.0, 10000, 10000, None, None, unet, neuron_dropout=None, **ckw)
    network.apply_to(None, unet, False, True)
    laf.after_network_created(network, args, LOG)
    network.requires_grad_(True)
    network.train()
    perturb_routed_network(network, seed=seed + 3, scale=0.05)
    return unet, network


def _toy_anima_inputs(batch=1, h=8, w=8, seed=1):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(batch, 16, 1, h, w, generator=g).to(torch.bfloat16)
    t = torch.rand(batch, generator=g).to(torch.bfloat16)
    ctx = torch.randn(batch, 8, TOY_ANIMA["crossattn_emb_channels"], generator=g).to(torch.bfloat16)
    pad = torch.zeros(batch, 1, h, w, dtype=torch.bfloat16)
    return x, t, ctx, pad


@pytest.mark.parametrize("expert_algo", ["lokr", "lora"])
@pytest.mark.parametrize("skip_blocks", [0, 1, 2])
def test_anima_block_compile_zero_breaks_and_eager_parity(expert_algo, skip_blocks):
    # 1) Zero graph breaks check on Block._forward via torch._dynamo.explain
    unet_exp, net_exp = _build_toy_anima_routed(expert_algo=expert_algo, block_compile=True, seed=0)
    laf.prime_module_caches(net_exp)
    laf.set_route_experts(net_exp, [1])
    x, t, ctx, pad = _toy_anima_inputs(batch=1, seed=2)
    b0 = unet_exp.blocks[0]
    emb = torch.randn(1, 1, 64, dtype=torch.bfloat16)
    adaln_lora = torch.randn(1, 1, 192, dtype=torch.bfloat16)
    rope = (torch.ones(16, 1, 1, 32), torch.zeros(16, 1, 1, 32))
    explanation = torch._dynamo.explain(b0._forward)(
        torch.randn(1, 1, 16, 1, 64, dtype=torch.bfloat16), emb, ctx, None, False, rope, adaln_lora
    )
    assert explanation.graph_break_count == 0, f"unexpected graph breaks: {explanation}"
    assert explanation.graph_count == 1
    laf.clear_route_experts(net_exp)

    # 2) Full 2-Block DiT eager vs compiled forward+backward parity. Check default full GC,
    # one tail block skipped, and all blocks skipped while routing changes between forwards.
    unet_e, net_e = _build_toy_anima_routed(expert_algo=expert_algo, block_compile=False, seed=4)
    unet_c, net_c = _build_toy_anima_routed(expert_algo=expert_algo, block_compile=True, seed=4)
    unet_e.enable_gradient_checkpointing(skip_blocks=skip_blocks)
    unet_c.enable_gradient_checkpointing(skip_blocks=skip_blocks)
    expected_gc = [True] * (2 - skip_blocks) + [False] * skip_blocks
    assert [block.gradient_checkpointing for block in unet_e.blocks] == expected_gc
    assert [block.gradient_checkpointing for block in unet_c.blocks] == expected_gc

    bands = bc.plan_bands([16, 36], "union")
    laf.prime_module_caches(net_c)
    state = bc.compile_blocks(
        unet_c,
        bands=bands,
        backend="aot_eager",
        dynamic="union",
        soft_marks=True,
        skip_call=laf.mixed_block_compile_chunk,
        isolate_cache=False,
    )

    for step_idx, ex_id in enumerate((0, 2, 0)):
        xs, ts, ctxs, pads = _toy_anima_inputs(batch=1, seed=20 + step_idx)
        # Eager
        net_e.zero_grad(set_to_none=True)
        laf.set_route_experts(net_e, [ex_id])
        xe = xs.detach().clone().requires_grad_(True)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            ye = unet_e(xe, ts, ctxs, padding_mask=pads)
        ye.float().square().mean().backward()
        laf.clear_route_experts(net_e)

        # Compiled
        net_c.zero_grad(set_to_none=True)
        laf.set_route_experts(net_c, [ex_id])
        xc = xs.detach().clone().requires_grad_(True)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            yc = unet_c(xc, ts, ctxs, padding_mask=pads)
        yc.float().square().mean().backward()
        laf.clear_route_experts(net_c)

        assert torch.allclose(yc.float(), ye.float(), rtol=1e-3, atol=1e-3)
        for (ne, pe), (nc, pc) in zip(net_e.named_parameters(), net_c.named_parameters()):
            assert ne == nc
            assert (pe.grad is None) == (pc.grad is None), ne
            if pe.grad is not None:
                assert torch.allclose(pc.grad.float(), pe.grad.float(), rtol=2e-2, atol=2e-3), ne

    assert state.compiled_calls > 0 and state.eager_calls == 0

    # Mixed B>1 chunk automatically bypasses compiled graph into eager via `mixed_block_compile_chunk`
    xm, tm, ctxm, padm = _toy_anima_inputs(batch=2, seed=99)
    laf.set_route_experts(net_c, [0, 3])
    assert laf.mixed_route_chunk() and laf.mixed_block_compile_chunk()
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
        _ = unet_c(xm, tm, ctxm, padding_mask=padm)
    laf.clear_route_experts(net_c)
    assert state.eager_calls > 0


def test_ckpt_nograd_merged_and_reuse_attn_forced_off_for_routed_lokr():
    args = argparse.Namespace(
        network_module="lycoris.kohya",
        network_args=["algo=routed-lokr", "preset=anima-exp"],
        anima_ckpt_nograd_merged=True,
        anima_ckpt_reuse_attn=True,
        gradient_checkpointing=True,
        attn_mode="torch",  # would normally fail validate_ckpt_reuse_args if reuse stayed True!
    )
    anima_models.CKPT_NOGRAD_MERGED = True
    anima_models.CKPT_REUSE_ATTN = True
    atn.validate_ckpt_reuse_args(args)
    assert args.anima_ckpt_nograd_merged is False
    assert args.anima_ckpt_reuse_attn is False
    assert anima_models.CKPT_NOGRAD_MERGED is False
    assert anima_models.CKPT_REUSE_ATTN is False


# ======================================================================================================================
# 5. Save / load / `routed_lokr_export.py` (`bake-point` & `slider-bundle`) round-trip error
# ======================================================================================================================


def _save_toy_base_safetensors(model: nn.Module, path: str) -> str:
    sd = {f"net.{k}": v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
    save_file(sd, path)
    return path


@pytest.mark.parametrize("expert_algo", ["lokr", "lora"])
@pytest.mark.parametrize("save_dtype", [torch.float32, torch.float16])
def test_save_load_and_export_round_trip(tmp_path, expert_algo, save_dtype):
    model = make_model(seed=3, dtype=torch.float32)
    base_path = _save_toy_base_safetensors(model, str(tmp_path / "base.safetensors"))
    base_sha = rle.sha256_file(base_path)

    net = make_routed_net(model, expert_algo=expert_algo, expert_dim=3, expert_alpha=3.0)
    perturb_routed_network(net, seed=17, scale=0.12)

    native_path = str(tmp_path / f"routed_{expert_algo}.safetensors")
    net.save_weights(native_path, save_dtype, {"ss_new_sd_model_hash": base_sha, "ss_base_model_version": "anima"})

    with safe_open(native_path, framework="pt", device="cpu") as h:
        md = h.metadata()
        keys = set(h.keys())
        assert md["ss_lycoris_algo"] == "routed-lokr"
        assert md["ss_saved_format"] == "routed-lokr-native"
        assert md["ss_lycoris_algo_fixes"] == "1"
        rcfg = json.loads(md["ss_routed_lokr"])
        assert rcfg["triggers"] == ["era_a", "era_b", "era_c", "doodle"]
        assert [k["label"] for k in rcfg["knots"]] == ["~2021-09", "2021-10~2025-04", "2025-05~", "sketch"]
        assert rcfg["expert"]["algo"] == expert_algo
        assert rcfg["base_sha256"] == base_sha

        p0 = "lora_unet_blocks_0_mlp1"
        assert f"{p0}.shared.lokr_w1" in keys and f"{p0}.shared.lokr_w2" in keys and f"{p0}.shared.alpha" in keys
        assert f"{p0}.dora_scale" in keys and f"{p0}.expert_dora_delta" in keys
        assert h.get_tensor(f"{p0}.dora_scale").dtype == torch.float32
        assert h.get_tensor(f"{p0}.expert_dora_delta").dtype == torch.float32
        assert tuple(h.get_tensor(f"{p0}.expert_dora_delta").shape) == (4, 64, 1)
        if expert_algo == "lokr":
            assert f"{p0}.experts.0.lokr_w1" in keys and f"{p0}.experts.0.lokr_w2_a" in keys
            assert f"{p0}.experts.0.lokr_w2_b" in keys and f"{p0}.experts.0.alpha" in keys
        else:
            assert f"{p0}.experts.0.lora_up.weight" in keys and f"{p0}.experts.0.lora_down.weight" in keys
            assert f"{p0}.experts.0.alpha" in keys

    # Reload into a second network and verify forward parity on all 4 experts
    model2 = make_model(seed=3, dtype=torch.float32)
    net2 = make_routed_net(model2, expert_algo=expert_algo, expert_dim=3, expert_alpha=3.0)
    load_info = net2.load_weights(native_path)
    assert not load_info.get("missing keys") and not load_info.get("unexpected keys")

    batch = make_batch(31, B=1)
    x_f = batch["x"].float()
    c_f = batch["c"].float()
    tol = 1e-6 if save_dtype == torch.float32 else 2e-3
    for e in range(4):
        laf.set_route_experts(net, [e])
        laf.set_route_experts(net2, [e])
        with torch.no_grad():
            y1, _ = model(x_f, c_f)
            y2, _ = model2(x_f, c_f)
        assert rel(y2, y1) < tol
    laf.clear_route_experts(net)
    laf.clear_route_experts(net2)

    # --- Export 1: `bake-point` at knot pos=2.0 (expert 1) and fractional pos=2.35 (0.65 * ex1 + 0.35 * ex2) ---
    prec_str = "float" if save_dtype == torch.float32 else "fp16"
    bake_knot = str(tmp_path / "baked_p2.safetensors")
    rep_knot = rle.main(
        [
            "--mode", "bake-point",
            "--lora", native_path,
            "--base", base_path,
            "--out", bake_knot,
            "--pos", "2.0",
            "--rank", "64",  # full rank on ToyBlock (dims <= 64)
            "--save_precision", prec_str,
        ]
    )
    assert rep_knot["mean_energy"] > 0.999999
    baked_sd = load_file(bake_knot)
    for m in laf._routed_lokr_modules(net2):
        w_expected = m.effective_weight_for_expert(1, multiplier=1.0, compute_dtype=torch.float32)
        w0 = m.org_module[0].weight.detach().float()
        up = baked_sd[f"{m.lora_name}.lora_up.weight"].float()
        down = baked_sd[f"{m.lora_name}.lora_down.weight"].float()
        alpha = float(baked_sd[f"{m.lora_name}.alpha"].item())
        w_baked = w0 + (up @ down) * (alpha / down.shape[0])
        assert rel(w_baked, w_expected) < (2e-6 if save_dtype == torch.float32 else 2e-3)

    # Fractional bake-point pos=2.35 + lossless diff format check
    bake_frac_lora = str(tmp_path / "baked_p235_lora.safetensors")
    bake_frac_diff = str(tmp_path / "baked_p235_diff.safetensors")
    rle.main(["--mode", "bake-point", "--lora", native_path, "--base", base_path, "--out", bake_frac_lora,
              "--pos", "2.35", "--rank", "64", "--save_precision", "float"])
    rle.main(["--mode", "bake-point", "--lora", native_path, "--base", base_path, "--out", bake_frac_diff,
              "--pos", "2.35", "--format", "diff", "--save_precision", "float"])
    sd_l = load_file(bake_frac_lora)
    sd_d = load_file(bake_frac_diff)

    def branch_reference(branch):
        # Independent dense fp64 construction from stored factors/alpha; no exporter or delta_weight helpers.
        sd = {key: value.detach().double() for key, value in branch.state_dict().items()}
        if "lora_up.weight" in sd:
            down = sd["lora_down.weight"]
            return (sd["lora_up.weight"] @ down) * (float(sd["alpha"]) / down.shape[0])
        w1 = sd["lokr_w1"] if "lokr_w1" in sd else sd["lokr_w1_a"] @ sd["lokr_w1_b"]
        w2 = sd["lokr_w2"] if "lokr_w2" in sd else sd["lokr_w2_a"] @ sd["lokr_w2_b"]
        rank = (sd["lokr_w2_b"].shape[0] if "lokr_w2_b" in sd else
                sd["lokr_w1_b"].shape[0] if "lokr_w1_b" in sd else None)
        scale = float(sd["alpha"]) / rank if rank is not None else 1.0
        return torch.kron(w1, w2) * scale

    for m in laf._routed_lokr_modules(net2):
        dw_lora = sd_l[f"{m.lora_name}.lora_up.weight"].float() @ sd_l[f"{m.lora_name}.lora_down.weight"].float()
        dw_diff = sd_d[f"{m.lora_name}.diff"].float()
        assert rel(dw_lora, dw_diff) < 2e-6
        # Spec v2 3.4: p=2.35 means expert 1 at 0.65 and expert 2 at 0.35. Interpolate V and m BEFORE normalising.
        w0 = m.org_module[0].weight.detach().double()
        direction = (w0 + branch_reference(m.shared)
                     + 0.65 * branch_reference(m.experts[1]) + 0.35 * branch_reference(m.experts[2]))
        magnitude = (m.dora_scale.detach().double() + 0.65 * m.expert_dora_delta[1].detach().double()
                     + 0.35 * m.expert_dora_delta[2].detach().double())
        expected = direction * (magnitude / (direction.norm(dim=1, keepdim=True) + torch.finfo(torch.float32).eps)) - w0
        assert rel(dw_diff, expected) < 2e-6
        assert rel(dw_lora, expected) < 3e-6

    sketch_path = str(tmp_path / "sketch.safetensors")
    rle.main(["--mode", "bake-point", "--lora", native_path, "--base", base_path, "--out", sketch_path,
              "--expert", "3", "--format", "diff", "--save_precision", "float"])
    sketch_sd = load_file(sketch_path)
    for m in laf._routed_lokr_modules(net2):
        expected = m.effective_weight_for_expert(3) - m.org_module[0].weight.detach().float()
        assert torch.allclose(sketch_sd[f"{m.lora_name}.diff"], expected, rtol=2e-6, atol=1e-7)
    with pytest.raises(ValueError, match="range"):
        rle.export_bake_point(native_path, base_path, str(tmp_path / "invalid_era.safetensors"), pos=3.5)

    # --- Export 2: `slider-bundle` + `resolve_era_slider` ---
    bundle_path = str(tmp_path / "artist.slider.safetensors")
    comp_dir = str(tmp_path / "unpacked")
    report_json = str(tmp_path / "bundle_report.json")
    rle.main(
        [
            "--mode", "slider-bundle",
            "--lora", native_path,
            "--base", base_path,
            "--out", bundle_path,
            "--anchor_knot", "3",
            "--ranks", "64,64",
            "--save_precision", prec_str,
            "--export_components_dir", comp_dir,
            "--report", report_json,
        ]
    )
    assert os.path.isfile(report_json)
    assert len(os.listdir(comp_dir)) == 4  # anchor + diff_0 + diff_1 + diff_3

    with safe_open(bundle_path, framework="pt", device="cpu") as bf:
        b_meta = bf.metadata()
        b_sd = {k: bf.get_tensor(k) for k in bf.keys()}
    assert b_meta["ss_slider_version"] == "1"
    assert b_meta["ss_slider_anchor_knot"] == "3"

    # At mix=0, resolve_era_slider returns empty -> pure base delta == 0
    assert rle.resolve_era_slider(b_meta, display=2.5, mix=0.0) == []
    # At anchor knot 3.0, only `anchor` is active!
    assert rle.resolve_era_slider(b_meta, display=3.0, mix=1.0) == [("anchor", 1.0)]
    # At fractional display=1.25 (between knot 1 -> diff_0 and knot 2 -> diff_1): anchor=0.8, diff_0=0.6, diff_1=0.2
    resolved_125 = dict(rle.resolve_era_slider(b_meta, display=1.25, mix=0.8))
    assert resolved_125["anchor"] == pytest.approx(0.8)
    assert resolved_125["diff_0"] == pytest.approx(0.6)
    assert resolved_125["diff_1"] == pytest.approx(0.2)

    # User decision 7: A/B/C form the era axis; D is a separate style selection, never the next era.
    for knot_disp in (1.0, 2.0, 3.0, 4.0):
        ex_idx = int(knot_disp) - 1
        for m in laf._routed_lokr_modules(net2):
            w0 = m.org_module[0].weight.detach().float()
            dw_expected = m.effective_weight_for_expert(ex_idx, multiplier=1.0, compute_dtype=torch.float32) - w0
            dw_bundle = rle.reconstruct_bundle_delta(
                b_sd, b_meta, m.lora_name, display=min(knot_disp, 3.0), mix=1.0,
                style="sketch" if ex_idx == 3 else None,
            )
            assert rel(dw_bundle, dw_expected) < (3e-6 if save_dtype == torch.float32 else 3e-3)
    with pytest.raises(ValueError, match="range"):
        rle.resolve_era_slider(b_meta, display=3.5)


@pytest.mark.parametrize("exporter", [rle.export_bake_point, rle.export_slider_bundle])
def test_export_rejects_non_cpu_and_non_lycoris_before_reading_files(tmp_path, exporter):
    for kw in ({"device": "cuda"}, {"formula": "forge"}):
        with pytest.raises(ValueError):
            exporter("missing-adapter", "missing-base", str(tmp_path / "out.safetensors"), **kw)


@pytest.mark.parametrize("exporter", [rle.export_bake_point, rle.export_slider_bundle])
def test_export_never_overwrites_base_even_with_overwrite(tmp_path, exporter):
    base = tmp_path / "base.safetensors"
    base.write_bytes(b"preserve base")
    with pytest.raises(ValueError, match="base"):
        exporter("adapter.safetensors", str(base), str(base), overwrite=True)
    assert base.read_bytes() == b"preserve base"


# ======================================================================================================================
# 6. Caption trigger parser & dataset resolver
# ======================================================================================================================


def test_trigger_parser_matching_stripping_and_errors():
    cfg = routed_lokr.parse_config({})

    # All 4 valid triggers map to 0..3, strip only the routing trigger, and preserve `artistname` + content
    cases = [
        ("artistname, era_a, 1girl ||| solo, smile ||| A girl.", 0, "artistname, 1girl ||| solo, smile ||| A girl."),
        ("artistname, era_b, 2boys ||| indoors", 1, "artistname, 2boys ||| indoors"),
        ("era_c, artistname ||| tag1, tag2", 2, "artistname ||| tag1, tag2"),
        ("artistname, doodle, monochrome ||| sketch", 3, "artistname, monochrome ||| sketch"),
        ("doodle ||| lineart", 3, "||| lineart"),
    ]
    for raw_cap, expected_id, expected_stripped in cases:
        ex_id, stripped = routed_lokr.parse_caption_trigger(raw_cap, cfg, path="D:/ds/img.png")
        assert ex_id == expected_id
        assert stripped == expected_stripped
        if "artistname" in raw_cap:
            assert "artistname" in stripped

    # `routed_strip_trigger=False` keeps the routing trigger intact in caption
    cfg_keep = routed_lokr.parse_config({"routed_strip_trigger": "False"})
    ex_id, unstripped = routed_lokr.parse_caption_trigger(
        "artistname, era_a, 1girl ||| solo", cfg_keep, path="D:/ds/a.png"
    )
    assert ex_id == 0 and unstripped == "artistname, era_a, 1girl ||| solo"

    # Error cases: 0 triggers, trigger placed AFTER `|||`, duplicate same trigger, 2 different triggers -> file path in error!
    bad_captions = [
        ("D:/ds/missing_trig.png", "artistname, 1girl ||| solo, smile"),
        ("D:/ds/after_sep.png", "artistname, 1girl ||| era_a, solo"),
        ("D:/ds/two_trigs.png", "artistname, era_a, era_c, 1girl ||| solo"),
        ("D:/ds/dup_same.png", "artistname, era_b, era_b ||| solo"),
        ("D:/ds/era_plus_sketch.png", "artistname, era_c, doodle ||| solo"),
    ]
    for fpath, bad_cap in bad_captions:
        with pytest.raises(ValueError) as exc_info:
            routed_lokr.parse_caption_trigger(bad_cap, cfg, path=fpath)
        assert fpath in str(exc_info.value)

    # `routed_unmatched=shared_only` maps unmatched captions to -1 while still rejecting 2+ triggers
    cfg_shared = routed_lokr.parse_config({"routed_unmatched": "shared_only"})
    ex_u, cap_u = routed_lokr.parse_caption_trigger("artistname, 1girl ||| solo", cfg_shared, path="D:/ds/u.png")
    assert ex_u == -1 and cap_u == "artistname, 1girl ||| solo"


def test_dataset_route_trigger_resolver_and_startup_failure():
    cfg = routed_lokr.parse_config({})
    subset = types.SimpleNamespace(keep_tokens_separator="|||", caption_separator=",")

    infos = {
        "a": train_util.ImageInfo("a", 1, "artistname, era_a, 1girl ||| tag_a", False, False, "D:/set/A/001.png"),
        "b": train_util.ImageInfo("b", 1, "artistname, era_b, 1boy ||| tag_b", False, False, "D:/set/B/002.png"),
        "c": train_util.ImageInfo("c", 2, "artistname, era_c ||| tag_c", False, False, "D:/set/C/003.png"),
        "d": train_util.ImageInfo("d", 1, "artistname, doodle, sketch ||| tag_d", False, False, "D:/set/D/004.png"),
    }
    fake_ds = types.SimpleNamespace(
        image_data=infos,
        image_to_subset={k: subset for k in infos},
        caption_aug_variant_count=0,
    )
    fake_group = types.SimpleNamespace(datasets=[fake_ds])
    summary = train_util.resolve_dataset_route_triggers(fake_group, cfg)
    assert summary == {"era_a": 1, "era_b": 1, "era_c": 1, "doodle": 1}
    assert [infos[k].route_expert_id for k in ("a", "b", "c", "d")] == [0, 1, 2, 3]
    assert infos["a"].caption == "artistname, 1girl ||| tag_a"
    assert infos["c"].caption == "artistname ||| tag_c"
    assert infos["d"].caption == "artistname, sketch ||| tag_d"

    # Bad dataset reports offending file paths and halts immediately
    bad_infos = {
        "ok": train_util.ImageInfo("ok", 1, "artistname, era_a ||| x", False, False, "D:/set/A/ok.png"),
        "zero": train_util.ImageInfo("zero", 1, "artistname, 1girl ||| x", False, False, "D:/set/B/bad_zero.png"),
        "two": train_util.ImageInfo("two", 1, "artistname, era_b, doodle ||| x", False, False, "D:/set/D/bad_two.png"),
    }
    bad_ds = types.SimpleNamespace(image_data=bad_infos, image_to_subset={k: subset for k in bad_infos})
    with pytest.raises(ValueError) as exc_info:
        train_util.resolve_dataset_route_triggers(types.SimpleNamespace(datasets=[bad_ds]), cfg)
    msg = str(exc_info.value)
    assert "D:/set/B/bad_zero.png" in msg and "D:/set/D/bad_two.png" in msg


@pytest.mark.parametrize("strip_trigger", [True, False])
def test_multiline_caption_variants_share_route_and_strip_every_line(strip_trigger):
    cfg = routed_lokr.parse_config({"routed_strip_trigger": strip_trigger})
    caption = "artistname, era_b, 1girl ||| smile\n\n  \nera_b, artistname ||| indoors\n"
    expected = "artistname, 1girl ||| smile\n\n  \nartistname ||| indoors\n" if strip_trigger else caption
    assert routed_lokr.parse_caption_trigger(caption, cfg, path="variants.png") == (1, expected)
    info = train_util.ImageInfo("v", 1, caption, False, False, "D:/set/variants.png")
    info.caption_variants = ["stale variant"]
    subset = types.SimpleNamespace(keep_tokens_separator="|||", caption_separator=",")
    ds = types.SimpleNamespace(image_data={"v": info}, image_to_subset={"v": subset})
    summary = train_util.resolve_dataset_route_triggers(types.SimpleNamespace(datasets=[ds]), cfg)
    assert summary["era_b"] == 1 and sum(summary.values()) == 1
    assert info.route_expert_id == 1 and info.caption == expected
    if strip_trigger:
        assert info.caption_variants is None


@pytest.mark.parametrize("second_line", [
    "artistname ||| indoors",  # missing
    "artistname, era_c ||| indoors",  # different expert
    "artistname, era_b, era_b ||| indoors",  # duplicate
    "artistname ||| era_b, indoors",  # not in the fixed head
])
def test_multiline_caption_rejects_invalid_variant_with_image_path(second_line):
    cfg = routed_lokr.parse_config({"routed_unmatched": "shared_only"})
    caption = "artistname, era_b ||| smile\n\n" + second_line
    path = "D:/set/bad_variants.png"
    with pytest.raises(ValueError, match="bad_variants.png"):
        routed_lokr.parse_caption_trigger(caption, cfg, path=path, allow_unmatched=True)
    info = train_util.ImageInfo("v", 1, caption, False, False, path)
    ds = types.SimpleNamespace(image_data={"v": info}, image_to_subset={})
    with pytest.raises(ValueError, match="bad_variants.png"):
        train_util.resolve_dataset_route_triggers(types.SimpleNamespace(datasets=[ds]), cfg)
    assert info.caption == caption and info.route_expert_id is None


# ======================================================================================================================
# 7. Validation errors & dispatch coexistence with lokr / tsm-lokr
# ======================================================================================================================


@pytest.mark.parametrize(
    "bad_kw",
    [
        {"expert_algo": "loha"},
        {"dora_mode": "unknown"},
        {"dora_wd": "True", "wd_on_output": "False"},
        {"routed_triggers": "only_one"},
        {"routed_triggers": "dup,dup"},
        {"routed_triggers": "artistname,era_a", "routed_artist": "artistname"},
        {"routed_labels": "a,b"},  # 2 labels vs 4 default triggers
        {"routed_unmatched": "ignore"},
        {"bypass_mode": "True"},
        {"use_scalar": "True"},
        {"dropout": "0.1"},
        {"rank_dropout": "0.1"},
        {"module_dropout": "0.1"},
        {"expert_dim": "0"},
        {"shared_lr": "-1e-6"},
    ],
)
def test_config_validation_bilingual_errors(bad_kw):
    with pytest.raises(ValueError) as exc_info:
        laf.prepare_network_kwargs("routed-lokr", {"algo": "routed-lokr", **bad_kw}, LOG)
    msg = str(exc_info.value)
    assert msg.startswith("routed-lokr:") and " / routed-lokr: " in msg
    assert any("가" <= ch <= "힣" for ch in msg)


def test_dispatch_coexists_with_lokr_and_tsm_lokr():
    from lycoris.wrapper import network_module_dict
    from tests.test_lycoris_algo_fixes import make_net as make_other_net

    assert network_module_dict["routed-lokr"].__name__ == "RoutedLokrModule"
    assert network_module_dict["tsm-lokr"].__name__ == "TSMLokrModule"

    n_lokr = make_other_net(make_model(), "lokr", 10000, 10000, factor=4, full_matrix=True, dora_wd=True)
    assert {type(m).__name__ for m in n_lokr.loras} == {"LokrModule"}

    n_routed = make_routed_net(make_model())
    assert {type(m).__name__ for m in n_routed.loras} == {"RoutedLokrModule"}
