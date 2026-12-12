"""Build GUI-selected optimizers through sd-scripts, without a model, GPU or compiler."""
import copy
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from library import train_util


@pytest.fixture
def optimizers(monkeypatch):
    package = Path(__file__).resolve().parents[2] / "custom_scheduler"
    if not package.is_dir():
        pytest.skip("LoRA Easy custom optimizer checkout not present")
    monkeypatch.syspath_prepend(str(package))
    from LoraEasyCustomOptimizer import OPTIMIZERS
    return OPTIMIZERS


def build(cls, *args):
    name = cls.__module__ + "." + cls.__name__
    opts = SimpleNamespace(optimizer_type=name, optimizer_args=list(args), use_8bit_adam=False,
                           use_lion_optimizer=False, learning_rate=.01, fused_backward_pass=False,
                           fused_optimizer_groups=False)
    p, m = [torch.nn.Parameter(torch.ones(4, 3)) for _ in range(2)]
    params = [{"params": [p], "lr": .01}, {"params": [m], "lr": .002, "weight_decay": 0.}]
    optimizer = train_util.get_optimizer(opts, params)[2]
    return optimizer, p, m, train_util.get_optimizer_train_eval_fn(optimizer, opts)


@pytest.mark.parametrize("key", ["snoo_asgd", "schedulefreewrapper", "sodawrapper"])
def test_wrapped_updates_and_resume(optimizers, key):
    cls = optimizers[key]
    with pytest.raises(ValueError, match="base_optimizer_type"):
        build(cls)
    args = ["base_optimizer_type=torch.optim.AdamW", "weight_decay=0."]
    if key == "snoo_asgd":
        args += ["accelerate_k=0", "alpha=0.5"]
    opt, p, m, (train, evaluate) = build(cls, *args)
    assert len(opt.param_groups) == 2
    for k in range(3):
        p.grad, m.grad = torch.ones_like(p), torch.ones_like(m)
        opt.step()
        opt.zero_grad(set_to_none=True)
    assert float(p.detach().mean()) < float(m.detach().mean()) < 1.
    before = p.detach().clone()
    evaluate()
    if key == "snoo_asgd":
        assert opt.is_swapped
        assert float(p.detach().mean()) > float(before.mean())
    train()
    torch.testing.assert_close(p, before)
    saved = copy.deepcopy(opt.state_dict())
    restored, p2, m2, _ = build(cls, *args)
    p2.data.copy_(p)
    m2.data.copy_(m)
    restored.load_state_dict(saved)
    for optimizer, a, b in ((opt, p, m), (restored, p2, m2)):
        a.grad, b.grad = torch.full_like(a, -.5), torch.full_like(b, -.5)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
    torch.testing.assert_close(p, p2)
    torch.testing.assert_close(m, m2)


def test_adammini_accepts_adapter_groups_and_separate_magnitude_lr(optimizers):
    opt, p, m, _ = build(optimizers["adammini"], "weight_decay=0.")
    p.grad, m.grad = torch.ones_like(p), torch.ones_like(m)
    opt.step()
    torch.testing.assert_close(p, torch.full_like(p, .99))
    torch.testing.assert_close(m, torch.full_like(m, .998))
    assert len(opt.param_groups) == 2
    # Direct model use must keep the original name-based grouping.
    direct = optimizers["adammini"](torch.nn.Linear(3, 4))
    assert [g["name"] for g in direct.param_groups] == ["weight", "bias"]


@pytest.mark.parametrize("mom", [0, 0.25])
def test_soda_train_eval_roundtrip(optimizers, mom):
    opt, p, m, (train, evaluate) = build(optimizers["soda"], f"primal_momentum2={mom}", "norm=Sign")
    for _ in range(2):
        p.grad, m.grad = torch.ones_like(p), torch.ones_like(m)
        opt.step()
    before = [p.detach().clone(), m.detach().clone()]
    evaluate()
    train()
    torch.testing.assert_close(p, before[0])
    torch.testing.assert_close(m, before[1])


def test_amuse_exposes_eval_and_train_callbacks(optimizers):
    opt, p, m, (train, evaluate) = build(optimizers["amuse"], "warmup_steps=5")
    evaluate()
    assert not opt.train_mode
    train()
    assert opt.train_mode


@pytest.mark.parametrize("name", ["warpaino", "simplifiedademamixaino"])
def test_optimizer_dtype_strings_from_gui_are_torch_types(optimizers, name):
    opt, p, m, _ = build(optimizers[name], "ortho_dtype=torch.float32", "warp_dtype=bfloat16",
                         "compile_step=False", "foreach=False")
    assert opt.param_groups[0]["ortho_dtype"] is torch.float32
    assert opt.param_groups[0]["warp_dtype"] is torch.bfloat16
    for _ in range(2):
        p.grad, m.grad = torch.ones_like(p), torch.ones_like(m)
        opt.step()
    with pytest.raises(ValueError, match="ortho_dtype"):
        build(optimizers[name], "ortho_dtype=CUDA")


def test_implicit_adamw_does_not_require_schedulefree_methods():
    args = SimpleNamespace(optimizer_type=None)
    assert not train_util.is_schedulefree_optimizer(args)
    assert not train_util.is_schedulefree_plus_optimizer(args)
    assert not train_util.is_wrapper_optimizer(args)
    train, evaluate = train_util.get_optimizer_train_eval_fn(None, args)
    train()
    evaluate()
