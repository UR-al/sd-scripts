"""CPU regressions for in-process adapter reuse and DyLoRA evaluation."""
import pytest
import torch
from torch import nn
from networks import dylora, lora, lora_fa


class Transformer2DModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(3, 4, bias=False)


class ResnetBlock2D(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 4, 3, padding=1, bias=False)


def tiny_unet():
    model = nn.Module()
    model.layers = Transformer2DModel()
    model.res = ResnetBlock2D()
    return model


@pytest.mark.parametrize("network,extra", [(lora.LoRANetwork, {"conv_lora_dim": 4}),
                                           (lora_fa.LoRANetwork, {"conv_lora_dim": 4}),
                                           (dylora.DyLoRANetwork, {"apply_to_conv": True})])
def test_convolution_target_does_not_leak_between_models(network, extra, monkeypatch):
    original = list(network.UNET_TARGET_REPLACE_MODULE)
    monkeypatch.setattr(network, "UNET_TARGET_REPLACE_MODULE", original.copy())
    first = network(nn.Module(), tiny_unet(), **extra)
    assert len(first.unet_loras) == 2
    assert network.UNET_TARGET_REPLACE_MODULE == original
    assert len(network(nn.Module(), tiny_unet()).unet_loras) == 1


def test_dylora_alpha_free_checkpoint_restores_unit_without_changing_the_source():
    name = "lora_unet_layers_proj"
    weights = {name + ".lora_down.weight": torch.ones(4, 3), name + ".lora_up.weight": torch.ones(4, 4)}
    net, _ = dylora.create_network_from_weights(.25, None, None, nn.Module(), tiny_unet(), weights_sd=weights,
                                                 for_inference=True, unit="2")
    net.apply_to(None, None)
    net.load_state_dict(weights, strict=False)
    assert net.unet_loras[0].unit == 2
    assert net.unet_loras[0].scale == 1.
    assert not net.training
    assert len(weights) == 2
    for key in weights:
        torch.testing.assert_close(net.state_dict()[key], weights[key])


def test_dylora_multiplier_and_eval_match_exported_full_rank(monkeypatch):
    base = nn.Linear(3, 4, bias=False)
    base.weight.data.zero_()
    module = dylora.DyLoRAModule("adapter", base, multiplier=.25, lora_dim=4, unit=2, alpha=2.)
    module.apply_to()
    for p in module.parameters():
        p.data.fill_(1.)
    x = torch.ones(2, 3)
    module.eval()
    monkeypatch.setattr(dylora.random, "randint", lambda *_: pytest.fail("evaluation must be deterministic"))
    torch.testing.assert_close(base(x), torch.full((2, 4), 1.5))
    module.multiplier = 0.
    assert not torch.count_nonzero(base(x))


def test_dylora_accumulation_preserves_other_rank_gradients(monkeypatch):
    base = nn.Linear(3, 4, bias=False)
    module = dylora.DyLoRAModule("adapter", base, lora_dim=4, unit=2)
    module.apply_to()
    for p in module.parameters():
        p.data.fill_(1.)
    draws = iter([0, 3])
    monkeypatch.setattr(dylora.random, "randint", lambda *_: next(draws))
    base(torch.ones(2, 3)).sum().backward()
    before = module.lora_A[0].grad.clone()
    assert module.lora_A[2].grad is None
    base(torch.ones(2, 3)).sum().backward()
    torch.testing.assert_close(module.lora_A[0].grad, before)
    assert all(p.requires_grad and p.grad is not None for p in module.parameters())


def test_dylora_convolution_alpha_and_nested_checkpoint():
    model = tiny_unet()
    net = dylora.create_network(1., 4, 1., None, nn.Module(), model, conv_dim="4", conv_alpha="2", unit="2")
    net.apply_to(None, model)
    assert next(a for a in net.unet_loras if a.is_conv2d_3x3).scale == .5
    outer = nn.ModuleDict({"inner": net})
    saved = outer.state_dict()
    assert all(k.startswith("inner.lora_unet_") for k in saved)
    assert all(".lora_A." not in k and ".lora_B." not in k for k in saved)
    outer.load_state_dict(saved, strict=True)


@pytest.mark.parametrize("module,args", [("lora", {}), ("lora_fa", {}), ("dylora", {"unit": "2"}),
                                         ("oft", {"enable_all_linear": "true", "enable_conv": "false"})])
def test_builtin_training_step_and_save_reload(module, args, tmp_path):
    from importlib import import_module
    from types import SimpleNamespace
    from library import train_util
    import train_network

    name = "networks." + module
    backend = import_module(name)
    settings = train_network.setup_parser().parse_args([
        "--network_module", name, "--network_train_unet_only", "--learning_rate", ".01", "--optimizer_type", "AdamW"
    ])
    unet, encoder = tiny_unet().requires_grad_(False), nn.Module()
    # A width-one OFT block has no free rotation. Use two blocks of width two.
    network = backend.create_network(1., 2 if module == "oft" else 4, .1, None, encoder, unet, **args)
    network.apply_to(encoder, unet, False, True)
    _, _, opt, *_ = train_util.prepare_optimizer(settings, network, SimpleNamespace(device=torch.device("cpu")))
    x = torch.randn(4, 3)
    original = {k: v.detach().clone() for k, v in network.state_dict().items()}
    # The norm of an orthogonal transform is constant. Fit a nonzero target instead.
    (unet.layers.proj(x) - torch.arange(4)).square().mean().backward()
    opt.step()
    assert any(not torch.equal(original[k], v) for k, v in network.state_dict().items())
    assert unet.layers.proj.weight.grad is None
    network.eval()
    expected = unet.layers.proj(x).detach().clone()
    path = str(tmp_path / (module + ".safetensors"))
    network.save_weights(path, torch.float32, {})
    for p in network.parameters():
        p.data.zero_()
    network.load_weights(path)
    torch.testing.assert_close(unet.layers.proj(x), expected)
