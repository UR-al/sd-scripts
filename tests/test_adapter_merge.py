"""Small CPU models exercise the checkpoint format used by the built-in networks."""
import copy

import pytest
import torch
from torch import nn

from networks import dylora, lora, lora_anima, lora_diffusers, lora_fa, lora_flux, lora_lumina


class Transformer2DModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(3, 4, bias=False)
        self.proj_extra = nn.Linear(3, 4, bias=False)
        self.alpha_out = nn.Linear(3, 4, bias=False)


class CLIPAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(3, 4, bias=False)


def test_dylora_two_text_encoders_keep_distinct_keys_and_weights():
    encoders = [nn.Sequential(CLIPAttention()), nn.Sequential(CLIPAttention())]
    net = dylora.DyLoRANetwork(encoders, nn.Module(), lora_dim=2, alpha=2.)
    net.apply_to(encoders, None)
    for i, adapter in enumerate(net.text_encoder_loras, 1):
        for param in adapter.parameters():
            param.data.fill_(i)
    sd = net.state_dict()
    for i in (1, 2):
        key = f"lora_te{i}_0_proj.lora_down.weight"
        assert torch.equal(sd[key], torch.full((2, 3), float(i)))
    restored = [nn.Sequential(CLIPAttention()), nn.Sequential(CLIPAttention())]
    fresh, _ = dylora.create_network_from_weights(1., None, None, restored, nn.Module(), sd, for_inference=True)
    fresh.apply_to(restored, None)
    fresh.load_state_dict(sd, strict=True)
    assert len(list(fresh.parameters())) == 8


@pytest.mark.parametrize("backend", [lora, lora_fa, dylora])
@pytest.mark.parametrize("layer", ["proj", "alpha_out"])
def test_merge_only_the_exact_target_without_alpha(backend, layer):
    model = nn.Sequential(Transformer2DModel())
    before = copy.deepcopy(model)
    name = f"lora_unet_0_{layer}"
    sd = {name + ".lora_down.weight": torch.ones(4, 3), name + ".lora_up.weight": torch.ones(4, 4)}
    net, weights = backend.create_network_from_weights(.25, None, None, nn.Module(), model,
                                                        weights_sd=sd, for_inference=True)
    assert net.is_mergeable()
    net.merge_to(None, model, weights, torch.float32, "cpu")
    torch.testing.assert_close(getattr(model[0], layer).weight, getattr(before[0], layer).weight + 1.)
    torch.testing.assert_close(model[0].proj_extra.weight, before[0].proj_extra.weight)


@pytest.mark.parametrize("backend", [lora, lora_fa, dylora])
@pytest.mark.parametrize("bad", ["width", "down", "up"])
def test_broken_second_projection_fails_before_writing_the_first(backend, bad):
    model = nn.Sequential(Transformer2DModel())
    before = model[0].proj.weight.detach().clone()
    sd = {"lora_unet_0_proj.lora_down.weight": torch.ones(2, 3),
          "lora_unet_0_proj.lora_up.weight": torch.ones(4, 2),
          "lora_unet_0_proj_extra.lora_down.weight": torch.ones(2, 3),
          "lora_unet_0_proj_extra.lora_up.weight": torch.ones(1, 2)}
    if bad != "width":
        del sd["lora_unet_0_proj_extra.lora_" + bad + ".weight"]
    net, weights = backend.create_network_from_weights(.25, None, None, nn.Module(), model,
                                                        weights_sd=sd, for_inference=True)
    with pytest.raises(ValueError, match="proj_extra"):
        net.merge_to(None, model, weights, None, None)
    assert torch.equal(model[0].proj.weight, before)


@pytest.mark.parametrize("backend", [lora, lora_fa, lora_anima, lora_flux, lora_lumina])
@pytest.mark.parametrize("kernel", [0, 1, 3])
def test_explicit_strength_and_convolution_merge(backend, kernel):
    base = nn.Conv2d(3, 4, kernel, bias=False) if kernel else nn.Linear(3, 4)
    old = base.weight.detach().clone()
    adapter = backend.LoRAInfModule("test", base, multiplier=.25, lora_dim=2, alpha=1.)
    adapter.lora_down.weight.data.fill_(2.)
    adapter.lora_up.weight.data.fill_(1.)
    torch.testing.assert_close(adapter.get_weight(0.), torch.zeros_like(old))
    torch.testing.assert_close(adapter.get_weight(-.5), -torch.ones_like(old))
    adapter.merge_to(adapter.state_dict(), None, "cpu")
    torch.testing.assert_close(base.weight, old + .5)


def test_key_index_reads_the_input_once_and_preserves_nested_names():
    from networks.adapter_merge import group_adapter_weights

    class Weights(dict):
        reads = 0

        def items(self):
            self.reads += 1
            return super().items()

    weights = Weights({"block.proj.0.weight": 1, "block_other.proj.0.weight": 2, "tag": 3})
    groups = group_adapter_weights(weights)
    assert weights.reads == 1
    assert groups == {"block": {"proj.0.weight": 1}, "block_other": {"proj.0.weight": 2}}


@pytest.mark.parametrize("kernel", [0, 1, 3])
def test_diffusers_strength_is_reversible(kernel):
    base = nn.Conv2d(3, 4, kernel, bias=False) if kernel else nn.Linear(3, 4)
    old = base.weight.detach().clone()
    mod = lora_diffusers.LoRAModule("test", base, multiplier=.25, lora_dim=2, alpha=1.)
    mod.lora_down.weight.data.fill_(2.)
    mod.lora_up.weight.data.fill_(1.)
    mod.merge_to(-.5)
    torch.testing.assert_close(base.weight, old - 1.)
    mod.restore_from(-.5)
    torch.testing.assert_close(base.weight, old)
    mod.merge_to()
    torch.testing.assert_close(base.weight, old + .5)
    mod.restore_from()
    torch.testing.assert_close(base.weight, old)


def test_additional_network_uses_exact_names_for_partially_matching_projections():
    from types import SimpleNamespace
    from networks.network_base import AdditionalNetwork

    calls = []
    def capture(name):
        return SimpleNamespace(lora_name=name, merge_to=lambda sd, *args: calls.append((name, sd)))

    model = SimpleNamespace(arch_config=SimpleNamespace(te_prefixes=["te"], unet_prefix="unet"),
                            text_encoder_loras=[], unet_loras=[capture("unet_proj"), capture("unet_proj_extra")])
    AdditionalNetwork.merge_to(model, None, None, {"unet_proj.lokr_w1": 1, "unet_proj_extra.lokr_w1": 2})
    assert calls == [("unet_proj", {"lokr_w1": 1}), ("unet_proj_extra", {"lokr_w1": 2})]
