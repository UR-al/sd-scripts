"""OFT adapter forward, training, checkpoint loading and merge using CPU tensors."""
from pathlib import Path

import pytest
import torch
from torch import nn
from safetensors.torch import save_file

from networks import oft, oft_flux


class CrossAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.to_q = nn.Linear(3, 4, bias=False)


class Transformer2DModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.attn = CrossAttention()
        self.proj = nn.Linear(4, 8)


class SelfAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.qkv = nn.Linear(4, 12, bias=False)


class DoubleStreamBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.attn = SelfAttention()


class SingleStreamBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear1 = nn.Linear(4, 28, bias=False)


def fill(adapter):
    with torch.no_grad():
        for p in adapter.parameters():
            p.copy_(torch.arange(p.numel()).float().view_as(p) * .02)


@pytest.mark.parametrize("bias", [False, True])
@pytest.mark.parametrize("backend,sizes", [(oft, None), (oft_flux, [4, 4, 4]), (oft_flux, [4, 4, 4, 16])])
@pytest.mark.parametrize("ratio", [0., -.3, .75])
def test_forward_matches_merged_weights_and_multiplier_override(backend, sizes, bias, ratio):
    layer = nn.Linear(4, sum(sizes) if sizes else 8, bias=bias)
    kw = {"split_dims": sizes} if sizes else {}
    module = backend.OFTInfModule("tiny", layer, dim=2, alpha=.1, multiplier=ratio, **kw)
    fill(module)
    module.apply_to()
    x = torch.randn(3, 4)
    expected = layer(x).detach()
    # The explicit merge strength must win over the module's stored value.
    module.multiplier = 1.
    original = layer.weight.detach().clone()
    module.merge_to(ratio)
    module.enabled = False
    torch.testing.assert_close(layer(x), expected)
    if not ratio:
        assert torch.equal(layer.weight, original)
    else:
        assert not torch.equal(layer.weight, original)


@pytest.mark.parametrize("backend", [oft, oft_flux])
def test_oft_zero_init_has_finite_gradients_and_alpha_accepts_bf16(backend):
    layer = nn.Linear(4, 8, bias=False)
    module = backend.OFTModule("tiny", layer, dim=2, alpha=torch.tensor(.5, dtype=torch.bfloat16))
    module.apply_to()
    layer(torch.randn(2, 4)).sum().backward()
    for p in module.parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0


@pytest.mark.parametrize("backend", [oft, oft_flux])
def test_false_strings_do_not_enable_optional_targets(backend):
    model = nn.Module()
    model.root = Transformer2DModel() if backend is oft else DoubleStreamBlock()
    adapter = backend.create_network(1., 2, .01, None, None, model, enable_all_linear="false", enable_conv="0")
    assert len(adapter.unet_ofts) == 1
    assert "attn" in adapter.unet_ofts[0].oft_name
    if backend is oft:
        base = list(oft.OFTNetwork.UNET_TARGET_REPLACE_MODULE_ATTN_ONLY)
        backend.create_network(1., 2, .01, None, None, model, enable_conv="True")
        assert oft.OFTNetwork.UNET_TARGET_REPLACE_MODULE_ATTN_ONLY == base


@pytest.mark.parametrize("all_linear", [False, True])
def test_flux_qkv_checkpoint_loading_and_merge(all_linear):
    model = nn.Module()
    model.double_blocks = nn.ModuleList([DoubleStreamBlock()])
    if all_linear:
        model.single_blocks = nn.ModuleList([SingleStreamBlock()])
    network = oft_flux.create_network(.4, 2, .1, None, None, model, enable_all_linear=all_linear)
    network.apply_to(None, model)
    fill(network)
    params = network.prepare_optimizer_params(None, .005, .01, False, [])
    assert params[0]["lr"] == .005 and len(params[0]["params"]) == (7 if all_linear else 3)
    saved = network.state_dict()
    import copy
    clean = nn.Module()
    clean.double_blocks = nn.ModuleList([DoubleStreamBlock()])
    if all_linear:
        clean.single_blocks = nn.ModuleList([SingleStreamBlock()])
    clean.load_state_dict(copy.deepcopy(model.state_dict()))
    fresh, _ = oft_flux.create_network_from_weights(.4, None, None, None, clean,
                                                    weights_sd=saved, for_inference=True)
    fresh.merge_to(None, clean, saved, torch.float32, "cpu")
    x = torch.randn(2, 4)
    torch.testing.assert_close(clean.double_blocks[0].attn.qkv(x), model.double_blocks[0].attn.qkv(x))
    if all_linear:
        torch.testing.assert_close(clean.single_blocks[0].linear1(x), model.single_blocks[0].linear1(x))


@pytest.mark.parametrize("ratio", [0., -.3, .75])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_sdxl_cli_matches_block_rotations_without_dense_matrix(tmp_path, monkeypatch, ratio, dtype):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "networks"))
    import sdxl_merge_lora
    model = nn.Module()
    model.block = Transformer2DModel()
    expected, saved = {}, {}
    for name, layer, n, alpha in (("attn_to_q", model.block.attn.to_q, 2, .03), ("proj", model.block.proj, 4, .001)):
        prefix = "oft_unet_block_" + name
        module = oft.OFTInfModule(prefix, layer, dim=n, alpha=alpha, multiplier=ratio)
        fill(module)
        saved.update({prefix + "." + k: v for k, v in module.state_dict().items()})
        rotations = module.get_weight().detach()
        expected[name] = (torch.block_diag(*rotations).T @ layer.weight.detach().to(dtype).float()).to(dtype)
    path = str(tmp_path / "oft.safetensors")
    save_file(saved, path)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch, "block_diag", lambda *_: pytest.fail("dense block matrix"))
    sdxl_merge_lora.merge_to_sd_model(nn.Module(), nn.Module(), model, [path], [ratio], [], dtype)
    for name, layer in [("attn_to_q", model.block.attn.to_q), ("proj", model.block.proj)]:
        torch.testing.assert_close(layer.weight, expected[name], rtol=.01 if dtype == torch.bfloat16 else 1e-5,
                                   atol=.002 if dtype == torch.bfloat16 else 1e-6)
