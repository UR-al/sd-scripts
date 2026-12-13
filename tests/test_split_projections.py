"""Split projection CPU equivalence tests for FLUX, SD3 and Lumina."""
import pytest
import torch
from torch import nn

from networks import lora_flux, lora_hunyuan_image, lora_lumina, lora_sd3


def make_block(kind):
    arch, field, child, width = {
        "double": ("DoubleStreamBlock", "double_blocks", "qkv", 12),
        "single": ("SingleStreamBlock", "single_blocks", "linear1", 19),
        "hy_double": ("MMDoubleStreamBlock", "double_blocks", "img_attn_qkv", 12),
        "hy_single": ("MMSingleStreamBlock", "single_blocks", "linear1", 18),
        "sd3": ("SingleDiTBlock", "joint_blocks", "qkv", 12),
        "lumina": ("JointTransformerBlock", "layers", "qkv", 8),
    }[kind]
    model = nn.Module()
    block = type(arch, (nn.Module,), {})()
    setattr(model, field, nn.ModuleList([block]))
    proj = nn.Linear(4, width, bias=False)
    setattr(block, child, proj)
    return model, proj


@pytest.mark.parametrize("kind,backend,widths", [
    ("double", lora_flux, [4, 4, 4]), ("single", lora_flux, [4, 4, 4, 7]),
    ("hy_double", lora_hunyuan_image, [4, 4, 4]),
    ("hy_single", lora_hunyuan_image, [4, 4, 4, 6]),
    ("sd3", lora_sd3, [4, 4, 4]), ("lumina", lora_lumina, [4, 2, 2]),
])
def test_split_projection_training_save_resume_and_dense_inference(kind, backend, widths, tmp_path):
    from safetensors.torch import load_file, save_file
    model, proj = make_block(kind)
    encoders = [nn.Module()]
    network = backend.HunyuanImageLoRANetwork if kind.startswith("hy_") else backend.LoRANetwork
    net = network(encoders, model, lora_dim=2, alpha=1., split_qkv=True, rank_dropout=.1)
    assert len(net.unet_loras) == 1
    mod = net.unet_loras[0]
    assert mod.split_dims == widths
    net.apply_to(encoders, model, False, True)
    for i, up in enumerate(mod.lora_up):
        up.weight.data.fill_(float(i + 1))
    x = torch.randn(3, 6, 4)
    proj(x).sum().backward()
    assert all(p.grad is not None for p in net.parameters())
    torch.optim.SGD(net.parameters(), lr=.001).step()
    net.eval()
    expected = proj(x).detach()

    # A merged checkpoint has n times the original rank, so its alpha must grow too.
    filename = tmp_path / (kind + ".safetensors")
    save_file(net.state_dict(), filename)
    state = load_file(filename, device="cpu")
    assert set(state) == {mod.lora_name + "." + field for field in ("lora_down.weight", "lora_up.weight", "alpha")}
    assert state[mod.lora_name + ".alpha"].item() == len(widths)
    assert state[mod.lora_name + ".lora_down.weight"].shape == (len(widths) * 2, 4)
    original = {k: v.clone() for k, v in state.items()}
    fresh, clean = make_block(kind)
    clean.weight.data.copy_(proj.weight)
    dense, _ = backend.create_network_from_weights(1., None, None, encoders, fresh,
                                                    weights_sd=state, for_inference=True)
    dense.merge_to(encoders, fresh, state, torch.float32, "cpu")
    torch.testing.assert_close(clean(x), expected)

    restore_model, restore_proj = make_block(kind)
    restore_proj.weight.data.copy_(proj.weight)
    restore = network(encoders, restore_model, lora_dim=2, alpha=1., split_qkv=True)
    restore.apply_to(encoders, restore_model, False, True)
    restore.load_state_dict(state, strict=True)
    restore.eval()
    torch.testing.assert_close(restore_proj(x), expected)
    assert state.keys() == original.keys() and all(torch.equal(v, state[k]) for k, v in original.items())
    nested = nn.ModuleDict({"inner": restore})
    saved = nested.state_dict()
    assert set(saved) == {"inner." + k for k in state}
    nested.load_state_dict(saved, strict=True)
    torch.testing.assert_close(restore_proj(x), expected)
    scaled, avg, peak = restore.apply_max_norm_regularization(.05, "cpu")
    assert scaled == 1 and abs(peak - .05) < 1e-5
    dense_sd = restore.state_dict()
    delta = dense_sd[mod.lora_name + ".lora_up.weight"] @ dense_sd[mod.lora_name + ".lora_down.weight"]
    assert (delta * .5).norm() == pytest.approx(.05, rel=1.e-5)


@pytest.mark.parametrize("backend", [lora_flux, lora_lumina])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_split_half_precision_and_raw_branches_round_trip(backend, dtype):
    model = backend.LoRAModule("test", nn.Linear(4, 7), split_dims=[3, 2, 2], lora_dim=2, alpha=.5)
    model.apply_to()
    model.to(dtype)
    raw = {"alpha": torch.tensor(.5, dtype=dtype)}
    for i, (up, down) in enumerate(zip(model.lora_up, model.lora_down)):
        raw[f"lora_down.{i}.weight"] = down.weight.detach().clone()
        raw[f"lora_up.{i}.weight"] = torch.full_like(up.weight, i + 1.)
    model.load_state_dict(raw, strict=True)
    packed = model.state_dict()
    assert packed["lora_up.weight"].dtype == dtype
    assert packed["alpha"] == 1.5
    model.load_state_dict(packed, strict=True)
    assert model.scale == .25
    for i, up in enumerate(model.lora_up):
        assert torch.equal(up.weight, raw[f"lora_up.{i}.weight"])


def test_ggpo_uses_the_configured_alpha_over_rank_for_a_single_projection():
    mod = lora_flux.LoRAModule("dense", nn.Linear(4, 6), lora_dim=2, alpha=1., ggpo_beta=.1, ggpo_sigma=.1)
    mod.apply_to()
    mod.lora_up.weight.data.fill_(2.)
    mod.update_norms()
    torch.testing.assert_close(mod.weight_norms, (.5 * (mod.lora_up.weight @ mod.lora_down.weight)).norm(dim=1, keepdim=True))


@pytest.mark.parametrize("backend", [lora_flux, lora_lumina])
def test_split_inference_merges_by_output_slice(backend):
    base = nn.Linear(4, 7, bias=False)
    adapter = backend.LoRAInfModule("test", base, multiplier=.5, lora_dim=2, alpha=2., split_dims=[3, 2, 2])
    assert adapter.split_dims == [3, 2, 2]
    old = base.weight.detach().clone()
    state = {}
    for i, (down, up) in enumerate(zip(adapter.lora_down, adapter.lora_up)):
        state[f"lora_down.{i}.weight"] = down.weight.data.fill_(1.)
        state[f"lora_up.{i}.weight"] = up.weight.data.fill_(float(1 + i))
    expected = torch.tensor([1., 1., 1., 2., 2., 3., 3.]).unsqueeze(1).repeat(1, 4)
    torch.testing.assert_close(adapter.get_weight(), expected)
    adapter.merge_to(state, torch.float32, "cpu")
    torch.testing.assert_close(base.weight, old + expected)


@pytest.mark.parametrize("backend", [lora_flux, lora_lumina])
@pytest.mark.parametrize("shape", [(3, 4), (2, 6, 4), (2, 3, 5, 4)])
def test_split_dropout_respects_the_last_dimension(backend, shape):
    base = nn.Linear(4, 7)
    adapter = backend.LoRAModule("test", base, split_dims=[3, 2, 2], lora_dim=2, alpha=1., rank_dropout=.25)
    adapter.apply_to()
    output = base(torch.randn(*shape))
    assert output.shape == (*shape[:-1], 7)
    output.sum().backward()
    assert all(p.grad is not None for p in adapter.parameters())


@pytest.mark.parametrize("backend", [lora_flux, lora_lumina])
def test_split_load_preserves_legacy_branch_alpha_and_rejects_dense_cross_terms(backend):
    adapter = backend.LoRAModule("test", nn.Linear(4, 7), split_dims=[3, 2, 2], lora_dim=2, alpha=1.)
    adapter.apply_to()
    state = adapter.state_dict()
    state["alpha"] = torch.tensor(1.)
    adapter.load_state_dict(state, strict=True)
    assert adapter.scale == .5
    # Dropping this coefficient would change the function learned by a dense adapter.
    state["lora_up.weight"][0, 2] = 1.
    with pytest.raises((ValueError, RuntimeError), match="split_qkv"):
        adapter.load_state_dict(state, strict=True)


def test_flux_split_ggpo_tracks_each_slice_and_applies_training_perturbations():
    base = nn.Linear(4, 7, bias=False)
    adapter = lora_flux.LoRAModule("test", base, split_dims=[3, 2, 2], lora_dim=2, alpha=1.,
                                    ggpo_sigma=.1, ggpo_beta=.1)
    adapter.apply_to()
    for i, up in enumerate(adapter.lora_up):
        up.weight.data.fill_(1. + i)
    x = torch.randn(2, 5, 4)
    adapter.update_norms()
    assert adapter.combined_weight_norms.shape == (7, 1)
    expected_norms = torch.cat([(up.weight @ down.weight * .5).norm(dim=1, keepdim=True)
                                for up, down in zip(adapter.lora_up, adapter.lora_down)])
    torch.testing.assert_close(adapter.weight_norms, expected_norms)
    base(x).square().mean().backward()
    adapter.update_grad_norms()
    assert adapter.grad_norms.shape == (7, 1) and torch.isfinite(adapter.grad_norms).all()
    assert not torch.equal(base(x), base(x))
    adapter.eval()
    assert torch.equal(base(x), base(x))
