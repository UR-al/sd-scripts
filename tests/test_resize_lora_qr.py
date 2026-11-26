"""QR rank changes and legacy default behavior on synthetic adapter files."""
import pytest
import torch
from safetensors.torch import load_file, save_file

from networks import resize_lora


def adapter(conv=False):
    generator = torch.Generator().manual_seed(17)
    down = torch.randn((3, 5, 3, 3) if conv else (3, 5), generator=generator)
    up = torch.randn((4, 3, 1, 1) if conv else (4, 3), generator=generator)
    return {"layer.lora_down.weight": down, "layer.lora_up.weight": up, "layer.alpha": torch.tensor(6.)}


def product(state):
    down = state["layer.lora_down.weight"]
    up = state["layer.lora_up.weight"]
    return up.reshape(up.shape[0], -1) @ down.flatten(1)


@pytest.mark.parametrize("conv", [False, True])
@pytest.mark.parametrize("rank", [2, 3, 4])
def test_qr_resize_file_matches_truncated_product(tmp_path, conv, rank):
    source = adapter(conv)
    src, dst = tmp_path / "in.safetensors", tmp_path / "out.safetensors"
    save_file(source, str(src), metadata={"ss_network_dim": "3"})
    args = resize_lora.setup_parser().parse_args(["--model", str(src), "--save_to", str(dst),
                                                 "--new_rank", str(rank), "--svd_method", "qr", "--device", "cpu"])
    resize_lora.resize(args)
    actual = load_file(str(dst))
    u, s, vh = torch.linalg.svd(product(source), full_matrices=False)
    expected = (u[:, :rank] * s[:rank]) @ vh[:rank]
    torch.testing.assert_close(product(actual), expected, atol=1e-5, rtol=1e-5)
    assert actual["layer.lora_down.weight"].shape[0] == rank
    assert actual["layer.alpha"].item() / rank == 2
    if rank > 3:
        down = actual["layer.lora_down.weight"].flatten(1)
        torch.testing.assert_close(down @ down.T, torch.eye(rank), atol=1e-5, rtol=1e-5)
        assert torch.count_nonzero(actual["layer.lora_up.weight"][:, 3:]) == 0


@pytest.mark.parametrize("conv", [False, True])
def test_default_resize_retains_original_merged_algorithm(conv):
    state = adapter(conv)
    old_product = product(state)
    if conv:
        original = resize_lora.extract_conv(old_product.reshape(4, 5, 3, 3), 2, None, None, "cpu", scale=2)
    else:
        original = resize_lora.extract_linear(old_product, 2, None, None, "cpu", scale=2)
    resized, _, _ = resize_lora.resize_lora_model(state, 2, 2, torch.float32, "cpu", None, None, False)
    assert torch.equal(resized["layer.lora_down.weight"], original["lora_down"])
    assert torch.equal(resized["layer.lora_up.weight"], original["lora_up"])
    args = resize_lora.setup_parser().parse_args([])
    assert args.svd_method == "merged" and args.svd_lowrank_niter == 2


@pytest.mark.parametrize("method,param", [("sv_ratio", 10), ("sv_fro", 0.9), ("sv_cumulative", 0.8)])
def test_qr_dynamic_rank_matches_merged(method, param):
    outputs = []
    for svd_method in ("merged", "qr"):
        outputs.append(resize_lora.resize_lora_model(adapter(), 3, 3, torch.float32, "cpu", method, param,
                                                     False, svd_method=svd_method)[0])
    assert outputs[0]["layer.alpha"].item() == outputs[1]["layer.alpha"].item()
    torch.testing.assert_close(product(outputs[0]), product(outputs[1]), atol=1e-5, rtol=1e-5)


def test_unknown_method_is_rejected():
    with pytest.raises(ValueError, match="svd_method"):
        resize_lora.resize_lora_model(adapter(), 2, 2, torch.float32, "cpu", None, None, False, svd_method="typo")
