"""EMA operates on compatible plain LoRA parameter trajectories only."""
import math
import os

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from networks.lora_post_hoc_ema import merge_lora_weights_with_post_hoc_ema, sigma_rel_to_gamma


def checkpoint(path, value, dtype=torch.float16, extra=None, alpha=2.0, metadata=None):
    state = {"layer.lora_down.weight": torch.full((2, 3), value, dtype=dtype),
             "layer.lora_up.weight": torch.full((4, 2), value, dtype=dtype),
             "layer.alpha": torch.tensor(alpha)}
    state.update(extra or {})
    save_file(state, str(path), metadata=metadata)
    return str(path)


def merge(paths, output, beta1=0.5, beta2=0.5, sigma_rel=None, no_sort=True):
    merge_lora_weights_with_post_hoc_ema(paths, no_sort, beta1, beta2, sigma_rel, str(output))


def test_fixed_beta_file_roundtrip_dtype_and_metadata(tmp_path):
    paths = [checkpoint(tmp_path / f"{i}.safetensors", v, metadata={"ss_training_comment": str(i), "sshs_model_hash": "old"})
             for i, v in enumerate((0., 2., 6.))]
    output = tmp_path / "ema.safetensors"
    merge(paths, output)
    state = load_file(str(output))
    assert state["layer.lora_down.weight"].dtype == torch.float16
    assert torch.all(state["layer.lora_down.weight"] == 3.5)
    assert torch.all(state["layer.lora_up.weight"] == 3.5)
    assert state["layer.alpha"].item() == 2
    with safe_open(str(output), framework="pt") as f:
        metadata = f.metadata()
    assert metadata["ss_training_comment"] == "2"
    assert len(metadata["sshs_model_hash"]) == 64 and metadata["sshs_model_hash"] != "old"
    assert "parameter" in metadata["ss_post_hoc_ema"]


@pytest.mark.parametrize("key", ["layer.lokr_w1", "layer.lokr_w2", "layer.lokr_w1_a", "layer.dora_scale",
                                "layer.dora_scale.weight", "layer.lora_magnitude_vector.weight", "layer.hada_w1_a"])
@pytest.mark.parametrize("position", [0, 1])
def test_nonlinear_adapters_refused_before_output(tmp_path, key, position):
    paths = [checkpoint(tmp_path / f"{i}.safetensors", float(i),
                        extra={key: torch.ones(2, 2, dtype=torch.float32)} if i == position else None)
             for i in range(2)]
    output = tmp_path / "out.safetensors"
    with pytest.raises(ValueError, match="plain LoRA|LoKr|DoRA"):
        merge(paths, output)
    assert not output.exists()


def test_beta_interpolation_and_sort_order(tmp_path):
    paths = [checkpoint(tmp_path / f"{i}.safetensors", v) for i, v in enumerate((0., 2., 6.))]
    for i, path in enumerate(paths):
        os.utime(path, (1000 + i, 1000 + i))
    reversed_paths = paths[::-1]
    output = tmp_path / "out.safetensors"
    merge(reversed_paths, output, beta1=0.5, beta2=0.75, no_sort=False)
    assert torch.all(load_file(str(output))["layer.lora_up.weight"] == 2.25)
    assert reversed_paths == paths[::-1]  # the caller's list stays intact


def test_power_function_ema_keeps_the_first_checkpoint(tmp_path):
    # gamma=0 gives the running arithmetic mean: beta=(t-1)/t.
    sigma = 1 / math.sqrt(12)
    assert sigma_rel_to_gamma(sigma) == pytest.approx(0, abs=1e-6)
    paths = [checkpoint(tmp_path / f"{i}.safetensors", v, dtype=torch.float32) for i, v in enumerate((0., 3., 9.))]
    output = tmp_path / "out.safetensors"
    merge(paths, output, sigma_rel=sigma)
    torch.testing.assert_close(load_file(str(output))["layer.lora_down.weight"], torch.full((2, 3), 4.))


@pytest.mark.parametrize("fault", ["alpha", "missing", "shape", "nan", "unknown", "incomplete"])
def test_incompatible_checkpoints_do_not_publish_partial_output(tmp_path, fault):
    first = checkpoint(tmp_path / "a.safetensors", 1.)
    second = checkpoint(tmp_path / "b.safetensors", 2.)
    state = load_file(second)
    if fault == "alpha":
        state["layer.alpha"] = torch.tensor(3.)
    elif fault == "missing":
        del state["layer.alpha"]
    elif fault == "shape":
        state["layer.lora_down.weight"] = torch.ones(2, 4)
    elif fault == "nan":
        state["layer.lora_down.weight"][0, 0] = float("nan")
    elif fault == "unknown":
        state["layer.unknown"] = torch.ones(1)
    else:
        del state["layer.lora_up.weight"]
    save_file(state, second)
    output = tmp_path / "out.safetensors"
    with pytest.raises(ValueError):
        merge([first, second], output)
    assert not output.exists()


@pytest.mark.parametrize("sigma", [-0.1, 0, 0.3, float("inf"), float("nan")])
def test_invalid_power_function_sigma(sigma):
    with pytest.raises(ValueError, match="sigma_rel"):
        sigma_rel_to_gamma(sigma)


def test_does_not_overwrite_input(tmp_path):
    first = checkpoint(tmp_path / "a.safetensors", 1.)
    original = (tmp_path / "a.safetensors").read_bytes()
    with pytest.raises(ValueError, match="overwrite"):
        merge([first], first)
    assert (tmp_path / "a.safetensors").read_bytes() == original


@pytest.mark.parametrize("beta", [-1., 1.1, float("nan")])
def test_invalid_decay_is_rejected(tmp_path, beta):
    first = checkpoint(tmp_path / "a.safetensors", 1.)
    with pytest.raises(ValueError, match="beta"):
        merge([first], tmp_path / "out.safetensors", beta1=beta)


def test_single_checkpoint_without_metadata_roundtrips(tmp_path):
    first = checkpoint(tmp_path / "a.safetensors", 1.123, dtype=torch.bfloat16)
    output = tmp_path / "out.safetensors"
    merge([first], output)
    before, after = load_file(first), load_file(str(output))
    for key in before:
        assert before[key].dtype == after[key].dtype and torch.equal(before[key], after[key])
