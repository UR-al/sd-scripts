"""Only exercise the merge-only CLI. No generation, real checkpoint or CUDA requirement."""
import sys
from unittest.mock import Mock

import pytest
import torch
from safetensors.torch import load_file, save_file

import hunyuan_image_minimal_inference as hy


@pytest.mark.parametrize("lycoris", [False, True])
def test_merge_only_skips_prompt_and_vae(tmp_path, monkeypatch, lycoris):
    adapter = tmp_path / "adapter.safetensors"
    save_file({"keep.weight": torch.ones(1), "skip.weight": torch.zeros(1)}, str(adapter))
    out = tmp_path / "out" / "merged.safetensors"
    model = torch.nn.Linear(2, 1)
    loader = Mock(return_value=model)
    monkeypatch.setattr(hy.hunyuan_image_models, "load_hunyuan_image_model", loader)
    monkeypatch.setattr(hy, "synchronize_device", Mock())
    monkeypatch.setattr(hy, "lycoris_available", True)
    factory = Mock(return_value=(Mock(), None))
    monkeypatch.setattr(hy, "create_network_from_weights", factory, raising=False)
    monkeypatch.setattr(hy, "generate", Mock(side_effect=AssertionError("generation not requested")))
    monkeypatch.setattr(hy.hunyuan_image_vae, "load_vae", Mock(side_effect=AssertionError("VAE not needed")))
    monkeypatch.setattr(sys, "argv", ["merge", "--device=cpu", "--dit=stub", "--lora_weight", str(adapter),
                                     "--include_patterns", "keep", "--save_merged_model", str(out)]
                                    + (["--lycoris"] if lycoris else []))
    hy.main()
    assert loader.call_count == 1
    if lycoris:
        assert factory.call_args.kwargs["multiplier"] == 1.0
        assert list(factory.call_args.kwargs["weights_sd"]) == ["keep.weight"]
        factory.return_value[0].merge_to.assert_called_once()
    else:
        assert list(loader.call_args.kwargs["lora_weights_list"][0]) == ["keep.weight"]
        assert loader.call_args.kwargs["lora_multipliers"] in (None, [1.0])
    torch.testing.assert_close(load_file(str(out))["weight"], model.weight)
    assert len(load_file(str(adapter))) == 2


@pytest.mark.parametrize("key", ["--dit", "--lora_weight"])
def test_merge_output_cannot_replace_source(tmp_path, monkeypatch, key):
    paths = {"--dit": tmp_path / "base.safetensors", "--lora_weight": tmp_path / "adapter.safetensors"}
    for path in paths.values():
        path.write_bytes(b"test")
    monkeypatch.setattr(sys, "argv", ["merge", "--device=cpu", "--dit", str(paths["--dit"]),
                                     "--lora_weight", str(paths["--lora_weight"]), "--save_merged_model", str(paths[key])])
    with pytest.raises(ValueError, match="input"):
        hy.main()
    assert paths[key].read_bytes() == b"test"
