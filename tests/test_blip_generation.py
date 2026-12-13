"""Small random BLIP components exercise the caption path without external weights."""
from pathlib import Path
import random

import numpy as np
from PIL import Image
import pytest
import torch


@pytest.mark.parametrize("beams", [1, 3])
def test_blip_decoder_cache_preserves_generated_tokens(beams):
    from finetune.blip.med import BertConfig, BertLMHeadModel

    config = BertConfig(vocab_size=32, hidden_size=16, num_attention_heads=4, intermediate_size=32,
                        num_hidden_layers=2, encoder_width=12, add_cross_attention=True, pad_token_id=0)
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.manual_seed(2026)
        decoder = BertLMHeadModel(config).eval()
        tokens = torch.tensor([[2, 8, 12], [2, 14, 16]])
        features = torch.randn(2, 5, 12)
        kwargs = dict(input_ids=tokens, encoder_hidden_states=features, encoder_attention_mask=torch.ones(2, 5),
                      num_beams=beams, max_new_tokens=4, pad_token_id=0, do_sample=False)
        expected = decoder.generate(**kwargs, use_cache=False, return_dict_in_generate=True)
        actual = decoder.generate(**kwargs, use_cache=True, return_dict_in_generate=True)
        assert expected.past_key_values is None
        assert len(actual.past_key_values) == config.num_hidden_layers
        assert actual.past_key_values[0][0].shape[2] == 6
        assert actual.sequences.shape == (2, 7)
        assert torch.equal(actual.sequences[:, :3], tokens)
        assert torch.equal(actual.sequences, expected.sequences)


def test_blip_vision_checkpoint_and_caption_projection(tmp_path):
    from finetune.blip.blip import VisionTransformer, load_checkpoint

    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.manual_seed(37)
        model = torch.nn.Module()
        model.visual_encoder = VisionTransformer(img_size=32, patch_size=8, embed_dim=16, depth=2,
                                                 num_heads=4, drop_path_rate=.1).eval()
        inputs = torch.randn(2, 3, 32, 32)
        features = model.visual_encoder(inputs)
        assert features.shape == (2, 17, 16)
        state = model.state_dict()
        weight = state["visual_encoder.patch_embed.proj.weight"]
        bias = state["visual_encoder.patch_embed.proj.bias"]
        projected = torch.nn.functional.conv2d(inputs, weight, bias, stride=8)
        torch.testing.assert_close(model.visual_encoder.patch_embed(inputs), projected.flatten(2).transpose(1, 2))
        checkpoint = tmp_path / "blip.pth"
        torch.save({"model": state}, checkpoint)
        weight.zero_()
        assert not torch.equal(features, model.visual_encoder(inputs))
        model, info = load_checkpoint(model, str(checkpoint))
        assert not info.missing_keys and not info.unexpected_keys
        torch.testing.assert_close(model.visual_encoder(inputs), features, rtol=0, atol=0)


@pytest.mark.parametrize("workers", [None, 0])
def test_blip_captions_resolve_relative_paths_from_the_caller(tmp_path, monkeypatch, workers):
    from finetune import make_captions
    from finetune.blip import blip
    from library import device_utils

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(device_utils, "get_preferred_device", lambda: torch.device("cpu"))
    images = tmp_path / "data"
    images.mkdir()
    Image.new("RGB", (8, 10), "blue").save(images / "one.png")
    (images / "other.png").write_bytes(b"bad header")
    (tmp_path / "local.pth").touch()

    class Model(torch.nn.Module):
        def generate(self, imgs, **kwargs):
            assert imgs.shape == (1, 3, 384, 384)
            return ["one"]

    def decoder(pretrained, med_config, **kwargs):
        assert Path(pretrained).resolve() == tmp_path / "local.pth"
        assert Path(med_config).resolve() == Path(blip.__file__).with_name("med_config.json").resolve()
        return Model()

    monkeypatch.setattr(blip, "blip_decoder", decoder)
    args = make_captions.setup_parser().parse_args(["data", "--caption_weights", "local.pth", "--batch_size", "2"])
    args.max_data_loader_n_workers = workers
    python_state, numpy_state = random.getstate(), np.random.get_state()
    try:
        with torch.random.fork_rng(devices=[]):
            make_captions.main(args)
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)
    assert Path.cwd() == tmp_path
    assert (images / "one.caption").read_text(encoding="utf-8") == "one\n"
    assert not (images / "other.caption").exists()
