"""Small random BLIP components exercise the caption path without external weights."""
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
