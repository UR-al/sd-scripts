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
