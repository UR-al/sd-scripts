"""Tiny CPU layers, no tokenizer, pretrained model or other external resources."""
import importlib

import pytest
import torch


@pytest.mark.parametrize("module,cls", [
    ("library.anima_vae", "ResidualBlock"),
    ("library.qwen_image_autoencoder_kl", "QwenImageResidualBlock"),
])
def test_fresh_vae_cache_begins_at_zero_unless_the_caller_supplies_an_index(module, cls):
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.manual_seed(5)
        block = getattr(importlib.import_module(module), cls)(4, 4).eval()
        x = torch.randn(1, 4, 2, 4, 4)
        result = block(x, feat_cache=[None, None])
        torch.testing.assert_close(block(x, feat_cache=[None, None]), result)
        cache, index = [None] * 3, [1]
        torch.testing.assert_close(block(x, feat_cache=cache, feat_idx=index), result)
        assert index == [3]
        assert cache[0] is None and all(t is not None for t in cache[1:])


@pytest.mark.parametrize("mode", ["text", "multimodal"])
def test_blip_checkpoint_replays_with_the_correct_layer_inputs(mode):
    from finetune.blip.med import BertConfig, BertEncoder

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(27)
        cfg = BertConfig(num_hidden_layers=2, hidden_size=8, intermediate_size=12, num_attention_heads=2,
                         hidden_dropout_prob=0, attention_probs_dropout_prob=0)
        cfg.add_cross_attention = mode == "multimodal"
        cfg.encoder_width = 8
        model = BertEncoder(cfg).train()
        x = torch.randn(2, 4, 8, requires_grad=True)
        image = torch.randn(2, 3, 8)
        history = tuple((torch.randn(2, 2, i, 4), torch.randn(2, 2, i, 4)) for i in (1, 2))
        params = (x, *model.parameters())

        def compute(checkpoint):
            model.gradient_checkpointing = checkpoint
            y = model(x, encoder_hidden_states=image, past_key_values=history, mode=mode).last_hidden_state
            return y, torch.autograd.grad(y[..., 2].sum(), params)

        reference, grads = compute(False)
        output, checked_grads = compute(True)
        torch.testing.assert_close(output, reference)
        torch.testing.assert_close(checked_grads, grads)
