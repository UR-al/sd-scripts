"""Offline cache and text encoder checks with tiny random tensors only."""
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from transformers import T5Config, T5EncoderModel

from library import strategy_base, strategy_flux, strategy_sd3, strategy_sdxl


@pytest.mark.parametrize("activation", [None, "quick_gelu", "gelu"])
def test_flux_clip_l_activation_and_shape_without_weights(activation, monkeypatch):
    from library import flux_utils
    monkeypatch.setattr(flux_utils.CLIPTextModel, "load_state_dict", lambda *args, **kwargs: None)
    kwargs = {"activation": activation} if activation else {}
    clip = flux_utils.load_clip_l(None, torch.float32, "cpu", state_dict={}, **kwargs)
    assert all(p.is_meta for p in clip.parameters())
    assert len(clip.text_model.encoder.layers) == 12 and clip.config.hidden_size == 768
    assert clip.config.eos_token_id == 2 and clip.config.max_position_embeddings == 77
    x = torch.tensor([-1.2, 0.5, 2.0])
    expected = x * (x * 1.702).sigmoid() if activation == "quick_gelu" else torch.nn.functional.gelu(x)
    torch.testing.assert_close(clip.text_model.encoder.layers[0].mlp.activation_fn(x), expected)


def test_flux_trainers_isolate_clip_l_caches_even_when_skipping_checks():
    import flux_train
    import flux_train_control_net
    import flux_train_network
    from library import flux_utils
    for script in (flux_train, flux_train_control_net, flux_train_network):
        parser = script.setup_parser()
        legacy = parser.parse_args([])
        assert legacy.flux_clip_l_activation == "gelu"
        new = parser.parse_args(["--flux_clip_l_activation=quick_gelu", "--skip_cache_check"])
        factory = strategy_flux.FluxTextEncoderOutputsCachingStrategy.from_args
        assert factory(legacy).get_outputs_npz_path("a.jpg") == "a_flux_te.npz"
        assert factory(new).get_outputs_npz_path("a.jpg") == "a_flux_te_quick_gelu.npz"
    with pytest.raises(ValueError, match="activation"):
        flux_utils.load_clip_l(None, torch.float32, "cpu", state_dict={}, activation="bad")


@pytest.mark.parametrize("kind", ["flux", "sd3"])
@pytest.mark.parametrize("attention", [False, True])
def test_t5_only_needs_last_hidden_state(kind, attention):
    cfg = T5Config(vocab_size=16, d_model=8, d_ff=16, d_kv=4, num_heads=2, num_layers=2, dropout_rate=0)
    model = T5EncoderModel(cfg).eval()
    ids = torch.tensor([[1, 2, 3, 0], [5, 6, 0, 0]])
    mask = ids.ne(0).long()
    reference = model(ids, mask if attention else None, output_hidden_states=True).last_hidden_state
    seen = []
    model.register_forward_hook(lambda _mod, _args, outputs: seen.append(len(outputs)))
    if kind == "flux":
        encoder = strategy_flux.FluxTextEncodingStrategy(apply_t5_attn_mask=attention)
        result = encoder.encode_tokens(None, [None, model], [None, ids, mask])
    else:
        encoder = strategy_sd3.Sd3TextEncodingStrategy(apply_t5_attn_mask=attention)
        result = encoder.encode_tokens(None, [None, None, model], [None, None, ids, None, None, mask])
    torch.testing.assert_close(result[1], reference, atol=0, rtol=0)
    torch.testing.assert_close(result[-1], mask)
    param = model.get_input_embeddings().weight
    (ref_grad,) = torch.autograd.grad(reference.sum(), param)
    (actual_grad,) = torch.autograd.grad(result[1].sum(), param)
    torch.testing.assert_close(actual_grad, ref_grad, rtol=0, atol=0)
    assert seen == [1]


def test_weighted_sdxl_cache_reopens_without_masks_and_never_as_unweighted(tmp_path):
    path = str(tmp_path / "fixture_te_outputs.npz")
    info = SimpleNamespace(caption="(red:1.2)", text_encoder_outputs_npz=path)
    tokenizer = Mock()
    tokenizer.tokenize_with_weights.return_value = ([], [])
    encoder = Mock()
    encoder.encode_tokens_with_weights.return_value = [torch.randn(1, 3, 2), torch.randn(1, 3, 4), torch.randn(1, 4)]
    strategy = strategy_sdxl.SdxlTextEncoderOutputsCachingStrategy(True, 1, False, is_weighted=True)
    strategy.cache_batch_outputs(tokenizer, [], encoder, [info])
    assert strategy.is_disk_cached_outputs_expected(path)
    assert len(strategy.load_outputs_npz(path)) == 3
    for use_mask in (False, True):
        plain = strategy_sdxl.SdxlTextEncoderOutputsCachingStrategy(True, 1, False, use_attention_mask=use_mask)
        assert not plain.is_disk_cached_outputs_expected(path)


@pytest.mark.parametrize("kind", ["sdxl", "flux"])
def test_standalone_te_tool_uses_training_cache_format(monkeypatch, kind):
    from tools import cache_text_encoder_outputs as tool

    opts = ["--" + kind, "--dataset_class=offline", "--text_encoder_batch_size=3",
            "--cache_text_encoder_outputs_dtype=bf16", "--max_data_loader_n_workers=0"]
    opts += ["--weighted_captions"] if kind == "sdxl" else ["--t5xxl_dtype=bf16", "--flux_clip_l_activation=quick_gelu"]
    args = tool.setup_parser().parse_args(opts)
    dataset = Mock()
    accelerator = Mock(device="cpu", autocast=nullcontext)
    monkeypatch.setattr(tool, "setup_logging", Mock())
    monkeypatch.setattr(tool, "set_tokenize_strategy", Mock())
    monkeypatch.setattr(tool.train_util, "args_set_seed", Mock())
    monkeypatch.setattr(tool.train_util, "load_arbitrary_dataset", lambda args: dataset)
    monkeypatch.setattr(tool.train_util, "prepare_accelerator", lambda args: accelerator)
    for cls in (strategy_base.TextEncodingStrategy, strategy_base.TextEncoderOutputsCachingStrategy):
        monkeypatch.setattr(cls, "_strategy", None)
    clip = torch.nn.Linear(2, 2)
    other = T5EncoderModel(T5Config(vocab_size=16, d_model=8, d_ff=16, num_heads=2, num_layers=1))
    monkeypatch.setattr(tool.sdxl_train_util, "load_target_model", lambda *a: (None, clip, other, None, None, None, None))
    load_clip = Mock(return_value=clip)
    monkeypatch.setattr(tool.flux_utils, "load_clip_l", load_clip)
    monkeypatch.setattr(tool.flux_utils, "load_t5xxl", lambda *a, **kw: other)
    tool.cache_to_disk(args)
    dataset.new_cache_text_encoder_outputs.assert_called_once_with([clip, other], accelerator)
    strategy = strategy_base.TextEncoderOutputsCachingStrategy.get_strategy()
    assert strategy.cache_dtype == "bf16" and strategy.batch_size == 3
    assert strategy.cache_to_disk and bool(strategy.is_weighted) == (kind == "sdxl")
    if kind == "flux":
        assert other.dtype == torch.bfloat16
        assert load_clip.call_args.kwargs["activation"] == "quick_gelu"
        assert strategy.get_outputs_npz_path("a.png") == "a_flux_te_quick_gelu.npz"
    assert not clip.training and not other.training
    accelerator.wait_for_everyone.assert_called_once()


@pytest.mark.parametrize("length,schnell,expected", [(None, True, 256), (None, False, 512), (42, False, 42)])
def test_flux_tool_selects_tokens_without_loading_a_checkpoint_when_overridden(monkeypatch, length, schnell, expected):
    from tools import cache_latents as tool

    args = tool.setup_parser().parse_args(["--flux"])
    args.t5xxl_max_token_length = length
    analyze = Mock(return_value=(False, schnell, (19, 38), []))
    monkeypatch.setattr(tool.flux_utils, "analyze_checkpoint_state", analyze)
    monkeypatch.setattr(strategy_base.TokenizeStrategy, "_strategy", None)
    monkeypatch.setattr(strategy_flux, "FluxTokenizeStrategy", lambda n, _: n)
    assert tool.set_tokenize_strategy(False, False, True, args) == expected
    assert analyze.call_count == int(length is None)


def test_shared_fp8_weight_preparation_never_downcasts_embedding_or_norms():
    from library import flux_utils

    model = T5EncoderModel(T5Config(vocab_size=16, d_model=8, d_ff=16, num_heads=2, num_layers=1,
                                     feed_forward_proj="gated-gelu"))
    flux_utils.prepare_t5xxl_fp8(model, torch.float8_e4m3fn, torch.bfloat16)
    assert flux_utils.get_t5xxl_actual_dtype(model) == torch.float8_e4m3fn
    assert model.get_input_embeddings().weight.dtype == torch.bfloat16
    assert model.encoder.final_layer_norm.weight.dtype == torch.bfloat16
    gated = model.encoder.block[0].layer[1].DenseReluDense
    first_forward = gated.forward
    flux_utils.prepare_t5xxl_fp8(model, torch.float8_e4m3fn, torch.bfloat16)
    assert first_forward is gated.forward


@pytest.mark.parametrize("with_masks", [True, False])
def test_legacy_sd3_cache_consumes_batched_tokens_and_current_masks(with_masks):
    from library import train_util

    def clip(ids, mask, output_hidden_states):
        t = ids.float().unsqueeze(-1)
        class Output:
            hidden_states = [t, None]

            def __getitem__(self, index):
                return t[:, 0, :]
        return Output()

    clip.device = torch.device("cpu")
    t5 = T5EncoderModel(T5Config(vocab_size=16, d_model=8, d_ff=16, num_heads=2, num_layers=1))
    infos = [SimpleNamespace(), SimpleNamespace()]
    token_rows = (torch.tensor([[2, 3]]), torch.tensor([[4, 5]]))
    tokens = [token_rows] * 3
    if with_masks:
        tokens += [(torch.ones(1, 2), torch.ones(1, 2))] * 3
    train_util.cache_batch_text_encoder_outputs_sd3(infos, None, [clip, clip, t5], None, False, tokens, torch.float32)
    assert infos[0].text_encoder_outputs1.shape == (2, 2)
    assert infos[1].text_encoder_outputs2.shape == (2, 8)
    torch.testing.assert_close(infos[1].text_encoder_pool2, torch.tensor([4., 4.]))


def test_hunyuan_double_stream_checkpoint_offload_preserves_gradients():
    from library.hunyuan_image_modules import MMDoubleStreamBlock

    block = MMDoubleStreamBlock(8, 2, 2).train()
    block.enable_gradient_checkpointing(cpu_offload=True)
    block._forward = lambda img, txt, vec, freqs, params: (img * vec, txt + vec)
    a, b, c = [torch.randn(2, 8, requires_grad=True) for _ in range(3)]
    out1, out2 = block(a, b, c)
    (out1 + out2).sum().backward()
    torch.testing.assert_close(a.grad, c.detach())
    torch.testing.assert_close(c.grad, a.detach() + 1)
