"""CPU checks of layer-specific token IDs, weights and training. No model files or external data."""
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

import train_textual_inversion_XTI as xti


def test_xti_expands_only_whole_placeholders_across_layers_and_chunks():
    ids = torch.tensor([[[1, 2, 5, 6], [7, 3, 5, 4]], [[6, 2, 4, 0], [4, 5, 6, 0]]])
    rows = xti.layer_input_ids(ids, [5, 6], list(range(7, 39)))
    assert rows.shape == (16, 2, 2, 4)
    for layer, row in enumerate(rows):
        expected = ids.clone()
        expected[ids == 5] = 7 + layer * 2
        expected[ids == 6] = 8 + layer * 2
        assert torch.equal(row, expected)
    with pytest.raises(ValueError, match="contiguous"):
        xti.layer_input_ids(ids, [5, 6], [1] * 32)


@pytest.mark.parametrize("ext", ["safetensors", "pt", "ckpt"])
def test_xti_saves_and_reloads_all_layers_in_order(tmp_path, ext):
    path = tmp_path / f"embedding.{ext}"
    expected = torch.arange(32 * 5).reshape(32, 5).float()
    xti.save_weights(path, expected, torch.bfloat16)
    torch.testing.assert_close(xti.load_weights(path), expected.bfloat16())


def test_xti_rejects_missing_or_inconsistent_layers(tmp_path):
    path = tmp_path / "bad.pt"
    data = {f"unknown{i}": torch.ones(1, 3) for i in range(16)}
    torch.save(data, path)
    with pytest.raises(ValueError, match="XTI"):
        xti.load_weights(path)
    xti.save_weights(path, torch.ones(32, 3), None)
    data = torch.load(path, weights_only=True)
    data["MID"] = torch.ones(1, 3)
    torch.save(data, path)
    with pytest.raises(ValueError, match="XTI"):
        xti.load_weights(path)


class Tokenizer:
    model_max_length = 4
    pad_token_id = eos_token_id = 0
    bos_token_id = 1

    def __call__(self, text):
        return SimpleNamespace(input_ids=[1, *[int(v) for v in text.split()], 0])

    def __init__(self):
        self.table = {str(i): i for i in range(8)}

    def __len__(self):
        return len(self.table)

    def add_tokens(self, values):
        before = len(self)
        for key in values:
            self.table.setdefault(key, len(self.table))
        return len(self) - before

    def convert_tokens_to_ids(self, names):
        return [self.table[key] for key in names]

    def encode(self, value, **kwargs):
        return [2, 3]


@pytest.mark.parametrize("cfg", [False, True])
def test_xti_preview_uses_layer_embeddings_with_guidance_and_chunks(monkeypatch, cfg):
    import library.lpw_stable_diffusion as lpw
    pipe = SimpleNamespace(tokenizer=Tokenizer(), text_encoder=lambda ids: (ids.float().unsqueeze(-1),),
                           custom_clip_skip=None, device=torch.device("cpu"))
    monkeypatch.setattr(xti.train_util, "StableDiffusionLongPromptWeightingPipeline", lambda **kwargs: pipe)
    placeholders, layers = [5, 6], list(range(7, 39))
    xti.sample_pipeline(placeholders, layers)
    encode = lpw.StableDiffusionLongPromptWeightingPipeline._encode_prompt
    values = encode(pipe, ["5 6 5", "2 3 4"], pipe.device, 2, cfg, ["2 3", "6"], 2)
    assert values.shape == (16, 8 if cfg else 4, 8, 1)
    for layer, states in enumerate(values):
        ids = states[..., 0]
        if cfg:
            torch.testing.assert_close(ids[:2, 1], torch.full((2,), 2.))
            torch.testing.assert_close(ids[2:4, 1], torch.full((2,), 8. + 2 * layer))
        torch.testing.assert_close(ids[-4:-2, [1, 5]], torch.full((2, 2), 7. + 2 * layer))
        torch.testing.assert_close(ids[-2:, 1], torch.full((2,), 2.))


OPTIMIZERS = ["AdamW", "LoraEasyCustomOptimizer.radam_schedulefree.RAdamScheduleFree",
              "LoraEasyCustomOptimizer.adamw_schedulefree_plus.AdamWScheduleFreePlus"]


class TinyDataset:
    num_train_images = 2
    num_reg_images = 0

    def __len__(self):
        return 2

    def __getitem__(self, i):
        return dict(input_ids_list=[torch.tensor([[[1, 8, 9, 0]]])], latents=torch.zeros(1, 4, 2, 2),
                    loss_weights=torch.ones(1))

    def nothing(self, *args, **kwargs):
        pass

    add_replacement = set_max_train_steps = set_current_epoch = set_current_step = set_current_strategies = nothing
    attach_epoch_value = nothing


@pytest.mark.parametrize("optimizer", OPTIMIZERS)
def test_xti_end_to_end_one_cpu_update(monkeypatch, tmp_path, optimizer):
    from transformers import CLIPTextConfig, CLIPTextModel
    from library import strategy_sd, strategy_base, original_unet
    from accelerate import Accelerator

    tokenizer = Tokenizer()
    monkeypatch.setattr(strategy_sd.SdTokenizeStrategy, "_load_tokenizer", lambda *a, **kw: tokenizer)
    for cls in (strategy_base.TokenizeStrategy, strategy_base.LatentsCachingStrategy, strategy_base.TextEncodingStrategy):
        monkeypatch.setattr(cls, "_strategy", None)
    monkeypatch.setattr(xti, "setup_logging", Mock())
    monkeypatch.setattr(xti.train_util, "prepare_accelerator", lambda args: Accelerator(cpu=True, gradient_accumulation_steps=2))
    clip = CLIPTextModel(CLIPTextConfig(vocab_size=8, hidden_size=8, intermediate_size=16, num_attention_heads=2,
                                       num_hidden_layers=1, max_position_embeddings=4, eos_token_id=0, pad_token_id=0))
    original = clip.get_input_embeddings().weight.detach().clone()
    unet = torch.nn.Module()
    original_forward = original_unet.UNet2DConditionModel.forward

    def forward(self, latents, step, encoder_hidden_states):
        assert encoder_hidden_states.shape == (16, 1, 4, 8)
        return SimpleNamespace(sample=latents + encoder_hidden_states[:, :, 1:3, 0].mean())

    monkeypatch.setattr(xti, "unet_forward_XTI", forward)
    monkeypatch.setattr(xti.train_util, "replace_unet_modules", Mock())
    monkeypatch.setattr(xti.train_util, "load_target_model", lambda *a: (clip, torch.nn.Module(), unet, None))
    monkeypatch.setattr(xti.config_util, "generate_dreambooth_subsets_config_by_subdirs", lambda *a: [])
    monkeypatch.setattr(xti.BlueprintGenerator, "generate", lambda *a, **kw: SimpleNamespace(dataset_group=None))
    monkeypatch.setattr(xti.config_util, "generate_dataset_group_by_blueprint", lambda *a: (TinyDataset(), None))
    args = xti.setup_parser().parse_args(["--token_string=xyz", "--init_word=seed", "--num_vectors_per_token=2",
                                          "--max_train_steps=1", "--gradient_accumulation_steps=2",
                                          "--max_data_loader_n_workers=0", "--optimizer_type=" + optimizer, "--seed=15",
                                          "--optimizer_args", "weight_decay=0.1",
                                          "--output_name=demo", "--output_dir", str(tmp_path)])
    if optimizer.endswith("Plus"):
        args.learning_rate = 1.
    elif optimizer != "AdamW":
        args.learning_rate = 0.01
        args.optimizer_args.extend(["silent_sgd_phase=False", "state_storage_dtype=float32"])
    xti.train(args)
    assert original_unet.UNet2DConditionModel.forward is original_forward
    learned = xti.load_weights(tmp_path / "demo.pt")
    assert learned.shape == (32, 8) and torch.isfinite(learned).all()
    baseline = original[2:4].repeat(16, 1)
    assert (learned - baseline).abs().amax(dim=1).gt(0).all()
    torch.testing.assert_close(clip.get_input_embeddings().weight[:8], original, rtol=0, atol=0)


@pytest.mark.parametrize("sdxl", [False, True])
@pytest.mark.parametrize("optimizer", OPTIMIZERS)
def test_standard_and_sdxl_ti_one_update_with_frozen_prefix(monkeypatch, tmp_path, sdxl, optimizer):
    from accelerate import Accelerator
    from transformers import CLIPTextConfig, CLIPTextModel, CLIPTextModelWithProjection
    import train_textual_inversion as ti
    import sdxl_train_textual_inversion as xl
    from library import strategy_sd, strategy_sdxl, strategy_base

    count = 2 if sdxl else 1
    monkeypatch.setattr(strategy_sd.SdTokenizeStrategy, "_load_tokenizer", lambda *a, **kw: Tokenizer())
    monkeypatch.setattr(strategy_sdxl.SdxlTokenizeStrategy, "_load_tokenizer", lambda *a, **kw: Tokenizer())
    for cls in (strategy_base.TokenizeStrategy, strategy_base.LatentsCachingStrategy, strategy_base.TextEncodingStrategy):
        monkeypatch.setattr(cls, "_strategy", None)
    monkeypatch.setattr(ti, "setup_logging", Mock())
    accelerator = Accelerator(cpu=True, gradient_accumulation_steps=2)
    tracker = Mock(wraps=accelerator.clip_grad_norm_)
    monkeypatch.setattr(accelerator, "clip_grad_norm_", tracker)
    monkeypatch.setattr(ti.train_util, "prepare_accelerator", lambda args: accelerator)
    models = []
    for i in range(count):
        cfg = CLIPTextConfig(vocab_size=8, hidden_size=8, intermediate_size=16, num_attention_heads=2,
                             num_hidden_layers=12 if sdxl and not i else 2, max_position_embeddings=4,
                             projection_dim=8, eos_token_id=0, pad_token_id=0)
        models.append((CLIPTextModelWithProjection if i else CLIPTextModel)(cfg))
    frozen = [m.get_input_embeddings().weight.detach().clone() for m in models]

    class Unet(torch.nn.Module):
        def forward(self, latents, step, text, vector=None, encoder_attention_mask=None):
            if sdxl:
                assert text.shape == (1, 4, 16)
                assert encoder_attention_mask.tolist() == [[1, 1, 1, 0]]
                return latents + vector.mean() + text[:, 1:3, ::8].mean()
            return SimpleNamespace(sample=latents + text[:, 1:3, 0].mean())

    class Dataset(TinyDataset):
        def __getitem__(self, i):
            item = super().__getitem__(i)
            item["masks"] = None
            item["input_ids_list"] *= count
            item["attn_mask_list"] = [torch.tensor([[[1, 1, 1, 0]]])] * count
            for name in ("target_sizes_hw", "original_sizes_hw", "crop_top_lefts"):
                item[name] = torch.tensor([[64, 64]])
            return item

        verify_bucket_reso_steps = TinyDataset.nothing

    trainer = xl.SdxlTextualInversionTrainer() if sdxl else ti.TextualInversionTrainer()
    monkeypatch.setattr(trainer, "sample_images", Mock())
    vae = torch.nn.Module()
    vae.set_use_memory_efficient_attention_xformers = Mock()
    monkeypatch.setattr(trainer, "load_target_model", lambda *a: ("tiny", models, vae, Unet()))
    monkeypatch.setattr(ti.train_util, "replace_unet_modules", Mock())
    monkeypatch.setattr(ti.train_util, "load_arbitrary_dataset", lambda *a: Dataset())
    args = (xl if sdxl else ti).setup_parser().parse_args([
        "--dataset_class=offline", "--token_string=xyz", "--init_word=seed", "--num_vectors_per_token=2",
        "--max_train_steps=1", "--gradient_accumulation_steps=2", "--max_grad_norm=1", "--resolution=64",
        "--max_data_loader_n_workers=0", "--optimizer_type=" + optimizer, "--seed=15", "--output_name=demo",
        "--optimizer_args", "weight_decay=0.1",
        "--output_dir", str(tmp_path), "--save_model_as=safetensors",
    ])
    if optimizer.endswith("Plus"):
        args.learning_rate = 1.
    elif optimizer != "AdamW":
        args.learning_rate = 0.01
        args.optimizer_args.extend(["silent_sgd_phase=False", "state_storage_dtype=float32"])
    trainer.train(args)
    learned = trainer.load_weights(tmp_path / "demo.safetensors")
    assert len(learned) == count
    assert tracker.call_count == 1 and len(tracker.call_args.args[0]) == count
    for model, original, update in zip(models, frozen, learned):
        torch.testing.assert_close(model.get_input_embeddings().weight[:8], original, rtol=0, atol=0)
        assert torch.isfinite(update).all()
        assert (update - original[2:4]).abs().amax(dim=1).gt(0).all()
