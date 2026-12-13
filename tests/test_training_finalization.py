"""Exercise checkpoint paths without loading any pretrained weights."""
import ast
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]


def test_textual_inversion_partial_sdxl_and_shape_errors_are_atomic():
    from train_textual_inversion import apply_token_embeddings

    clip_l, clip_g = torch.zeros(4, 3), torch.zeros(5, 6)
    ids = [[2, 3], [3, 4]]
    apply_token_embeddings(ids, [None, torch.ones(2, 6)], [clip_l, clip_g])
    assert not clip_l.any()
    assert clip_g.sum() == 12
    with pytest.raises(ValueError, match="num_vectors_per_token"):
        apply_token_embeddings(ids, [torch.ones(2, 3), torch.ones(1, 6)], [clip_l, clip_g])
    assert not clip_l.any()
    with pytest.raises(ValueError, match="width"):
        apply_token_embeddings(ids, [torch.ones(2, 1), None], [clip_l, clip_g])
    apply_token_embeddings([[1]], [torch.ones(3)], [clip_l])
    torch.testing.assert_close(clip_l[1], torch.ones(3))


def test_sdxl_saves_edm2_after_teardown(tmp_path):
    # Run the very end of the real trainer on mock models, including the accelerator cleanup.
    tree = ast.parse((ROOT / "sdxl_train.py").read_text(encoding="utf-8"))
    trainer = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "train")
    index = max(i for i, n in enumerate(trainer.body) if isinstance(n, ast.Assign) and
                any(isinstance(target, ast.Name) and target.id == "is_main_process" for target in n.targets))
    model = Mock(dtype=torch.float32)
    accelerator = Mock(is_main_process=True)
    accelerator.unwrap_model.side_effect = lambda x: x
    args = SimpleNamespace(save_state=False, save_state_on_train_end=False, edm2_loss_weighting=True,
                           save_model_as="safetensors", output_dir=str(tmp_path))
    import os
    ns = dict(args=args, accelerator=accelerator, logger=Mock(), edm2_model=model, block_step=Mock(),
              train_util=Mock(), sdxl_train_util=Mock(), os=os)
    ns["train_util"].get_last_ckpt_name.return_value = "last_edm2.safetensors"
    for name in ("unet", "text_encoder1", "text_encoder2", "src_stable_diffusion_ckpt", "src_diffusers_model_path",
                 "save_stable_diffusion_format", "use_safetensors", "save_dtype", "epoch", "global_step", "vae",
                 "logit_scale", "ckpt_info"):
        ns[name] = Mock()
    exec(compile(ast.Module(trainer.body[index:], type_ignores=[]), "sdxl_trainer_end", "exec"), ns)
    ns["block_step"].close.assert_called_once_with()
    model.save_weights.assert_called_once_with(str(tmp_path / "last_edm2.safetensors"), torch.float32, None)


def test_blip_resizes_google_checkpoint_positions(tmp_path):
    from finetune.blip.vit import VisionTransformer

    model = VisionTransformer(img_size=6, patch_size=2, embed_dim=4, depth=0, num_heads=1)
    original = np.arange(20, dtype=np.float32).reshape(1, 5, 4)
    weights = {"embedding/kernel": np.ones((2, 2, 3, 4)), "embedding/bias": np.zeros(4),
               "cls": np.ones((1, 1, 4)), "Transformer/posembed_input/pos_embedding": original,
               "Transformer/encoder_norm/scale": np.ones(4), "Transformer/encoder_norm/bias": np.zeros(4)}
    np.savez(tmp_path / "small.npz", **weights)
    model.load_pretrained(str(tmp_path / "small.npz"))
    torch.testing.assert_close(model.pos_embed[0, 0], torch.from_numpy(original[0, 0]))
    assert model.pos_embed[0, -1].sum() > 0
