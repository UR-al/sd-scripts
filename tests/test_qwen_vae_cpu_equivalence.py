"""Real-weight CPU integration test. Missing local weights are an explicit skip."""
import os
from pathlib import Path
import tomllib
from types import SimpleNamespace

import pytest
import torch

from library import anima_train_utils
from library.qwen_image_autoencoder_kl import AutoencoderKLQwenImage
from library.qwen_image_autoencoder_kl_2d import AutoencoderKLQwenImage2D, convert_3d_state_dict_to_2d


@pytest.fixture(scope="module")
def real_vaes():
    vae_path = os.environ.get("QWEN_IMAGE_VAE_TEST_PATH")
    if not vae_path:
        config = Path(__file__).resolve().parents[3] / "config_anima29.toml"
        if not config.is_file():
            pytest.skip("Set QWEN_IMAGE_VAE_TEST_PATH or provide config_anima29.toml")
        vae_path = tomllib.loads(config.read_text(encoding="utf-8-sig")).get("vae")
    if not vae_path or not Path(vae_path).is_file():
        pytest.skip(f"Real Qwen-Image VAE weights missing: {vae_path}")
    args = SimpleNamespace(vae=vae_path, vae_chunk_size=None, vae_disable_cache=False)
    # Absence of the flag must retain the old loader, including older callers.
    vae_3d = anima_train_utils.load_qwen_image_vae(args, device="cpu").float().eval()
    assert isinstance(vae_3d, AutoencoderKLQwenImage)
    args.qwen_image_vae_2d = True
    vae_2d = anima_train_utils.load_qwen_image_vae(args, device="cpu").float().eval()
    assert isinstance(vae_2d, AutoencoderKLQwenImage2D)
    return vae_3d, vae_2d


@pytest.mark.parametrize("height,width,chunk_size", [(256, 384, None), (512, 128, 16)])
def test_real_weights_encode_and_decode_match_on_cpu(real_vaes, height, width, chunk_size):
    vae_3d, vae_2d = real_vaes
    pixels = torch.rand(1, 3, height, width, generator=torch.Generator().manual_seed(42)) * 2 - 1
    with torch.inference_mode():
        vae_3d.disable_spatial_chunking()
        baseline_latents = vae_3d.encode_pixels_to_latents(pixels)
        baseline_pixels = vae_3d.decode_to_pixels(baseline_latents)
        for vae in (vae_3d, vae_2d):
            if chunk_size is not None:
                vae.enable_spatial_chunking(chunk_size)
            else:
                vae.disable_spatial_chunking()
            latents = vae.encode_pixels_to_latents(pixels)
            decoded = vae.decode_to_pixels(baseline_latents)
            torch.testing.assert_close(latents, baseline_latents, atol=2e-4, rtol=2e-4)
            torch.testing.assert_close(decoded, baseline_pixels, atol=3e-4, rtol=3e-4)
            print(f"{type(vae).__name__} {height}x{width} chunk={chunk_size}: "
                  f"latent max error={(latents-baseline_latents).abs().max().item():.3g}, "
                  f"decode max error={(decoded-baseline_pixels).abs().max().item():.3g}")


@pytest.mark.parametrize("fp32_unnormalize", [False, True])
@pytest.mark.parametrize("frames", [False, True])
def test_fork_decode_precision_option_and_shapes(fp32_unnormalize, frames):
    kwargs = dict(base_dim=4, z_dim=2, dim_mult=[1, 2], num_res_blocks=1,
                  temperal_downsample=[False], latents_mean=[0.12345, -0.56789], latents_std=[1.23456, 2.34567])
    torch.manual_seed(3)
    vae_3d = AutoencoderKLQwenImage(**kwargs).eval().to(torch.bfloat16)
    vae_2d = AutoencoderKLQwenImage2D(**kwargs).eval().to(torch.bfloat16)
    vae_2d.load_state_dict(convert_3d_state_dict_to_2d(vae_3d.state_dict()), strict=True)
    latents = torch.randn(1, 2, 8, 8)
    if frames:
        latents = latents.unsqueeze(2)
    with torch.inference_mode():
        a = vae_3d.decode_to_pixels(latents, fp32_unnormalize=fp32_unnormalize)
        b = vae_2d.decode_to_pixels(latents, fp32_unnormalize=fp32_unnormalize)
    torch.testing.assert_close(a, b, atol=0, rtol=0)


def test_2d_vae_rejects_video():
    vae = AutoencoderKLQwenImage2D(base_dim=4, z_dim=2, dim_mult=[1], num_res_blocks=1)
    with pytest.raises(ValueError, match="image-only"):
        vae.encode(torch.zeros(1, 3, 2, 8, 8))


def test_2d_option_is_opt_in():
    from anima_train_network import setup_parser
    parser = setup_parser()
    assert parser.parse_args([]).qwen_image_vae_2d is False
    assert parser.parse_args(["--qwen_image_vae_2d"]).qwen_image_vae_2d is True
