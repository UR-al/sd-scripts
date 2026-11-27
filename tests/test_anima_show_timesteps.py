"""CPU preview follows the fork's actual samplers without loading DiT/TE/VAE."""
import json
import os
import subprocess
import sys

import pytest
import torch

from anima_train_network import setup_parser
from library import anima_train_utils, flux_train_utils, sd3_train_utils, timestep_presets
from library.adaptive_timestep_sampler import AdaptiveTimestepManager


def args_for(*options):
    return setup_parser().parse_args(["--show_timesteps", "console", "--show_timesteps_resolution", "32,48", *options])


@pytest.mark.parametrize("mode,scale", [("uniform", "1"), ("sigmoid", "content"), ("sigmoid", "style"),
                                        ("shift", "1.5"), ("flux_shift", "1"), ("sigma", "1")])
def test_preview_uses_training_sampler(mode, scale):
    args = args_for("--timestep_sampling", mode, "--sigmoid_scale", scale, "--discrete_flow_shift", "3")
    sample, _, _ = anima_train_utils.build_timestep_preview(args)
    scheduler = sd3_train_utils.FlowMatchEulerDiscreteScheduler(num_train_timesteps=1000, shift=3)
    latents = torch.zeros(32, 16, 4, 6)
    torch.manual_seed(19)
    expected = flux_train_utils.get_noisy_model_input_and_timesteps(
        args, scheduler, latents, torch.ones_like(latents), "cpu", torch.float32, is_train=True)[1]
    torch.manual_seed(19)
    torch.testing.assert_close(sample(32), expected, atol=0, rtol=0)


def test_preview_scale_resume_uses_requested_epoch():
    args = args_for("--timestep_sampling", "sigmoid", "--sigmoid_scale", "content", "--scale_resume", "2",
                    "--max_train_epochs", "3", "--show_timesteps_epoch", "4")
    sample, _, header = anima_train_utils.build_timestep_preview(args)
    assert timestep_presets.active_sigmoid_preset(args) == "style"
    assert "epoch=4" in header and "style" in header
    torch.manual_seed(2)
    ts = sample(1024) / 1000
    assert float((ts < 0.3).float().mean()) > 0.5


def test_adaptive_preview_uses_saved_sampler_and_range(tmp_path):
    args = args_for("--adaptive_timestep_sampling", "--min_timestep", "200", "--max_timestep", "400",
                    "--resume", str(tmp_path), "--antithetic_timestep_sampling")
    manager = AdaptiveTimestepManager(device=torch.device("cpu"), model_type="flow_matching",
                                      min_timestep=200, max_timestep=400, hidden_channels=8, hidden_depth=1)
    manager.sample_timesteps(torch.zeros(1, 16, 4, 6), 1000)
    state = manager.state_dict()
    serializable = {k: v for k, v in state.items() if k != "optimizer"}
    serializable["sampler_network"] = {k: v.tolist() for k, v in state["sampler_network"].items()}
    (tmp_path / "adaptive_sampler_state.json").write_text(json.dumps(serializable), encoding="utf-8")
    sample, _, header = anima_train_utils.build_timestep_preview(args)
    torch.manual_seed(18)
    expected = manager.sample_timesteps(torch.zeros(32, 16, 4, 6), 1000).float()
    torch.manual_seed(18)
    actual = sample(32)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    assert actual.min() >= 200 and actual.max() < 400
    assert "restored" in header and "zero latents" in header


def test_preview_loss_weighting_includes_fork_min_snr():
    from library.custom_train_functions import apply_snr_weight_for_flow_matching
    args = args_for("--weighting_scheme", "cosmap", "--min_snr_gamma", "5")
    _, weighting, _ = anima_train_utils.build_timestep_preview(args)
    ts = torch.tensor([100., 300., 800.])
    expected = anima_train_utils.compute_loss_weighting_for_anima("cosmap", ts / 1000)
    expected = apply_snr_weight_for_flow_matching(expected, ts / 1000, 5, soft=False)
    torch.testing.assert_close(weighting(ts), expected)


def test_console_preview_exits_without_model_paths():
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1")
    result = subprocess.run([sys.executable, "anima_train_network.py", "--show_timesteps", "console",
                             "--show_timesteps_resolution", "32", "--show_timesteps_samples", "64",
                             "--timestep_sampling", "sigmoid", "--sigmoid_scale", "style"],
                            env=env, capture_output=True, text=True, timeout=90)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "Sampled timesteps" in result.stdout and "Sampled loss weighting" in result.stdout


@pytest.mark.parametrize("resolution", ["0", "-32", "7", "32,", "32,48,64"])
def test_preview_rejects_invalid_resolution(resolution):
    args = args_for("--show_timesteps_resolution", resolution)
    with pytest.raises(ValueError, match="resolution"):
        anima_train_utils.build_timestep_preview(args)


@pytest.mark.parametrize("options", [("--ileco",), ("--addift",),
                                     ("--network_args", "tsm_grouped_accumulation=true")])
def test_preview_does_not_misrepresent_separate_training_paths(options):
    with pytest.raises(ValueError, match="sampling paths|routing plan"):
        anima_train_utils.build_timestep_preview(args_for(*options))


@pytest.mark.parametrize("stream_fp32", [False, True])
@pytest.mark.parametrize("mixed_precision", ["fp16", "bf16"])
def test_preview_uses_float32_on_cpu(stream_fp32, mixed_precision):
    options = ["--mixed_precision", mixed_precision] + (["--anima_stream_fp32"] if stream_fp32 else [])
    sample, _, _ = anima_train_utils.build_timestep_preview(args_for(*options))
    timesteps = sample(8)
    assert timesteps.dtype == torch.float32
    assert timesteps.device.type == "cpu"


@pytest.mark.parametrize("mixed_precision", ["fp16", "bf16"])
def test_adaptive_preview_supports_mixed_precision_on_cpu(mixed_precision):
    sample, _, _ = anima_train_utils.build_timestep_preview(
        args_for("--adaptive_timestep_sampling", "--mixed_precision", mixed_precision))
    timesteps = sample(32)
    assert timesteps.dtype == torch.float32
    assert timesteps.device.type == "cpu"
    assert torch.isfinite(timesteps).all()
    assert (timesteps >= 0).all() and (timesteps <= 1000).all()


@pytest.mark.parametrize("mixed_precision", ["fp16", "bf16"])
def test_uniform_preview_has_no_even_odd_rounding_comb(mixed_precision):
    from library.timestep_visualization import timesteps_to_bin_indices
    sample, _, _ = anima_train_utils.build_timestep_preview(args_for(
        "--mixed_precision", mixed_precision, "--timestep_sampling", "uniform", "--show_timesteps_resolution", "8"))
    torch.manual_seed(19)
    bins = timesteps_to_bin_indices(sample(65536).float().numpy(), 1000)
    interior = bins[(bins >= 512) & (bins < 998)]
    even = (interior % 2 == 0).sum()
    odd = (interior % 2 == 1).sum()
    assert 0.9 < even / max(odd, 1) < 1.1


def test_initial_adaptive_preview_is_labelled():
    sample, _, header = anima_train_utils.build_timestep_preview(args_for("--adaptive_timestep_sampling"))
    assert sample(8).shape == (8,)
    assert "initial sampler" in header and "zero latents" in header
