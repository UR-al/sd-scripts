"""CPU tests of the Huber threshold schedules (train_util.get_huber_threshold_if_needed) for flow-matching models.

Fix 2026-12-03 (group A):
  - huber_schedule 'snr' (the argparse default) raised NotImplementedError at the first step of every flow-matching
    trainer (no alphas_cumprod), and on SDXL --flow_model read the DDPM schedule's SNR instead of the flow one;
  - huber_schedule 'exponential' assumed timesteps in [0, num_train_timesteps), but the Anima / MOSS trainers hand over
    sigma in [0, 1]: the threshold was huber_scale * huber_c ** (sigma / 1000) ~ huber_scale, a constant;
  - anima_train.py / anima_train_control_net_lllite.py passed no noise scheduler: 'exponential' crashed, 'snr' raised.
Flow-matching schedules (x_s = (1 - s) x0 + s eps): exponential = huber_scale * huber_c ** s, snr = (1 - huber_c) *
(1 - s) ** 2 + huber_c (the DDPM formula with the flow noise-to-signal ratio s / (1 - s)).

DDPM callers, the constant schedule, the loss types without a threshold (the current recipe's l2) and the exponential
schedule of the callers that already passed num_train_timesteps units must give HEAD's (6b4341ec) values bit for bit:
_head_get_huber_threshold_if_needed below is that function, verbatim.

Run: CUDA_VISIBLE_DEVICES=-1 venv_t214/Scripts/python.exe -B -m pytest tests/test_fix1203_huber_schedule.py -q -p no:cacheprovider
"""
import ast
import contextlib
import copy
import importlib.util
import math
import os
import types
from pathlib import Path
from typing import Optional

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")

import pytest
import torch

from library import train_util

ROOT = Path(__file__).resolve().parents[1]
HUBER_LOSSES = ("huber", "smooth_l1")


def _head_get_huber_threshold_if_needed(args, timesteps: torch.Tensor, noise_scheduler) -> Optional[torch.Tensor]:
    # library/train_util.py at 6b4341ec (before the fix), verbatim
    if args.loss_type not in {"huber", "smooth_l1", "standard_pseudo_huber", "standard_huber", "standard_smooth_l1", "soft_welsch","scaled_quadratic", "smooth_l2_log"}:
        return None

    if args.huber_schedule == "constant":
        result = torch.tensor(args.huber_c * float(args.huber_scale), device=timesteps.device)
    elif args.huber_schedule == "exponential":
        alpha = -math.log(args.huber_c) / noise_scheduler.config.num_train_timesteps
        result = torch.exp(-alpha * timesteps) * float(args.huber_scale)
    elif args.huber_schedule == "snr":
        if not hasattr(noise_scheduler, "alphas_cumprod"):
            raise NotImplementedError("Huber schedule 'snr' is not supported with the current model.")
        alphas_cumprod = torch.index_select(noise_scheduler.alphas_cumprod.to(device=timesteps.device), 0, timesteps)
        sigmas = ((1.0 - alphas_cumprod) / alphas_cumprod) ** 0.5
        result = (1 - args.huber_c) / (1 + sigmas) ** 2 + args.huber_c
        result = result.to(timesteps.device)
    else:
        raise NotImplementedError(f"Unknown Huber loss schedule {args.huber_schedule}!")

    return result


def _args(loss_type="huber", schedule="snr", c=0.1, scale=1.0, **extra):
    return types.SimpleNamespace(loss_type=loss_type, huber_schedule=schedule, huber_c=c, huber_scale=scale, **extra)


def _ddpm_scheduler():
    from diffusers import DDPMScheduler

    # train_network.NetworkTrainer.get_noise_scheduler (SD / SDXL)
    return DDPMScheduler(beta_start=0.00085, beta_end=0.012, beta_schedule="scaled_linear", num_train_timesteps=1000,
                         clip_sample=False)


def _flow_scheduler(shift=3.0):
    from library import sd3_train_utils

    # what every flow-matching trainer of this fork builds (Anima, MOSS, Flux, SD3, Lumina, HunyuanImage)
    return sd3_train_utils.FlowMatchEulerDiscreteScheduler(num_train_timesteps=1000, shift=shift)


def _flow_exponential(s, c, scale):
    return scale * c ** s


def _flow_snr(s, c):
    return (1 - c) * (1 - s) ** 2 + c


SIGMAS = torch.tensor([0.0, 1e-4, 0.1, 0.25, 0.5, 0.75, 0.9, 0.9999, 1.0])


# --- unchanged paths: bit-identical to HEAD -------------------------------------------------------------------------


@pytest.mark.parametrize("loss_type", ["l2", "l1", "x_sigmoid", "log_cosh"])
@pytest.mark.parametrize("schedule", ["constant", "exponential", "snr"])
def test_loss_types_without_threshold_return_none(loss_type, schedule):
    """The current recipe (loss_type l2): None before the schedule is looked at, for any caller."""
    t = torch.tensor([0.3, 0.7])
    for args in (_args(loss_type, schedule), _args(loss_type, schedule, _anima_model=True)):
        for scheduler in (None, _flow_scheduler(), _ddpm_scheduler()):
            assert train_util.get_huber_threshold_if_needed(args, t, scheduler) is None
            assert _head_get_huber_threshold_if_needed(args, t, scheduler) is None


@pytest.mark.parametrize("loss_type", HUBER_LOSSES)
@pytest.mark.parametrize("schedule", ["constant", "exponential", "snr"])
@pytest.mark.parametrize("c,scale", [(0.1, 1.0), (0.3, 2.5), (1.0, 1.0)])
def test_ddpm_bit_identical_to_head(loss_type, schedule, c, scale):
    scheduler = _ddpm_scheduler()
    g = torch.Generator().manual_seed(0)
    timesteps = torch.cat([torch.tensor([0, 999]), torch.randint(0, 1000, (14,), generator=g)]).long()
    for args in (_args(loss_type, schedule, c, scale), _args(loss_type, schedule, c, scale, flow_model=False)):
        new = train_util.get_huber_threshold_if_needed(args, timesteps, scheduler)
        head = _head_get_huber_threshold_if_needed(args, timesteps, scheduler)
        assert new.dtype == head.dtype and new.shape == head.shape and new.device == head.device
        assert torch.equal(new, head), (schedule, new, head)


@pytest.mark.parametrize("c,scale", [(0.1, 1.0), (0.3, 2.5)])
def test_constant_bit_identical_to_head_for_flow_callers(c, scale):
    sigmas = SIGMAS.clone()
    for args in (_args("huber", "constant", c, scale), _args("smooth_l1", "constant", c, scale, _anima_model=True)):
        for scheduler in (None, _flow_scheduler()):
            new = train_util.get_huber_threshold_if_needed(args, sigmas, scheduler)
            head = _head_get_huber_threshold_if_needed(args, sigmas, scheduler)
            assert new.dtype == head.dtype and new.dim() == 0 and torch.equal(new, head)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.int64])
@pytest.mark.parametrize("c,scale", [(0.1, 1.0), (0.3, 2.5)])
def test_exponential_in_timestep_units_bit_identical_to_head(dtype, c, scale):
    """Flux / SD3 / Lumina / HunyuanImage network trainers, flux_train.py, sd3_train.py hand over 1000 * sigma (float,
    bf16 or int64): HEAD's exponential was already right for them and is kept bit for bit."""
    scheduler = _flow_scheduler()
    timesteps = (SIGMAS * 1000).to(dtype)
    args = _args("huber", "exponential", c, scale)
    new = train_util.get_huber_threshold_if_needed(args, timesteps, scheduler)
    head = _head_get_huber_threshold_if_needed(args, timesteps, scheduler)
    assert new.dtype == head.dtype and torch.equal(new, head)
    # SDXL --flow_model: a DDPM scheduler, integer timesteps floor(1000 sigma)
    ddpm = _ddpm_scheduler()
    t_int = torch.tensor([0, 1, 250, 500, 999])
    flow_args = _args("huber", "exponential", c, scale, flow_model=True)
    assert torch.equal(train_util.get_huber_threshold_if_needed(flow_args, t_int, ddpm),
                       _head_get_huber_threshold_if_needed(flow_args, t_int, ddpm))


# --- the bugs: fail on HEAD -----------------------------------------------------------------------------------------


@pytest.mark.parametrize("loss_type", HUBER_LOSSES)
@pytest.mark.parametrize("c,scale", [(0.1, 1.0), (0.3, 2.5)])
def test_anima_lora_exponential_reads_sigma(loss_type, c, scale):
    """Anima / MOSS LoRA (train_network.process_batch): timesteps = sigma in [0, 1], args._anima_model set."""
    args = _args(loss_type, "exponential", c, scale, _anima_model=True)
    sigmas = SIGMAS.clone()
    got = train_util.get_huber_threshold_if_needed(args, sigmas, _flow_scheduler())
    expected = _flow_exponential(sigmas.double(), c, scale)
    assert got.dtype == torch.float32 and got.shape == sigmas.shape
    torch.testing.assert_close(got.double(), expected, rtol=2e-6, atol=0)
    assert abs(float(got[-1]) - c * scale) < 1e-6 and float(got[0]) == scale  # pure noise -> c * scale, clean -> scale


@pytest.mark.parametrize("loss_type", HUBER_LOSSES)
@pytest.mark.parametrize("c", [0.1, 0.3])
def test_anima_lora_snr_works(loss_type, c):
    """The default schedule on Anima / MOSS LoRA: HEAD raised NotImplementedError at the first step."""
    args = _args(loss_type, "snr", c, 7.0, _anima_model=True)  # huber_scale unused by snr, as for DDPM
    sigmas = SIGMAS.clone()
    got = train_util.get_huber_threshold_if_needed(args, sigmas, _flow_scheduler())
    assert torch.isfinite(got).all() and got.shape == sigmas.shape
    torch.testing.assert_close(got.double(), _flow_snr(sigmas.double(), c), rtol=1e-6, atol=1e-7)
    assert abs(float(got[0]) - 1.0) < 1e-7 and abs(float(got[-1]) - c) < 1e-7  # clean -> 1, pure noise -> c
    assert (got[1:] <= got[:-1]).all()  # monotone: less noise, larger threshold (more L2-like)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float64])
def test_flow_threshold_keeps_dtype_and_device(dtype):
    sigmas = SIGMAS.to(dtype)
    for schedule in ("snr", "exponential"):
        args = _args("huber", schedule, _anima_model=True)
        got = train_util.get_huber_threshold_if_needed(args, sigmas, _flow_scheduler())
        assert got.dtype == dtype and got.device == sigmas.device and torch.isfinite(got).all()
        got = train_util.get_huber_threshold_if_needed(_args("huber", schedule), sigmas, None, sigmas=sigmas.view(-1, 1, 1, 1))
        assert got.dtype == dtype and got.shape == (len(SIGMAS),)


def test_flow_snr_is_the_ddpm_formula_with_the_flow_noise_to_signal_ratio():
    """(1 - c) / (1 + r) ** 2 + c with r = s / (1 - s) (x_s / (1 - s) = x0 + r eps) is (1 - c) (1 - s) ** 2 + c."""
    c = 0.1
    s = torch.rand(1000, generator=torch.Generator().manual_seed(1), dtype=torch.float64) * 0.999
    r = s / (1 - s)
    ddpm_form = (1 - c) / (1 + r) ** 2 + c
    got = train_util.get_huber_threshold_if_needed(_args("huber", "snr", c), s, None, sigmas=s)
    torch.testing.assert_close(got, ddpm_form, rtol=1e-12, atol=1e-12)
    # and the DDPM branch's own r: sqrt((1 - abar) / abar) is the noise-to-signal ratio of x_t / sqrt(abar) = x0 + r eps
    ddpm = _ddpm_scheduler()
    t = torch.tensor([10, 500, 990])
    abar = ddpm.alphas_cumprod[t].double()
    torch.testing.assert_close(train_util.get_huber_threshold_if_needed(_args("huber", "snr", c), t, ddpm).double(),
                               (1 - c) / (1 + ((1 - abar) / abar) ** 0.5) ** 2 + c, rtol=1e-6, atol=0)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.int64])
def test_snr_in_timestep_units(dtype):
    """Flux / SD3 / Lumina / HunyuanImage / flux_train.py / sd3_train.py: timesteps = 1000 * sigma (HEAD raised)."""
    c = 0.2
    timesteps = (SIGMAS * 1000).to(dtype)
    got = train_util.get_huber_threshold_if_needed(_args("smooth_l1", "snr", c), timesteps, _flow_scheduler())
    s = timesteps.double() / 1000
    torch.testing.assert_close(got.double(), _flow_snr(s, c), rtol=1e-2 if dtype == torch.bfloat16 else 1e-6, atol=1e-7)


def test_sdxl_flow_model_snr_reads_the_flow_noise_level():
    """SDXL --flow_model: a DDPM scheduler, integer timesteps floor(1000 sigma). HEAD used the DDPM SNR of t."""
    c = 0.1
    t = torch.tensor([0, 100, 500, 900, 999])
    got = train_util.get_huber_threshold_if_needed(_args("huber", "snr", c, flow_model=True), t, _ddpm_scheduler())
    torch.testing.assert_close(got.double(), _flow_snr(t.double() / 1000, c), rtol=1e-6, atol=1e-7)


@pytest.mark.parametrize("schedule", ["snr", "exponential"])
def test_explicit_sigmas_without_noise_scheduler(schedule):
    """anima_train.py / anima_train_control_net_lllite.py / MOSS ft_loss.py: sigmas= (shape [B, 1, 1, 1] or [B])."""
    c, scale = 0.1, 2.0
    sigmas = torch.tensor([0.05, 0.5, 0.95]).view(-1, 1, 1, 1)
    got = train_util.get_huber_threshold_if_needed(_args("huber", schedule, c, scale), sigmas.flatten() * 1, None,
                                                   sigmas=sigmas)
    s = sigmas.flatten().double()
    expected = _flow_snr(s, c) if schedule == "snr" else _flow_exponential(s, c, scale)
    assert got.shape == (3,)
    torch.testing.assert_close(got.double(), expected, rtol=2e-6, atol=1e-7)
    # 'constant' ignores sigmas: HEAD's 0-dim tensor
    constant = train_util.get_huber_threshold_if_needed(_args("huber", "constant", c, scale), sigmas.flatten(), None,
                                                        sigmas=sigmas)
    assert torch.equal(constant, _head_get_huber_threshold_if_needed(_args("huber", "constant", c, scale),
                                                                     sigmas.flatten(), None))


def test_flow_noise_level_unknown_raises_but_constant_works():
    t = torch.tensor([0.2, 0.8])
    for schedule in ("snr", "exponential"):
        with pytest.raises(ValueError, match="sigmas="):
            train_util.get_huber_threshold_if_needed(_args("huber", schedule), t, None)
    assert float(train_util.get_huber_threshold_if_needed(_args("huber", "constant", 0.1, 2.0), t, None)) == pytest.approx(0.2)
    with pytest.raises(NotImplementedError, match="Unknown Huber loss schedule"):
        train_util.get_huber_threshold_if_needed(_args("huber", "linear"), t, None)


def _huber_calls(path):
    tree = ast.parse((ROOT / path).read_text(encoding="utf-8"))
    return [node for node in ast.walk(tree)
            if isinstance(node, ast.Call) and getattr(node.func, "attr", None) == "get_huber_threshold_if_needed"]


@pytest.mark.parametrize("path", ["anima_train.py", "anima_train_control_net_lllite.py", "library/moss/ft_loss.py"])
def test_direct_flow_callers_pass_sigmas(path):
    """These callers set no args._anima_model (or have no noise scheduler): they must hand over sigma explicitly."""
    calls = _huber_calls(path)
    assert calls, path
    for call in calls:
        assert any(kw.arg == "sigmas" for kw in call.keywords), (path, call.lineno)


# --- conditional_loss with a per-sample threshold ---------------------------------------------------------------------


@pytest.mark.parametrize("loss_type", ["huber", "smooth_l1", "standard_pseudo_huber", "standard_huber",
                                       "standard_smooth_l1", "scaled_quadratic", "smooth_l2_log", "soft_welsch"])
@pytest.mark.parametrize("shape", [(3, 4, 5, 6), (3, 7, 8), (3, 2, 1, 4, 4), (1, 4, 5, 6)])
def test_conditional_loss_per_sample_threshold(loss_type, shape):
    """Guard: a [B] threshold broadcasts over each sample (huber / smooth_l1 and the other threshold losses), so each
    sample's loss is the loss computed with its own scalar threshold."""
    g = torch.Generator().manual_seed(4)
    pred, target = torch.randn(shape, generator=g), torch.randn(shape, generator=g)
    c = _flow_snr(torch.linspace(0.1, 0.9, shape[0]), 0.1)  # what the snr schedule gives a batch, float32 [B]
    loss = train_util.conditional_loss(pred, target, loss_type, "none", c, scale=0.5)
    assert loss.shape == pred.shape and loss.dtype == torch.float64
    for i in range(shape[0]):
        one = train_util.conditional_loss(pred[i:i + 1], target[i:i + 1], loss_type, "none", c[i], scale=0.5)
        assert torch.equal(loss[i:i + 1], one), (loss_type, i)


# --- MOSS: full fine-tune and LoRA trainer read the same sigma --------------------------------------------------------


def _moss_harness():
    spec = importlib.util.spec_from_file_location("_fix1203_moss_ft_loss_harness", ROOT / "tests" / "test_moss_ft_loss.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


MOSS_CASES = {
    "huber_snr": dict(loss_type="huber", huber_schedule="snr", huber_c=0.2),
    "smooth_l1_snr": dict(loss_type="smooth_l1", huber_schedule="snr"),
    "huber_exponential": dict(loss_type="huber", huber_schedule="exponential", huber_c=0.2, huber_scale=1.5),
}


@pytest.mark.parametrize("case", sorted(MOSS_CASES))
def test_moss_full_ft_and_lora_thresholds_read_sigma(case, monkeypatch):
    h = _moss_harness()
    options = MOSS_CASES[case]
    calls = []
    original = train_util.get_huber_threshold_if_needed

    def spy(args, timesteps, noise_scheduler, sigmas=None):
        result = original(args, timesteps, noise_scheduler, sigmas=sigmas)
        level = (sigmas if sigmas is not None else timesteps).detach().flatten().double()
        calls.append((level, result.detach()))
        return result

    monkeypatch.setattr(train_util, "get_huber_threshold_if_needed", spy)
    lora_model = h._model()
    ft_model = copy.deepcopy(lora_model)
    batch = h._batch()
    lora = h._lora_loss(lora_model, batch, options, torch.float32, h._Accel(), seed=11)
    ft = h._ft_loss(ft_model, batch, options, torch.float32, h._Accel(), seed=11)
    assert torch.equal(ft, lora), (case, float(ft), float(lora))
    assert len(calls) == 2
    (lora_s, lora_c), (ft_s, ft_c) = calls
    assert torch.equal(lora_s, ft_s) and torch.equal(lora_c, ft_c)
    assert ((ft_s > 0) & (ft_s < 1)).all()
    c, scale = options.get("huber_c", 0.1), options.get("huber_scale", 1.0)
    expected = _flow_snr(ft_s, c) if options["huber_schedule"] == "snr" else _flow_exponential(ft_s, c, scale)
    torch.testing.assert_close(ft_c.double(), expected, rtol=2e-6, atol=1e-7)
    lora.backward()
    ft.backward()
    for (name, p), (_, q) in zip(lora_model.named_parameters(), ft_model.named_parameters()):
        assert torch.equal(p.grad, q.grad), (case, name)
