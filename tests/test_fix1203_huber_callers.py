"""CPU tests: the callers of train_util.get_huber_threshold_if_needed hand over the noise level in the unit the flow
schedules read (fix 2026-12-03, group A follow-up after review).

Flow-matching schedules (library/train_util.py): exponential = huber_scale * huber_c ** s, snr = (1 - huber_c) *
(1 - s) ** 2 + huber_c, s = the noise level sigma of x_s = (1 - s) x0 + s eps. A caller passes sigma itself (sigmas=)
when its timesteps are already sigma in [0, 1], otherwise timesteps = num_train_timesteps * sigma. Found in review:
  - train_network.NetworkTrainer (process_batch training and is_train=False branches, process_val_batch) took the
    sigma unit of Anima / MOSS from args._anima_model, which only anima_train_network.py / moss_train_network.py main
    set. anima_train_addift.py and anima_train_leco.py (iLECO) build AnimaNetworkTrainer without it, so s was read as
    sigma / 1000: snr ~ 1 and exponential ~ huber_scale, about L2 (HEAD: snr raised, exponential the same ~ constant).
    Now the trainer's own marker decides (hf_timesteps_in_sigma / anchor_timesteps_in_sigma, set in __init__).
  - lumina_train.py passed 1000 - timesteps = 1000 * (1 - sigma): both schedules reversed, the smallest threshold at the
    least noise (HEAD: snr raised, exponential already reversed).
  - flux_train_control_net.py passed huber_c=None: huber / smooth_l1 crashed at the first step (HEAD as well).
The fixes are in files group A does not own: these tests fail until the cross-file patch of the group A follow-up
(train_network.py, lumina_train.py, flux_train_control_net.py, tests/test_fix1203_val_loss_type.py spy) is applied.

The current recipe (loss_type l2) never reaches a schedule (the threshold is None), and with args._anima_model set (the
Anima / MOSS main entry points) sigmas=timesteps gives the threshold the previous code gave, bit for bit.

Run: CUDA_VISIBLE_DEVICES=-1 venv_t214/Scripts/python.exe -B -m pytest tests/test_fix1203_huber_callers.py -q -p no:cacheprovider
"""
import ast
import contextlib
import copy
import importlib
import importlib.util
import os
import types
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")

import pytest
import torch

from library import train_util

ROOT = Path(__file__).resolve().parents[1]
TIMESTEPS = [50, 350, 500, 650, 950]

# (module, class, its get_noise_pred_and_target returns sigma in [0, 1])
TRAINERS = [
    ("anima_train_network", "AnimaNetworkTrainer", True),  # timesteps / 1000 (also --addift / --ileco)
    ("moss_train_network", "MossNetworkTrainer", True),  # sigmas.flatten()
    ("train_network", "NetworkTrainer", False),  # SD: integer t
    ("sdxl_train_network", "SdxlNetworkTrainer", False),  # integer t (--flow_model: floor(1000 sigma))
    ("flux_train_network", "FluxNetworkTrainer", False),  # 1000 * sigma
    ("sd3_train_network", "Sd3NetworkTrainer", False),  # 1000 * sigma
    ("lumina_train_network", "LuminaNetworkTrainer", False),  # 1000 * sigma
    ("hunyuan_image_train_network", "HunyuanImageNetworkTrainer", False),  # 1000 * sigma (int64)
]


def _flow_expected(schedule, s, c, scale):
    s = s.double()
    return scale * c ** s if schedule == "exponential" else (1 - c) * (1 - s) ** 2 + c


def _flow_scheduler():
    from library import sd3_train_utils

    return sd3_train_utils.FlowMatchEulerDiscreteScheduler(num_train_timesteps=1000, shift=3.0)


class _Accelerator:
    device = torch.device("cpu")

    def autocast(self):
        return contextlib.nullcontext()

    def print(self, *args, **kwargs):
        pass


def _record_thresholds(monkeypatch):
    """Spy on get_huber_threshold_if_needed: [(timesteps, threshold)] per call."""
    calls = []
    real = train_util.get_huber_threshold_if_needed

    def spy(args, timesteps, noise_scheduler, sigmas=None):
        result = real(args, timesteps, noise_scheduler, sigmas=sigmas)
        calls.append((timesteps.detach().clone(), None if result is None else result.detach().clone()))
        return result

    monkeypatch.setattr(train_util, "get_huber_threshold_if_needed", spy)
    return calls


# --- the trainer markers the fix relies on --------------------------------------------------------------------------


@pytest.mark.parametrize("module,cls,in_sigma", TRAINERS, ids=[t[1] for t in TRAINERS])
def test_trainer_sigma_unit_markers(module, cls, in_sigma):
    """Guard: hf_timesteps_in_sigma / anchor_timesteps_in_sigma are set by the trainer itself exactly when its
    get_noise_pred_and_target returns sigma in [0, 1] (the units each one returns are noted in TRAINERS)."""
    trainer = getattr(importlib.import_module(module), cls)()
    assert bool(trainer.hf_timesteps_in_sigma or trainer.anchor_timesteps_in_sigma) is in_sigma


def test_anima38_trainer_keeps_the_sigma_marker():
    import anima_train_network
    from library.anima38.trainer import make_anima38_trainer

    trainer = make_anima38_trainer(anima_train_network.AnimaNetworkTrainer)
    assert trainer.hf_timesteps_in_sigma and trainer.anchor_timesteps_in_sigma


@pytest.mark.parametrize("schedule", ["constant", "exponential", "snr"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_sigmas_equal_to_timesteps_is_the_anima_flag_path_bit_for_bit(schedule, dtype):
    """Guard: with args._anima_model set (anima_train_network.py / moss_train_network.py main), handing the same
    timesteps over as sigmas= gives the threshold of the flag path bit for bit, so the trainer-marker fix changes
    nothing for those entry points."""
    s = torch.tensor([0.0, 1e-4, 0.05, 0.3, 0.5, 0.77, 0.95, 1.0]).to(dtype)
    args = types.SimpleNamespace(loss_type="huber", huber_schedule=schedule, huber_c=0.15, huber_scale=1.7,
                                 _anima_model=True)
    flag = train_util.get_huber_threshold_if_needed(args, s, _flow_scheduler())
    given = train_util.get_huber_threshold_if_needed(args, s, _flow_scheduler(), sigmas=s)
    assert flag.dtype == given.dtype and flag.shape == given.shape and torch.equal(flag, given)


# --- training path: a sigma-unit trainer built without args._anima_model ---------------------------------------------


def _moss_harness():
    spec = importlib.util.spec_from_file_location("_fix1203_moss_ft_loss_harness_callers",
                                                  ROOT / "tests" / "test_moss_ft_loss.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _moss_lora_loss(h, model, batch, args, seed=11):
    """tests/test_moss_ft_loss.py _lora_loss with the given args: the real MossNetworkTrainer.get_noise_pred_and_target
    and train_network.NetworkTrainer.process_batch on the tiny MOSS DiT."""
    import moss_train_network as mtn
    from library.moss import flow, strategy

    trainer = mtn.MossNetworkTrainer()
    trainer._sigma_sampler = flow.MossSigmaSampler(args)
    scheduler = trainer.get_noise_scheduler(args, "cpu")
    torch.manual_seed(seed)
    loss, _, _ = trainer.process_batch(h._clone_batch(batch), [], model, None, None, scheduler, torch.float32,
                                       torch.float32, h._Accel(), args, strategy.MossTextEncodingStrategy(), None,
                                       is_train=True, train_text_encoder=False, train_unet=True)
    return loss


TRAIN_CASES = {
    "huber_snr": dict(loss_type="huber", huber_schedule="snr", huber_c=0.2),
    "smooth_l1_snr": dict(loss_type="smooth_l1", huber_schedule="snr", huber_c=0.1),
    "huber_exponential": dict(loss_type="huber", huber_schedule="exponential", huber_c=0.2, huber_scale=1.5),
    "smooth_l1_exponential": dict(loss_type="smooth_l1", huber_schedule="exponential", huber_c=0.1, huber_scale=1.0),
}


@pytest.mark.parametrize("case", sorted(TRAIN_CASES))
def test_training_threshold_reads_sigma_without_the_anima_flag(case, monkeypatch):
    """anima_train_addift.py / anima_train_leco.py: the trainer returns sigma but args._anima_model is not set. The
    threshold must still be the flow schedule over sigma, and the loss the one of the main entry point (flag set)."""
    h = _moss_harness()
    options = TRAIN_CASES[case]
    calls = _record_thresholds(monkeypatch)
    model = h._model()
    batch = h._batch()
    with_flag = h._lora_args(options)
    without_flag = copy.copy(with_flag)
    del without_flag._anima_model
    assert getattr(with_flag, "_anima_model", False) and not hasattr(without_flag, "_anima_model")
    loss_flag = _moss_lora_loss(h, copy.deepcopy(model), batch, with_flag)
    loss_entry = _moss_lora_loss(h, copy.deepcopy(model), batch, without_flag)
    assert len(calls) == 2
    (s_flag, c_flag), (s_entry, c_entry) = calls
    assert torch.equal(s_flag, s_entry) and ((s_entry > 0) & (s_entry < 1)).all()  # sigma, one per sample
    expected = _flow_expected(options["huber_schedule"], s_entry, options["huber_c"], options.get("huber_scale", 1.0))
    torch.testing.assert_close(c_entry.double(), expected, rtol=2e-6, atol=1e-7)
    assert torch.equal(c_entry, c_flag)
    assert torch.equal(loss_entry, loss_flag), (float(loss_entry), float(loss_flag))


# --- validation paths: process_val_batch and process_batch(is_train=False) ------------------------------------------


def _stub_forward(trainer):
    """A deterministic get_noise_pred_and_target returning sigma in [0, 1] (fixed_timesteps / 1000, as Anima does)."""

    def forward(args, accelerator, noise_scheduler, latents, batch, conds, masks, unet, network, weight_dtype,
                train_unet, fixed_timesteps=None, is_train=True):
        if fixed_timesteps is None:
            fixed_timesteps = torch.tensor([300, 800][: latents.shape[0]])
        g = torch.Generator().manual_seed(int(fixed_timesteps[0]) * 7 + latents.shape[0])
        pred = 2.0 * torch.randn(latents.shape, generator=g)
        target = torch.randn(latents.shape, generator=g)
        return pred, target, fixed_timesteps.float() / 1000.0, None, torch.zeros_like(latents)

    trainer.get_noise_pred_and_target = forward
    return trainer


def _val_trainer(kind):
    if kind == "anima":  # AnimaNetworkTrainer as anima_train_addift.py / anima_train_leco.py build it
        import anima_train_network

        return _stub_forward(anima_train_network.AnimaNetworkTrainer()), anima_train_network.setup_parser()
    import train_network

    trainer = _stub_forward(train_network.NetworkTrainer())
    trainer.hf_timesteps_in_sigma = True  # what the Anima / MOSS trainers set in __init__
    return trainer, train_network.setup_parser()


class _DropCached:
    """AnimaTextEncodingStrategy.drop_cached_text_encoder_outputs stand-in (Anima's process_batch calls it)."""

    @staticmethod
    def drop_cached_text_encoder_outputs(*outputs, caption_dropout_rates=None):
        return list(outputs)


def _batch(rows):
    return {"latents": torch.zeros(rows, 4, 6, 6), "text_encoder_outputs_list": [torch.zeros(rows, 3), torch.zeros(rows)]}


def _val_expected(args, fixed, rows):
    """The batch-mean loss of one fixed timestep, with the flow schedule over sigma = fixed / 1000 written out."""
    g = torch.Generator().manual_seed(fixed * 7 + rows)
    pred = (2.0 * torch.randn(rows, 4, 6, 6, generator=g)).double()
    target = torch.randn(rows, 4, 6, 6, generator=g).double()
    s = torch.full((rows,), fixed / 1000.0)
    huber_c = _flow_expected(args.huber_schedule, s, args.huber_c, args.huber_scale).float()
    loss = train_util.conditional_loss(pred, target, args.loss_type, "none", huber_c, scale=float(args.loss_scale))
    return loss.mean(dim=list(range(1, loss.ndim))).mean().item()


VAL_CASES = [
    dict(loss_type="huber", huber_schedule="snr", huber_c=0.1),
    dict(loss_type="smooth_l1", huber_schedule="exponential", huber_c=0.2, huber_scale=1.5),
]


@pytest.mark.parametrize("kind", ["anima", "marked_base"])
@pytest.mark.parametrize("overrides", VAL_CASES, ids=["huber-snr", "smooth_l1-exponential"])
def test_val_batch_threshold_reads_sigma_without_the_anima_flag(kind, overrides, monkeypatch):
    trainer, parser = _val_trainer(kind)
    args = parser.parse_args([])
    for key, value in overrides.items():
        setattr(args, key, value)
    assert not getattr(args, "_anima_model", False)
    calls = _record_thresholds(monkeypatch)
    rows = 2
    average, per_t, _ = trainer.process_val_batch(_batch(rows), [], None, None, None, _flow_scheduler(), torch.float32,
                                                  torch.float32, _Accelerator(), args, _DropCached(), None,
                                                  train_text_encoder=False, timesteps_list=TIMESTEPS)
    assert len(calls) == len(TIMESTEPS)
    for t, (seen, c) in zip(TIMESTEPS, calls):
        assert torch.equal(seen, torch.full((rows,), t / 1000.0))
        torch.testing.assert_close(c.double(), _flow_expected(args.huber_schedule, seen, args.huber_c, args.huber_scale),
                                   rtol=2e-6, atol=1e-7)
        assert float(per_t[t]) == pytest.approx(_val_expected(args, t, rows), rel=1e-6, abs=0)


@pytest.mark.parametrize("kind", ["anima", "marked_base"])
def test_process_batch_eval_branch_threshold_reads_sigma(kind, monkeypatch):
    trainer, parser = _val_trainer(kind)
    args = parser.parse_args([])
    args.loss_type, args.huber_schedule, args.huber_c = "huber", "snr", 0.1
    calls = _record_thresholds(monkeypatch)
    trainer.process_batch(_batch(2), [], None, None, None, _flow_scheduler(), torch.float32, torch.float32,
                          _Accelerator(), args, _DropCached(), None, is_train=False, train_text_encoder=False)
    assert len(calls) == 1
    seen, c = calls[0]
    assert torch.equal(seen, torch.tensor([0.3, 0.8]))
    torch.testing.assert_close(c.double(), _flow_expected("snr", seen, 0.1, 1.0), rtol=2e-6, atol=1e-7)


# --- direct trainers ----------------------------------------------------------------------------------------------


def _huber_calls(path):
    tree = ast.parse((ROOT / path).read_text(encoding="utf-8"))
    return [node for node in ast.walk(tree)
            if isinstance(node, ast.Call) and getattr(node.func, "attr", None) == "get_huber_threshold_if_needed"]


def test_lumina_noise_level_is_timesteps_over_1000():
    """Guard for the next test: lumina_train_util.get_noisy_model_input_and_timesteps (what lumina_train.py calls)
    noises with sigma = timesteps / 1000: noisy = (1 - sigma) latents + sigma noise."""
    from library import lumina_train_util

    args = types.SimpleNamespace(timestep_sampling="sigmoid", sigmoid_scale=1.0, ip_noise_gamma=None,
                                 ip_noise_gamma_random_strength=False)
    g = torch.Generator().manual_seed(2)
    latents, noise = torch.randn(4, 3, 8, 8, generator=g), torch.randn(4, 3, 8, 8, generator=g)
    torch.manual_seed(5)
    noisy, timesteps, sigmas = lumina_train_util.get_noisy_model_input_and_timesteps(
        args, _flow_scheduler(), latents, noise, torch.device("cpu"), torch.float32)
    s = (timesteps / 1000).view(-1, 1, 1, 1)
    torch.testing.assert_close(sigmas, s)
    torch.testing.assert_close(noisy, (1 - s) * latents + s * noise)


def test_lumina_full_trainer_passes_the_noise_level():
    """lumina_train.py: the threshold must read timesteps (= 1000 * sigma) as the Lumina LoRA trainer does, not
    1000 - timesteps (the reversed schedule)."""
    tree = ast.parse((ROOT / "lumina_train.py").read_text(encoding="utf-8"))
    unpacked = [node for node in ast.walk(tree) if isinstance(node, ast.Assign) and isinstance(node.value, ast.Call)
                and getattr(node.value.func, "attr", None) == "get_noisy_model_input_and_timesteps"]
    assert len(unpacked) == 1 and [e.id for e in unpacked[0].targets[0].elts] == ["noisy_model_input", "timesteps",
                                                                                  "sigmas"]
    calls = _huber_calls("lumina_train.py")
    assert len(calls) == 1
    passed = calls[0].args[1]
    assert isinstance(passed, ast.Name) and passed.id == "timesteps", ast.unparse(passed)


def test_flux_control_net_trainer_computes_the_threshold():
    """flux_train_control_net.py passed huber_c=None (huber / smooth_l1 crashed): it must compute the threshold on
    its timesteps (= 1000 * sigma, as flux_train.py)."""
    calls = _huber_calls("flux_train_control_net.py")
    assert len(calls) == 1 and isinstance(calls[0].args[1], ast.Name) and calls[0].args[1].id == "timesteps"
    tree = ast.parse((ROOT / "flux_train_control_net.py").read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and getattr(node.func, "attr", None) == "conditional_loss":
            huber = [kw.value for kw in node.keywords if kw.arg == "huber_c"]
            assert huber and not (isinstance(huber[0], ast.Constant) and huber[0].value is None), node.lineno
