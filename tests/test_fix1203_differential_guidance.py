"""CPU tests: --differential_guidance builds its target from the detached prediction (fix 2026-12-03, group B).

train_network.NetworkTrainer.process_batch built  target = noise_pred + s * (target - noise_pred)  from the live
prediction. With the L2 loss (noise_pred - target)^2 = s^2 (target - noise_pred)^2 the gradient was s^2 x the plain one
and the target moved with the prediction. The reference (ai-toolkit commit 2e7b2d99, named in the option's help) builds
it under torch.no_grad(): the target is a constant and the gradient is s x the plain one.

The real process_batch runs with get_noise_pred_and_target stubbed (no model). The default path (no differential
guidance, loss_type l2) is compared bit for bit with train_network.py of commit 6b4341ec (the code before this fix).

Run: CUDA_VISIBLE_DEVICES=-1 venv_t214/Scripts/python.exe -m pytest -p no:cacheprovider --basetemp=<scratch dir>
     tests/test_fix1203_differential_guidance.py
"""
import contextlib
import importlib.util
import os
import subprocess
import sys
import types

import pytest
import torch

import train_network

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE_COMMIT = "6b4341ec"  # the trainer before the 12-03 fixes


@pytest.fixture(scope="module")
def baseline_train_network(tmp_path_factory):
    """train_network.py of BASE_COMMIT as its own module (it uses the current library)."""
    try:
        src = subprocess.run(["git", "show", f"{BASE_COMMIT}:train_network.py"], cwd=REPO, capture_output=True,
                             check=True, env=os.environ.copy()).stdout
    except (OSError, subprocess.CalledProcessError):
        pytest.skip(f"commit {BASE_COMMIT} is not available")
    path = tmp_path_factory.mktemp("baseline") / f"train_network_{BASE_COMMIT}.py"
    path.write_bytes(src)
    spec = importlib.util.spec_from_file_location(f"train_network_{BASE_COMMIT}", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class _Accelerator:
    device = torch.device("cpu")

    def autocast(self):
        return contextlib.nullcontext()

    def print(self, *args, **kwargs):
        pass


SCHEDULER = types.SimpleNamespace(config=types.SimpleNamespace(num_train_timesteps=1000))


def _args(**overrides):
    args = train_network.setup_parser().parse_args([])
    for key, value in overrides.items():
        setattr(args, key, value)
    return args


def _pred_and_target(rows=2, seed=0, dtype=torch.float64):
    """float64 so that the gradient is not rounded to a narrower leaf (process_batch computes the loss in float64)."""
    g = torch.Generator().manual_seed(seed)
    return (torch.randn(rows, 4, 3, 3, generator=g, dtype=dtype), torch.randn(rows, 4, 3, 3, generator=g, dtype=dtype))


def _process_batch(module, args, pred, target):
    """module.NetworkTrainer.process_batch (training) with the forward stubbed: -> (final loss, d loss / d prediction)."""
    trainer = module.NetworkTrainer()
    leaf = pred.clone().requires_grad_(True)
    timesteps = torch.full((pred.shape[0],), 500, dtype=torch.long)

    def forward(*_args, **_kwargs):
        return leaf * 1.0, target.clone(), timesteps, None, torch.zeros_like(pred)

    trainer.get_noise_pred_and_target = forward
    batch = {"latents": torch.zeros_like(pred), "text_encoder_outputs_list": [torch.zeros(1)],
             "loss_weights": torch.ones(pred.shape[0])}
    loss, _, _ = trainer.process_batch(batch, [], None, None, None, SCHEDULER, torch.float32, torch.float32,
                                       _Accelerator(), args, None, None, is_train=True, train_text_encoder=False,
                                       train_unet=True)
    loss.backward()
    return loss.detach(), leaf.grad


@pytest.mark.parametrize("scale", [3.0, 0.5, 2.0])
def test_gradient_is_scale_times_the_plain_l2_gradient(scale):
    pred, target = _pred_and_target()
    _, plain = _process_batch(train_network, _args(), pred, target)
    _, guided = _process_batch(train_network, _args(differential_guidance=True, differential_guidance_scale=scale),
                               pred, target)
    torch.testing.assert_close(guided, scale * plain, rtol=1e-12, atol=0.0)


def test_target_is_a_constant_and_the_logged_loss_is_scale_squared():
    """The guided target does not depend on the prediction: the loss value is s^2 x the plain one (the residual is
    s x the plain residual) while its gradient is only s x (a target moving with the prediction gives s^2 x)."""
    scale = 3.0
    pred, target = _pred_and_target(seed=1)
    plain_loss, plain = _process_batch(train_network, _args(), pred, target)
    loss, guided = _process_batch(train_network, _args(differential_guidance=True, differential_guidance_scale=scale),
                                  pred, target)
    torch.testing.assert_close(loss, scale ** 2 * plain_loss, rtol=1e-12, atol=0.0)
    assert not torch.allclose(guided, scale ** 2 * plain, rtol=1e-6), "the gradient must not be scale^2 x the plain one"


def test_scale_one_equals_the_plain_objective():
    pred, target = _pred_and_target(seed=2)
    plain_loss, plain = _process_batch(train_network, _args(), pred, target)
    loss, guided = _process_batch(train_network, _args(differential_guidance=True, differential_guidance_scale=1.0),
                                  pred, target)
    torch.testing.assert_close(loss, plain_loss, rtol=1e-15, atol=0.0)
    torch.testing.assert_close(guided, plain, rtol=1e-15, atol=0.0)


def test_off_path_is_bit_identical_to_the_baseline(baseline_train_network):
    """The recipe path (no differential guidance, loss_type l2, batch 1 and 2): loss and gradient bit for bit as before."""
    for rows, dtype in ((1, torch.float32), (2, torch.float32), (2, torch.bfloat16)):
        pred, target = _pred_and_target(rows=rows, seed=3 + rows, dtype=dtype)
        loss, grad = _process_batch(train_network, _args(), pred, target)
        base_loss, base_grad = _process_batch(baseline_train_network, baseline_train_network.setup_parser().parse_args([]),
                                              pred, target)
        assert torch.equal(loss, base_loss) and torch.equal(grad, base_grad)


def test_no_other_trainer_script_builds_the_guided_target():
    """The other trainer scripts named in the fix scope carry no differential guidance of their own (only train_network
    reads the option), so nothing else needs the detach."""
    for name in ("flux_train.py", "sd3_train.py", "sdxl_train.py", "lumina_train.py", "fine_tune.py", "anima_train.py",
                 "anima_train_network.py"):
        with open(os.path.join(REPO, name), encoding="utf-8") as f:
            assert "differential_guidance" not in f.read(), name
