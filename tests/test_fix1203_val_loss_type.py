"""CPU tests: the validation loss uses the training --loss_type (fix 2026-12-03, group B).

train_network.NetworkTrainer.process_val_batch (and the is_train=False branch of process_batch) always took the L2
loss, so with --loss_type huber / l1 / ... the train and validation curves measured different things. Now validation
takes the training loss_type with the huber threshold computed as training computes it
(train_util.get_huber_threshold_if_needed on the timesteps get_noise_pred_and_target returns) and --loss_scale, and
nothing else (no weighting, multipliers or auxiliary terms, as before). With a loss_type other than l2 it also logs the
L2 validation loss (loss/current_val_loss_l2, loss/average_val_loss_l2, loss/val_l2/t<T>) so runs with different loss
types stay comparable. With loss_type l2 (the current recipe) the values and the set of logged keys are bit for bit
those of train_network.py at commit 6b4341ec.

The real process_val_batch / calculate_val_loss run with get_noise_pred_and_target stubbed (no model, no GPU).

Run: CUDA_VISIBLE_DEVICES=-1 venv_t214/Scripts/python.exe -m pytest -p no:cacheprovider --basetemp=<scratch dir>
     tests/test_fix1203_val_loss_type.py
"""
import contextlib
import importlib.util
import itertools
import os
import subprocess
import sys
import types

import pytest
import torch

import train_network
from library import train_util

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE_COMMIT = "6b4341ec"  # the trainer before the 12-03 fixes
TIMESTEPS = [50, 350, 500, 650, 950]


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


def _args(module=train_network, **overrides):
    args = module.setup_parser().parse_args([])
    for key, value in overrides.items():
        setattr(args, key, value)
    return args


def _model_timesteps(fixed):
    """What a flow trainer's get_noise_pred_and_target returns as timesteps (sigmas), unlike the fixed ints passed in."""
    return fixed.float() / 1000.0


def _trainer(module, seen=None):
    """module.NetworkTrainer with a deterministic stub forward: prediction and target depend on the batch rows and the
    fixed timestep only (a private generator; the global RNG is not touched)."""
    trainer = module.NetworkTrainer()

    def forward(args, accelerator, noise_scheduler, latents, batch, conds, masks, unet, network, weight_dtype,
                train_unet, fixed_timesteps=None, is_train=True):
        g = torch.Generator().manual_seed(int(fixed_timesteps[0]) * 7 + latents.shape[0])
        pred = 2.0 * torch.randn(latents.shape, generator=g)
        target = torch.randn(latents.shape, generator=g)
        if seen is not None:
            seen.append(int(fixed_timesteps[0]))
        return pred, target, _model_timesteps(fixed_timesteps), None, torch.zeros_like(latents)

    trainer.get_noise_pred_and_target = forward
    return trainer


def _batch(rows):
    return {"latents": torch.zeros(rows, 4, 6, 6), "text_encoder_outputs_list": [torch.zeros(1)]}


def _val_batch(module, args, rows=2):
    return _trainer(module).process_val_batch(_batch(rows), [], None, None, None, SCHEDULER, torch.float32, torch.float32,
                                              _Accelerator(), args, None, None, train_text_encoder=False,
                                              timesteps_list=TIMESTEPS)


def _calculate_val_loss(module, args, batches=(2, 1, 3), recorder=None, trainer=None):
    trainer = trainer or _trainer(module)
    val = [_batch(rows) for rows in batches]
    return trainer.calculate_val_loss(0, 0, [None], recorder or train_util.EMARecorder(), val, itertools.cycle(val), None,
                                      None, [], None, None, None, SCHEDULER, torch.float32, torch.float32, _Accelerator(),
                                      args, 0, None, train_text_encoder=False)


def _expected(args, loss_type, rows=2):
    """The per-timestep batch-mean loss computed independently from the stub's tensors."""
    out = {}
    for t in TIMESTEPS:
        fixed = torch.full((rows,), t, dtype=torch.long)
        g = torch.Generator().manual_seed(t * 7 + rows)
        pred = (2.0 * torch.randn(rows, 4, 6, 6, generator=g)).double()
        target = torch.randn(rows, 4, 6, 6, generator=g).double()
        if loss_type == "l2":
            huber_c = None
        else:
            huber_c = train_util.get_huber_threshold_if_needed(args, _model_timesteps(fixed), SCHEDULER)
        loss = train_util.conditional_loss(pred, target, loss_type, "none", huber_c, scale=float(args.loss_scale))
        out[t] = loss.mean(dim=list(range(1, loss.ndim))).mean().item()
    return out


NON_L2 = [
    dict(loss_type="l1"),
    dict(loss_type="huber", huber_schedule="constant", huber_c=0.1),
    dict(loss_type="huber", huber_schedule="exponential", huber_c=0.1),
    dict(loss_type="smooth_l1", huber_schedule="constant", huber_c=0.3, huber_scale=2.0),
    dict(loss_type="soft_welsch", huber_schedule="constant", huber_c=1.0, loss_scale=3.0),
]


@pytest.mark.parametrize("overrides", NON_L2, ids=lambda o: "-".join(str(v) for v in o.values()))
def test_val_batch_uses_the_training_loss_type_and_adds_l2(overrides):
    args = _args(**overrides)
    average, per_t, l2 = _val_batch(train_network, args)
    want = _expected(args, args.loss_type)
    assert per_t == pytest.approx(want, rel=1e-12, abs=0)
    assert average.item() == pytest.approx(sum(want.values()) / len(TIMESTEPS), rel=1e-12)
    want_l2 = _expected(args, "l2")
    assert l2 is not None and l2[1] == pytest.approx(want_l2, rel=1e-12, abs=0)
    assert l2[0].item() == pytest.approx(sum(want_l2.values()) / len(TIMESTEPS), rel=1e-12)
    assert per_t != pytest.approx(want_l2, rel=1e-3), "the validation loss must not be the L2 loss"


def test_huber_threshold_gets_the_timesteps_the_model_got(monkeypatch):
    """As in training: get_huber_threshold_if_needed(args, <timesteps returned by get_noise_pred_and_target>, scheduler)."""
    calls = []
    real = train_util.get_huber_threshold_if_needed

    def spy(args, timesteps, noise_scheduler, sigmas=None):
        assert sigmas is None  # the base NetworkTrainer: timesteps in num_train_timesteps units
        calls.append(timesteps.clone())
        return real(args, timesteps, noise_scheduler, sigmas=sigmas)

    monkeypatch.setattr(train_util, "get_huber_threshold_if_needed", spy)
    _val_batch(train_network, _args(loss_type="huber", huber_schedule="exponential"), rows=2)
    assert len(calls) == len(TIMESTEPS)
    for t, seen in zip(TIMESTEPS, calls):
        assert torch.equal(seen, torch.full((2,), t / 1000.0))


def test_training_only_terms_stay_out_of_validation():
    """Loss multiplier, min-SNR weighting, prior/loss weights and the auxiliary losses are not part of the validation
    loss (as before): the value with them set is the value without them."""
    plain = _val_batch(train_network, _args(loss_type="l1"))
    extra = _val_batch(train_network, _args(loss_type="l1", loss_multiplier=5.0, min_snr_gamma=5.0, hf_scale=1.0,
                                            anchor_scale=0.5, differential_guidance=True, token_mining=True))
    assert torch.equal(plain[0], extra[0]) and plain[1] == extra[1] and torch.equal(plain[2][0], extra[2][0])


def test_calculate_val_loss_logs_l2_keys_for_a_non_l2_loss():
    args = _args(loss_type="huber", huber_schedule="constant", huber_c=0.1)
    trainer = _trainer(train_network)
    current, average, logs = _calculate_val_loss(train_network, args, trainer=trainer)
    batches = (2, 1, 3)
    huber = {rows: _expected(args, "huber", rows) for rows in batches}
    l2 = {rows: _expected(args, "l2", rows) for rows in batches}
    n = sum(batches)
    want = sum(sum(huber[r].values()) / len(TIMESTEPS) * r for r in batches) / n
    want_l2 = sum(sum(l2[r].values()) / len(TIMESTEPS) * r for r in batches) / n
    assert current == pytest.approx(want, rel=1e-12) and logs["loss/current_val_loss"] == current
    assert logs["loss/current_val_loss_l2"] == pytest.approx(want_l2, rel=1e-12)
    assert logs["loss/average_val_loss_l2"] == pytest.approx(want_l2, rel=1e-12)  # first value of a fresh recorder
    for t in TIMESTEPS:
        assert logs[f"loss/val/t{t}"] == pytest.approx(sum(huber[r][t] * r for r in batches) / n, rel=1e-12)
        assert logs[f"loss/val_l2/t{t}"] == pytest.approx(sum(l2[r][t] * r for r in batches) / n, rel=1e-12)
    assert set(logs) == ({"loss/current_val_loss", "loss/average_val_loss", "loss/current_val_loss_l2",
                          "loss/average_val_loss_l2"} | {f"loss/val/t{t}" for t in TIMESTEPS}
                         | {f"loss/val_l2/t{t}" for t in TIMESTEPS})
    # the L2 average is a recorder of its own that persists across validations, like the main one
    _, _, logs2 = _calculate_val_loss(train_network, args, trainer=trainer)
    assert logs2["loss/average_val_loss_l2"] == pytest.approx(trainer._val_l2_loss_recorder.average, rel=0)


@pytest.mark.parametrize("overrides", [NON_L2[0], NON_L2[2]], ids=["l1", "huber-exponential"])
def test_process_batch_eval_branch_uses_the_training_loss_type(overrides):
    """process_batch(is_train=False) (no caller in this repo; kept consistent with validation): the training loss_type
    and huber threshold on the returned timesteps, without the training-only terms."""
    args = _args(loss_multiplier=5.0, **overrides)
    g = torch.Generator().manual_seed(5)
    pred, target = 2.0 * torch.randn(2, 4, 6, 6, generator=g), torch.randn(2, 4, 6, 6, generator=g)
    model_timesteps = torch.tensor([0.3, 0.8])
    trainer = train_network.NetworkTrainer()
    trainer.get_noise_pred_and_target = lambda *a, **k: (pred.clone(), target.clone(), model_timesteps, None,
                                                         torch.zeros_like(pred))
    loss, _, _ = trainer.process_batch(_batch(2), [], None, None, None, SCHEDULER, torch.float32, torch.float32,
                                       _Accelerator(), args, None, None, is_train=False, train_text_encoder=False)
    huber_c = train_util.get_huber_threshold_if_needed(args, model_timesteps, SCHEDULER)
    want = train_util.conditional_loss(pred.double(), target.double(), args.loss_type, "none", huber_c)
    assert loss.item() == pytest.approx(want.mean(dim=[1, 2, 3]).mean().item(), rel=1e-12)
    l2 = train_util.conditional_loss(pred.double(), target.double(), "l2", "none", None)
    assert loss.item() != pytest.approx(l2.mean().item(), rel=1e-3)


def test_l2_is_bit_identical_to_the_baseline(baseline_train_network):
    """loss_type l2 (the current recipe): process_val_batch's values and calculate_val_loss's logs - keys and values -
    exactly as at the baseline commit."""
    args = _args(loss_type="l2")
    base_args = _args(baseline_train_network, loss_type="l2")
    result = _val_batch(train_network, args)
    average, per_t = result[0], result[1]
    assert len(result) == 2 or result[2] is None  # (the baseline returns 2 items; now a third, None for l2)
    base_average, base_per_t = _val_batch(baseline_train_network, base_args)
    assert torch.equal(average, base_average) and per_t == base_per_t
    recorder, base_recorder = train_util.EMARecorder(), train_util.EMARecorder()
    for _ in range(3):  # the running average too
        current, avg, logs = _calculate_val_loss(train_network, args, recorder=recorder)
        base_current, base_avg, base_logs = _calculate_val_loss(baseline_train_network, base_args, recorder=base_recorder)
        assert (current, avg) == (base_current, base_avg)
        assert logs == base_logs and list(logs) == list(base_logs)


def test_l2_keeps_the_global_rng_stream(baseline_train_network):
    """Validation restores the RNG it switched; with l2 the RNG after it is the baseline's (nothing new draws)."""
    torch.manual_seed(1234)
    _calculate_val_loss(train_network, _args(loss_type="l2"))
    after = torch.rand(4)
    torch.manual_seed(1234)
    _calculate_val_loss(baseline_train_network, _args(baseline_train_network, loss_type="l2"))
    assert torch.equal(after, torch.rand(4))
