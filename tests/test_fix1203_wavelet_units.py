"""12-03 follow-up (FINAL_REVIEW.md): --wavelet_masking read the model family (get_adaptive_model_type) to decide the
timestep unit, so Flux / SD3 / Lumina / HunyuanImage (flow-matching models that return timesteps in
num_train_timesteps units, Flux: sigmas * 1000) had t rescaled a second time and got an all-zero mask, i.e. no loss.
The unit now comes from the same flag as the huber schedule (NetworkTrainer.huber_sigmas). Also: the
"stratified is ignored" precedence warning is logged once per process, not once per forward. CPU only."""
import ast
import logging
import os
from types import SimpleNamespace

import pytest
import torch

from library import custom_train_functions, train_util

SD = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _attention_map(b=2, h=16, w=16):
    g = torch.Generator().manual_seed(0)
    return torch.rand((b, h, w), generator=g)


def test_timestep_units_in_steps_give_a_real_mask():
    """Flux-style timesteps (sigma * 1000) with flow_matching=False: the Eq. 6 comparison is right, the mask is not
    all zero; with flow_matching=True (the old call for these trainers) it is all zero."""
    A = _attention_map()
    t = torch.tensor([500.0, 100.0])
    m = train_util.get_wavelet_mask(A, l=0.3, T=1000, timesteps=t, flow_matching=False)
    assert m.shape == (2, 1, 16, 16)
    assert m.mean().item() > 0.0
    assert m[1].mean().item() == 1.0  # (A + 0.3) >= 0.1 everywhere
    old = train_util.get_wavelet_mask(A, l=0.3, T=1000, timesteps=t, flow_matching=True)
    assert old.sum().item() == 0.0


def test_sigma_and_step_units_agree():
    """Anima / MOSS sigma with flow_matching=True gives the same mask as the same noise level in steps without it."""
    A = _attention_map()
    sigma = torch.tensor([0.5, 0.1])
    a = train_util.get_wavelet_mask(A, l=0.3, T=1000, timesteps=sigma, flow_matching=True)
    b = train_util.get_wavelet_mask(A, l=0.3, T=1000, timesteps=sigma * 1000, flow_matching=False)
    assert torch.equal(a, b)


@pytest.mark.parametrize("in_sigma", [False, True])
def test_huber_sigmas_is_the_unit_flag(in_sigma):
    import train_network

    t = torch.tensor([0.25, 0.75]) if in_sigma else torch.tensor([250.0, 750.0])
    trainer = SimpleNamespace(hf_timesteps_in_sigma=in_sigma, anchor_timesteps_in_sigma=False)
    got = train_network.NetworkTrainer.huber_sigmas(trainer, t)
    assert (got is not None) is in_sigma


def test_wavelet_call_reads_the_unit_flag():
    """train_network.py: the get_wavelet_mask call passes flow_matching from huber_sigmas, not from
    get_adaptive_model_type (which says "flow_matching" for Flux / SD3 / Lumina / Hunyuan too)."""
    with open(os.path.join(SD, "train_network.py"), encoding="utf-8") as f:
        tree = ast.parse(f.read())
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
             and n.func.attr == "get_wavelet_mask"]
    assert len(calls) == 1
    kw = {k.arg: k.value for k in calls[0].keywords}
    assert isinstance(kw["flow_matching"], ast.Name)
    name = kw["flow_matching"].id
    assigns = [n for n in ast.walk(tree) if isinstance(n, ast.Assign)
               and any(isinstance(t, ast.Name) and t.id == name for t in n.targets)]
    assert len(assigns) == 1
    src = ast.unparse(assigns[0].value)
    assert src == "self.huber_sigmas(timesteps) is not None", src


def test_stratified_precedence_warning_once(caplog):
    custom_train_functions._STRATIFIED_IGNORED_WARNED.clear()
    caplog.set_level(logging.WARNING, logger=custom_train_functions.logger.name)
    for _ in range(5):
        u = custom_train_functions.compute_density_for_timestep_sampling(
            weighting_scheme="uniform", batch_size=2, antithetic=True, stratified=True, device="cpu")
        assert u.shape == (2,)
    hits = [r for r in caplog.records if "stratified is ignored" in r.getMessage()]
    assert len(hits) == 1, [r.getMessage() for r in hits]
    custom_train_functions._STRATIFIED_IGNORED_WARNED.clear()
