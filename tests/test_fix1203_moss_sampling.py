"""MOSS --timestep_sampling moss and the variance-reduction flags (2026-12-03 integration of group C's patch).

Bug (HEAD 6b4341ec): library/moss/flow.get_noisy_model_input_and_timesteps drew the moss noise levels with
MossSigmaSampler.sample (torch.multinomial) and handed them on as fixed_timesteps, so --qmc_timestep_sampling,
--stratified_timestep_sampling and --antithetic_timestep_sampling were silently ignored for MOSS's default sampling.
Fix: with a flag, the base uniform comes from custom_train_functions.compute_density_for_timestep_sampling("uniform")
(pairs / strata in the batch, a QMC sequence across steps) and MossSigmaSampler.sample_at maps it through the pmf's
inverse CDF, so the moss distribution is kept. Without a flag the path is HEAD's, bit for bit (checked against
`git show 6b4341ec:library/moss/flow.py` bound to HEAD's flux sampler).

Run (CPU): CUDA_VISIBLE_DEVICES=-1 venv_t214/Scripts/python.exe -m pytest tests/test_fix1203_moss_sampling.py -q
"""
import argparse
import logging
import os
import subprocess
import types

import pytest
import torch

from library import custom_train_functions as ctf
from library.moss import flow
from library.sd3_train_utils import FlowMatchEulerDiscreteScheduler

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HEAD_COMMIT = "6b4341ec"
SCHED = FlowMatchEulerDiscreteScheduler(num_train_timesteps=1000, shift=1.0)


@pytest.fixture(autouse=True)
def _fresh_qmc_and_quiet():
    ctf._QMCSequenceManager.clear_instances()
    logging.disable(logging.WARNING)
    yield
    logging.disable(logging.NOTSET)
    ctf._QMCSequenceManager.clear_instances()


def _args(**kw):
    d = dict(timestep_sampling="moss", moss_logit_mean=1.09, moss_logit_std=0.95, moss_sigma_cutoff=0.95,
             moss_uniform_mix=0.01, sigmoid_scale=1.0, discrete_flow_shift=1.0, ip_noise_gamma=None,
             ip_noise_gamma_random_strength=False, antithetic_timestep_sampling=False,
             stratified_timestep_sampling=False, qmc_timestep_sampling=None, qmc_seed=0)
    d.update(kw)
    return argparse.Namespace(**d)


def _indices(module, args, n, sampler=None):
    """The 1-based grid index j (sigma = j / 1000) of n training draws."""
    sampler = sampler or module.MossSigmaSampler(args)
    latents = torch.zeros(n, 1, 2, 2)
    _, timesteps, sigmas = module.get_noisy_model_input_and_timesteps(
        args, SCHED, latents, torch.ones_like(latents), "cpu", torch.float32, sampler)
    j = torch.round(timesteps.double()).long()
    torch.testing.assert_close(sigmas.reshape(-1).double(), j.double() / 1000, rtol=0, atol=1e-6)
    return j


def _cdf_intervals(args, j):
    """[cdf[j-1], cdf[j]): the base uniforms the inverse CDF sends to index j."""
    cdf = flow.moss_sigma_pmf(args.moss_logit_mean, args.moss_logit_std, args.moss_sigma_cutoff,
                              args.moss_uniform_mix).cumsum(0)
    hi = cdf[j - 1]
    lo = torch.where(j > 1, cdf[(j - 2).clamp(min=0)], torch.zeros_like(hi))
    return lo, hi


def _load_head(rel, name, package, **bind):
    try:
        src = subprocess.run(["git", "show", f"{HEAD_COMMIT}:{rel}"], cwd=REPO, capture_output=True, encoding="utf-8",
                             check=True, env=os.environ.copy()).stdout
    except (OSError, subprocess.CalledProcessError) as e:
        pytest.skip(f"git show {HEAD_COMMIT}:{rel} is not available: {e}")
    mod = types.ModuleType(f"library._head1203_moss_{name}")
    mod.__package__ = package
    mod.__file__ = f"{HEAD_COMMIT}:{rel}"
    exec(compile(src, mod.__file__, "exec"), mod.__dict__)
    mod.__dict__.update(bind)
    return mod


@pytest.fixture(scope="module")
def head_flow():
    """HEAD's moss flow bound to HEAD's flux sampler and HEAD's custom_train_functions."""
    hctf = _load_head("library/custom_train_functions.py", "ctf", "library")
    hflux = _load_head("library/flux_train_utils.py", "flux", "library", custom_train_functions=hctf)
    return _load_head("library/moss/flow.py", "flow", "library.moss", flux_train_utils=hflux)


# --- the default path (MOSS's default and the only one a run without these flags takes) -----------------------------

@pytest.mark.parametrize("bsz", [1, 2, 4])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("flags", [{}, dict(antithetic_timestep_sampling=True),
                                   dict(stratified_timestep_sampling=True)])
def test_no_flag_path_is_head_bit_for_bit(head_flow, bsz, dtype, flags):
    """No flag: HEAD's multinomial draw. Antithetic / stratified with one row: also HEAD's draw (one row has no
    partner and one stratum), bit for bit, including the global RNG state after the calls."""
    if bsz > 1 and flags:
        pytest.skip("within-batch flags with several rows are the fix itself")
    args = _args(**flags)
    g = torch.Generator().manual_seed(11)
    latents, noise = torch.randn(bsz, 4, 8, 8, generator=g), torch.randn(bsz, 4, 8, 8, generator=g)
    outs = []
    for module in (head_flow, flow):
        sampler = module.MossSigmaSampler(args)
        torch.manual_seed(3)
        res = [module.get_noisy_model_input_and_timesteps(args, SCHED, latents, noise, "cpu", dtype, sampler)
               for _ in range(3)]
        outs.append((res, torch.get_rng_state()))
    (r_head, rng_head), (r_now, rng_now) = outs
    for a, b in zip(r_head, r_now):
        for x, y in zip(a, b):
            assert x.dtype == y.dtype and torch.equal(x, y)
    assert torch.equal(rng_head, rng_now)


def test_validation_and_fixed_timesteps_untouched(head_flow):
    """is_train=False / fixed_timesteps go to the flux sampler as before, flags or not."""
    args = _args(qmc_timestep_sampling="sobol", stratified_timestep_sampling=True, antithetic_timestep_sampling=True)
    latents = torch.randn(4, 4, 8, 8, generator=torch.Generator().manual_seed(1))
    fixed = torch.tensor([100.0, 300.0, 700.0, 900.0])
    for kw in (dict(fixed_timesteps=fixed), dict(fixed_timesteps=fixed, is_train=False)):
        res = []
        for module in (head_flow, flow):
            torch.manual_seed(4)
            res.append(module.get_noisy_model_input_and_timesteps(args, SCHED, latents, torch.ones_like(latents), "cpu",
                                                                  torch.float32, module.MossSigmaSampler(args), **kw))
        for x, y in zip(*res):
            assert torch.equal(x, y)


# --- the bug: the flags must act on the moss draw ------------------------------------------------------------------

def test_stratified_puts_one_draw_in_every_stratum():
    """64 rows, 64 strata of the base uniform: every stratum must hold a draw (the draw's CDF interval meets it).
    The multinomial draw HEAD made leaves strata empty."""
    args = _args(stratified_timestep_sampling=True)
    n = 64
    torch.manual_seed(0)
    lo, hi = _cdf_intervals(args, _indices(flow, args, n))
    k = torch.arange(n, dtype=torch.float64)
    hit = ((lo[None, :] < (k[:, None] + 1) / n) & (hi[None, :] > k[:, None] / n)).any(dim=1)
    assert bool(hit.all()), f"{int((~hit).sum())} of {n} strata empty"


def test_antithetic_draws_mirrored_pairs():
    """Rows i and i + B/2 come from u and 1 - u: their CDF intervals must mirror onto each other."""
    args = _args(antithetic_timestep_sampling=True)
    n = 64
    torch.manual_seed(0)
    lo, hi = _cdf_intervals(args, _indices(flow, args, n))
    a_lo, a_hi, b_lo, b_hi = lo[: n // 2], hi[: n // 2], lo[n // 2:], hi[n // 2:]
    eps = 1e-9
    overlap = (a_lo <= 1 - b_lo + eps) & (a_hi >= 1 - b_hi - eps)
    assert bool(overlap.all()), f"{int((~overlap).sum())} of {n // 2} pairs not mirrored"


@pytest.mark.parametrize("method", ["sobol", "halton"])
def test_qmc_spreads_one_row_steps_over_the_range(method):
    """Batch 1 (the usual LoRA batch): QMC takes the next sequence point each step, so 256 steps cover all 64 strata
    of the base uniform; 256 independent multinomial draws (HEAD) leave some empty."""
    args = _args(qmc_timestep_sampling=method)
    sampler = flow.MossSigmaSampler(args)
    torch.manual_seed(0)
    j = torch.cat([_indices(flow, args, 1, sampler) for _ in range(256)])
    lo, hi = _cdf_intervals(args, j)
    k = torch.arange(64, dtype=torch.float64)
    hit = ((lo[None, :] < (k[:, None] + 1) / 64) & (hi[None, :] > k[:, None] / 64)).any(dim=1)
    assert bool(hit.all()), f"{int((~hit).sum())} of 64 strata empty"


@pytest.mark.parametrize("flags", [dict(qmc_timestep_sampling="sobol"), dict(stratified_timestep_sampling=True),
                                   dict(antithetic_timestep_sampling=True),
                                   dict(antithetic_timestep_sampling=True, qmc_timestep_sampling="sobol")])
def test_flags_keep_the_moss_distribution(flags):
    """The pmf's inverse CDF keeps the moss distribution: KS against the pmf's own CDF."""
    args = _args(**flags)
    torch.manual_seed(1)
    j = _indices(flow, args, 4096)
    pmf = flow.moss_sigma_pmf(args.moss_logit_mean, args.moss_logit_std, args.moss_sigma_cutoff,
                              args.moss_uniform_mix)
    empirical = torch.bincount(j - 1, minlength=pmf.numel()).double().cumsum(0) / j.numel()
    ks = float((empirical - pmf.cumsum(0)).abs().max())
    assert ks < (0.03 if flags == dict(antithetic_timestep_sampling=True) else 0.01), ks


def test_sample_at_edges_stay_on_the_grid():
    """u = 0 and u = 1 map to the first and the last grid point with mass; never index 1001."""
    sampler = flow.MossSigmaSampler(_args())
    s = sampler.sample_at(torch.tensor([0.0, 0.5, 1.0]), "cpu")
    assert s.dtype == torch.float32
    assert float(s[0]) == pytest.approx(0.001) and float(s[2]) == pytest.approx(1.0)
    assert bool(((s * 1000).round() >= 1).all() and ((s * 1000).round() <= 1000).all())
    # a pmf whose top grid points have no mass: u = 1 still lands on the last point with mass
    sampler.pmf = torch.cat([sampler.pmf[:900], torch.zeros(100, dtype=sampler.pmf.dtype)])
    sampler.pmf = sampler.pmf / sampler.pmf.sum()
    assert float(sampler.sample_at(torch.tensor([1.0]), "cpu")[0]) == pytest.approx(0.9)
