"""Group C fixes (2026-12-03): --qmc_timestep_sampling / --stratified_timestep_sampling / --antithetic_timestep_sampling.

Bugs (HEAD 6b4341ec):
- QMC mapped its uniform point through torch.logit (the logistic inverse CDF) where the normal one is needed:
  sigmoid(1.0 * logit(u)) == u, so QMC with sigmoid / shift / flux_shift / logit_normal was the wrong distribution
  (uniform for sigmoid_scale 1.0).
- Stratified only worked for the uniform base (flux / Lumina sigmoid, shift, flux_shift went through the same logit and
  came out uniform; the canonical density function ignored it for sigmoid / logit_normal / mode; hump ignored every flag).
- Antithetic and QMC did not compose on the flux / Lumina uniform/sigmoid/shift paths (antithetic won silently).
- QMC was dropped for one-row draws although its sequence lives across steps; the flux weighting branch and every
  Lumina QMC call ignored the DDP rank.
The default path (no flag) must stay bit for bit what HEAD gives: compared against `git show 6b4341ec:<file>`.

Run (CPU): CUDA_VISIBLE_DEVICES= venv_t214/Scripts/python.exe -m pytest tests/test_fix1203_timestep_sampling.py -q
"""
import argparse
import logging
import os
import subprocess
import types

import pytest
import torch

from library import custom_train_functions as ctf
from library import flux_train_utils, lumina_train_util, sd3_train_utils, timestep_presets, train_util
from library.sd3_train_utils import FlowMatchEulerDiscreteScheduler

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HEAD_COMMIT = "6b4341ec"  # the commit these fixes were made against
RECIPE_DIR = os.path.normpath(os.path.join(REPO, os.pardir, os.pardir))
# train29_t214.ps1 passes config_anima29.toml, the run adds config_anima29_const_bcoff.toml as a second --config_file
RECIPE_FILES = ("config_anima29.toml", "config_anima29_const_bcoff.toml")
SCHED = FlowMatchEulerDiscreteScheduler(num_train_timesteps=1000, shift=3.0)
N = 4096  # variance-reduced sample size for the distribution checks
N_REF = 100_000  # plain random reference draws
TOL_QMC = 0.012  # KS(n=4096 low-discrepancy / stratified, n=100k random): ~0.003 here; HEAD's logit bug gives 0.06-0.12
TOL_ANTITHETIC = 0.035  # pseudo-random pairs: about the iid KS spread at n=4096


@pytest.fixture(autouse=True)
def _fresh_qmc_and_quiet():
    ctf._QMCSequenceManager.clear_instances()
    logging.disable(logging.WARNING)  # the "stratified is ignored" precedence warning is expected in some cases
    yield
    logging.disable(logging.NOTSET)
    ctf._QMCSequenceManager.clear_instances()


def _load_head(rel, name, **bind):
    try:
        src = subprocess.run(["git", "show", f"{HEAD_COMMIT}:{rel}"], cwd=REPO, capture_output=True, encoding="utf-8",
                             check=True, env=os.environ.copy()).stdout
    except (OSError, subprocess.CalledProcessError) as e:
        pytest.skip(f"git show {HEAD_COMMIT}:{rel} is not available: {e}")
    mod = types.ModuleType(f"library._head1203_{name}")
    mod.__package__ = "library"
    mod.__file__ = f"{HEAD_COMMIT}:{rel}"
    exec(compile(src, mod.__file__, "exec"), mod.__dict__)
    mod.__dict__.update(bind)
    return mod


@pytest.fixture(scope="module")
def head():
    """HEAD's custom_train_functions, and HEAD's flux / Lumina samplers bound to it (not to the working tree's)."""
    hctf = _load_head("library/custom_train_functions.py", "ctf")
    return types.SimpleNamespace(
        ctf=hctf,
        flux=_load_head("library/flux_train_utils.py", "flux", custom_train_functions=hctf),
        lumina=_load_head("library/lumina_train_util.py", "lumina", custom_train_functions=hctf),
    )


def _ks(a, b):
    """Two-sample Kolmogorov-Smirnov distance."""
    a = torch.sort(a.double().reshape(-1)).values
    b = torch.sort(b.double().reshape(-1)).values
    grid = torch.cat([a, b])
    fa = torch.searchsorted(a, grid, right=True).double() / a.numel()
    fb = torch.searchsorted(b, grid, right=True).double() / b.numel()
    return float((fa - fb).abs().max())


def _flow_args(timestep_sampling, **kw):
    d = dict(timestep_sampling=timestep_sampling, sigmoid_scale=1.0, discrete_flow_shift=3.0, hump_center=0.5,
             weighting_scheme="logit_normal", logit_mean=0.0, logit_std=1.0, mode_scale=1.29, ip_noise_gamma=None,
             ip_noise_gamma_random_strength=False, antithetic_timestep_sampling=False,
             stratified_timestep_sampling=False, qmc_timestep_sampling=None, qmc_seed=0)
    d.update(kw)
    args = argparse.Namespace(**d)
    preset = kw.get("_sigmoid_preset")
    if preset is not None:
        args.sigmoid_scale = 1.0
    return args


def _sigmas(module, args, n, shape=(1, 2, 2), **kw):
    latents = torch.zeros(n, *shape)
    out = module.get_noisy_model_input_and_timesteps(args, SCHED, latents, torch.ones_like(latents), "cpu",
                                                     torch.float32, **kw)
    return out[2].reshape(-1)


METHODS = {
    "sobol": dict(qmc_timestep_sampling="sobol"),
    "halton": dict(qmc_timestep_sampling="halton"),
    "sobol_jittered": dict(qmc_timestep_sampling="sobol_jittered"),
    "stratified": dict(stratified_timestep_sampling=True),
    "antithetic": dict(antithetic_timestep_sampling=True),
    "antithetic+sobol": dict(antithetic_timestep_sampling=True, qmc_timestep_sampling="sobol"),
}


def _tol(method):
    return TOL_ANTITHETIC if method == "antithetic" else TOL_QMC


def _density_kwargs(method):
    flags = METHODS[method]
    return dict(antithetic=flags.get("antithetic_timestep_sampling", False),
                stratified=flags.get("stratified_timestep_sampling", False),
                qmc=flags.get("qmc_timestep_sampling"))


# ---------------------------------------------------------------------------------------------------------------------
# the normal quantile and the HEAD bug it replaces
# ---------------------------------------------------------------------------------------------------------------------
def test_standard_normal_icdf_is_the_normal_quantile_and_finite():
    u = torch.tensor([0.0, 1e-12, 0.025, 0.5, 0.975, 1 - 1e-12, 1.0])
    z = ctf.standard_normal_icdf(u)
    assert z.dtype == torch.float32 and torch.isfinite(z).all()
    assert z[3] == 0.0
    torch.testing.assert_close(z[[2, 4]], torch.tensor([-1.959964, 1.959964]), atol=1e-5, rtol=0)
    assert float(z[0]) == pytest.approx(-5.199338, abs=1e-5) and float(z[-1]) == pytest.approx(5.199338, abs=1e-5)
    grid = torch.linspace(0.001, 0.999, 999)
    torch.testing.assert_close(torch.special.ndtr(ctf.standard_normal_icdf(grid).double()), grid.double(), atol=1e-6,
                               rtol=0)


def test_head_qmc_sigmoid_scale_one_was_uniform(head):
    """The reported bug, on HEAD's code: QMC + sigmoid(1.0 * logit(u)) returns u itself."""
    u = head.ctf.compute_density_for_timestep_sampling("sigmoid", N, qmc="sobol", sigmoid_scale=1.0)
    torch.manual_seed(0)
    ref = torch.sigmoid(torch.randn(N_REF))
    assert _ks(u, torch.rand(N_REF)) < 0.01  # uniform
    assert _ks(u, ref) > 0.1  # not sigmoid(N(0,1))
    fixed = ctf.compute_density_for_timestep_sampling("sigmoid", N, qmc="sobol", sigmoid_scale=1.0)
    assert _ks(fixed, ref) < TOL_QMC


# ---------------------------------------------------------------------------------------------------------------------
# every scheme keeps its distribution under every method
# ---------------------------------------------------------------------------------------------------------------------
DENSITY_SCHEMES = {
    "sigmoid_1.0": dict(weighting_scheme="sigmoid", sigmoid_scale=1.0),
    "sigmoid_1.3": dict(weighting_scheme="sigmoid", sigmoid_scale=1.3),
    "sigmoid_0.6": dict(weighting_scheme="sigmoid", sigmoid_scale=0.6),
    "logit_normal": dict(weighting_scheme="logit_normal", logit_mean=-0.5, logit_std=1.2),
    "mode": dict(weighting_scheme="mode", mode_scale=1.29),
    "uniform": dict(weighting_scheme="uniform"),
}


@pytest.mark.parametrize("method", list(METHODS))
@pytest.mark.parametrize("scheme", list(DENSITY_SCHEMES))
def test_density_variance_reduction_keeps_each_schemes_distribution(scheme, method):
    kw = DENSITY_SCHEMES[scheme]
    torch.manual_seed(1)
    ref = ctf.compute_density_for_timestep_sampling(batch_size=N_REF, **kw)
    torch.manual_seed(2)
    got = ctf.compute_density_for_timestep_sampling(batch_size=N, **kw, **_density_kwargs(method))
    assert got.shape == (N,) and got.dtype == torch.float32
    assert _ks(got, ref) < _tol(method), (scheme, method, _ks(got, ref))


FLUX_CASES = {
    "sigmoid_1.0": ("sigmoid", dict(sigmoid_scale=1.0)),
    "sigmoid_1.3": ("sigmoid", dict(sigmoid_scale=1.3)),
    "preset_content": ("sigmoid", dict(_sigmoid_preset="content")),
    "uniform": ("uniform", {}),
    "shift": ("shift", dict(sigmoid_scale=1.3, discrete_flow_shift=3.0)),
    "flux_shift": ("flux_shift", dict(sigmoid_scale=1.0)),
    "hump": ("hump", dict(hump_center=0.4)),
    "sigma_logit_normal": ("sigma", dict(weighting_scheme="logit_normal", logit_mean=-0.5, logit_std=1.2)),
    "sigma_mode": ("sigma", dict(weighting_scheme="mode")),
}


@pytest.mark.parametrize("method", ["sobol", "halton", "stratified", "antithetic", "antithetic+sobol"])
@pytest.mark.parametrize("case", list(FLUX_CASES))
def test_flux_sampler_variance_reduction_keeps_distribution(case, method):
    """flux_train_utils.get_noisy_model_input_and_timesteps is the Anima / Flux / MOSS sampler."""
    sampling, kw = FLUX_CASES[case]
    torch.manual_seed(1)
    ref = _sigmas(flux_train_utils, _flow_args(sampling, **kw), N_REF)
    torch.manual_seed(2)
    got = _sigmas(flux_train_utils, _flow_args(sampling, **kw, **METHODS[method]), N)
    assert _ks(got, ref) < _tol(method), (case, method, _ks(got, ref))


LUMINA_CASES = {
    "sigmoid_1.3": ("sigmoid", dict(sigmoid_scale=1.3)),
    "shift": ("shift", dict(sigmoid_scale=1.0)),
    "nextdit_shift": ("nextdit_shift", {}),
    "flux_shift": ("flux_shift", {}),
    "hump": ("hump", {}),
    "sigma_logit_normal": ("sigma", dict(weighting_scheme="logit_normal")),
}


@pytest.mark.parametrize("method", ["sobol", "stratified", "antithetic+sobol"])
@pytest.mark.parametrize("case", list(LUMINA_CASES))
def test_lumina_sampler_variance_reduction_keeps_distribution(case, method):
    sampling, kw = LUMINA_CASES[case]
    torch.manual_seed(1)
    ref = _sigmas(lumina_train_util, _flow_args(sampling, **kw), N_REF)
    torch.manual_seed(2)
    got = _sigmas(lumina_train_util, _flow_args(sampling, **kw, **METHODS[method]), N)
    assert _ks(got, ref) < _tol(method), (case, method, _ks(got, ref))


# ---------------------------------------------------------------------------------------------------------------------
# stratified: one base point per stratum, strata permuted over the batch
# ---------------------------------------------------------------------------------------------------------------------
def _base_u(sigmas, weighting_scheme, sigmoid_scale=1.0, logit_mean=0.0, logit_std=1.0):
    """The base uniform behind a sigma (the scheme's CDF), float64."""
    s = sigmas.double()
    if weighting_scheme == "uniform":
        return s
    logit = torch.log(s / (1 - s))
    z = logit / sigmoid_scale if weighting_scheme == "sigmoid" else (logit - logit_mean) / logit_std
    return torch.special.ndtr(z)


@pytest.mark.parametrize("scheme,kw", [("sigmoid", dict(sigmoid_scale=1.0)), ("sigmoid", dict(sigmoid_scale=1.3)),
                                       ("logit_normal", dict(logit_mean=0.3, logit_std=0.8)), ("uniform", {})])
def test_density_stratified_puts_one_point_in_every_stratum(scheme, kw):
    torch.manual_seed(3)
    for _ in range(20):
        sig = ctf.compute_density_for_timestep_sampling(scheme, 16, stratified=True, **kw)
        strata = (_base_u(sig, scheme, **kw) * 16).floor().long()
        assert torch.equal(torch.sort(strata).values, torch.arange(16)), (scheme, strata)


@pytest.mark.parametrize("sampling,scale", [("sigmoid", 1.0), ("sigmoid", 1.3), ("shift", 1.0), ("flux_shift", 1.0)])
@pytest.mark.parametrize("module", [flux_train_utils, lumina_train_util])
def test_sampler_stratified_puts_one_point_in_every_stratum(module, sampling, scale):
    """HEAD took logit(u) / scale then sigmoid(scale * .): the uniform stratum points themselves, not sigmoid strata."""
    torch.manual_seed(4)
    args = _flow_args(sampling, sigmoid_scale=scale, discrete_flow_shift=1.0, stratified_timestep_sampling=True)
    for _ in range(10):
        # latents 2x2 -> flux_shift mu = 0.5 + ..., undo it below through the shift-free sampling where possible
        sig = _sigmas(module, args, 16)
        if sampling == "flux_shift":
            mu = flux_train_utils.get_lin_function(y1=0.5, y2=1.15)(1)
            # time_shift(mu, 1, t) = e^mu / (e^mu + 1/t - 1)  ->  t = 1 / (e^mu / s - e^mu + 1)
            e = torch.exp(torch.tensor(mu, dtype=torch.float64))
            sig = 1.0 / (e / sig.double() - e + 1.0)
        strata = (_base_u(sig, "sigmoid", sigmoid_scale=scale) * 16).floor().long()
        assert torch.equal(torch.sort(strata).values, torch.arange(16)), (module.__name__, sampling, strata)


def test_stratified_strata_are_permuted_over_the_batch():
    """Every row is marginally U(0,1): HEAD gave row 0 always the lowest stratum."""
    torch.manual_seed(5)
    first = torch.stack([ctf.compute_density_for_timestep_sampling("uniform", 4, stratified=True)[0] for _ in range(400)])
    assert abs(float(first.mean()) - 0.5) < 0.05
    assert float((first >= 0.25).double().mean()) > 0.6


def test_hump_honours_stratified_and_antithetic():
    """hump used to ignore every flag (multinomial); now the inverse CDF of the same discrete distribution."""
    torch.manual_seed(6)
    plain, strat = [], []
    for _ in range(200):
        plain.append(float(_sigmas(flux_train_utils, _flow_args("hump"), 16).mean()))
        strat.append(float(_sigmas(flux_train_utils, _flow_args("hump", stratified_timestep_sampling=True), 16).mean()))
    assert torch.tensor(strat).var() < 0.2 * torch.tensor(plain).var()
    # the hump centred on 0.5 is symmetric, so the mirrored base (u, 1-u) gives sigma pairs summing to 1 (one grid step)
    sig = _sigmas(flux_train_utils, _flow_args("hump", hump_center=0.5, antithetic_timestep_sampling=True), 8)
    assert torch.all((sig[:4] + sig[4:] - 1).abs() <= 2.0 / 999)


@pytest.mark.parametrize("module", [flux_train_utils, lumina_train_util])
def test_hump_inverse_cdf_never_picks_a_zero_probability_point(module, monkeypatch):
    """hump_center 0.2 gives the upper end of the grid probability 0; a base uniform of 0 or (rounded) 1 must still land
    on points multinomial could draw."""
    monkeypatch.setattr(ctf, "compute_density_for_timestep_sampling",
                        lambda **kw: torch.tensor([0.0, 0.5, 1.0, 1.0 - 2**-24], device=kw["device"]))
    sig = _sigmas(module, _flow_args("hump", hump_center=0.2, stratified_timestep_sampling=True), 4)
    x = torch.linspace(0, 1, 1000)
    p = (-7.7 * ((x - 0.2) ** 2) + 2).clamp(min=0)
    idx = torch.round(sig * 999).long()
    assert torch.all(p[idx] > 0), (sig, p[idx])
    assert idx[0] == 0 and idx[2] == int(torch.nonzero(p).max())


# ---------------------------------------------------------------------------------------------------------------------
# antithetic: mirrored base pairs for every scheme, composing with QMC on every sampler branch
# ---------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("module", [flux_train_utils, lumina_train_util])
@pytest.mark.parametrize("sampling", ["sigmoid", "uniform", "shift", "flux_shift"])
def test_antithetic_composes_with_qmc_on_every_branch(module, sampling):
    """HEAD: antithetic won on these branches and no QMC point was drawn. Now ceil(B/2) points, mirrored."""
    args = _flow_args(sampling, sigmoid_scale=1.3, discrete_flow_shift=1.0, antithetic_timestep_sampling=True,
                      qmc_timestep_sampling="sobol", qmc_seed=77)
    sig = _sigmas(module, args, 8).double()
    assert ctf._QMCSequenceManager(method="sobol", seed=77, rank=0)._draw_count == 4
    if sampling == "flux_shift":
        mu = flux_train_utils.get_lin_function(y1=0.5, y2=1.15)(1)
        e = torch.exp(torch.tensor(mu, dtype=torch.float64))
        sig = 1.0 / (e / sig - e + 1.0)
    if sampling == "uniform":
        torch.testing.assert_close(sig[:4] + sig[4:], torch.ones(4, dtype=torch.float64), atol=1e-6, rtol=0)
    else:
        logit = torch.log(sig / (1 - sig))
        torch.testing.assert_close(logit[:4] + logit[4:], torch.zeros(4, dtype=torch.float64), atol=1e-4, rtol=0)


# ---------------------------------------------------------------------------------------------------------------------
# batch size 1 (the Anima recipe trains one row per forward)
# ---------------------------------------------------------------------------------------------------------------------
FLUX_SAMPLINGS = ["sigmoid", "uniform", "shift", "flux_shift", "hump", "sigma"]


@pytest.mark.parametrize("flags", [dict(antithetic_timestep_sampling=True), dict(stratified_timestep_sampling=True),
                                   dict(antithetic_timestep_sampling=True, stratified_timestep_sampling=True)])
@pytest.mark.parametrize("module,sampling", [(flux_train_utils, s) for s in FLUX_SAMPLINGS]
                         + [(lumina_train_util, s) for s in FLUX_SAMPLINGS + ["nextdit_shift"]])
def test_within_batch_flags_do_nothing_at_one_row(module, sampling, flags):
    """Antithetic pairs and strata live inside one forward: one row is the plain draw, bit for bit (HEAD's stratified
    sigmoid / shift / flux_shift turned that row into a uniform draw)."""
    outs = []
    for extra in ({}, flags):
        torch.manual_seed(8)
        latents = torch.zeros(1, 4, 8, 8)
        outs.append(module.get_noisy_model_input_and_timesteps(_flow_args(sampling, sigmoid_scale=1.3, **extra), SCHED,
                                                               latents, torch.ones_like(latents), "cpu", torch.float32))
    for plain, flagged in zip(*outs):
        assert torch.equal(plain, flagged)


@pytest.mark.parametrize("scheme", ["uniform", "sigmoid", "logit_normal", "mode"])
def test_density_within_batch_flags_do_nothing_at_one_row(scheme):
    kwargs = dict(weighting_scheme=scheme, batch_size=1, logit_mean=0.0, logit_std=1.0, mode_scale=1.29, sigmoid_scale=1.3)
    torch.manual_seed(11)
    plain = ctf.compute_density_for_timestep_sampling(**kwargs)
    for extra in ({"antithetic": True}, {"stratified": True}, {"antithetic": True, "stratified": True}):
        torch.manual_seed(11)
        assert torch.equal(ctf.compute_density_for_timestep_sampling(**kwargs, **extra), plain)


@pytest.mark.parametrize("method", ["sobol", "halton", "sobol_jittered"])
def test_qmc_spreads_one_row_steps_over_the_range(method):
    """QMC's sequence advances across calls, so at batch size 1 consecutive steps (the micro-steps of one gradient
    accumulation) take consecutive low-discrepancy points. HEAD dropped QMC for one row: no point was ever drawn."""
    args = _flow_args("sigmoid", sigmoid_scale=1.0, qmc_timestep_sampling=method, qmc_seed=3)
    sig = torch.cat([_sigmas(flux_train_utils, args, 1) for _ in range(64)])
    assert ctf._QMCSequenceManager(method=method, seed=3, rank=0)._draw_count == 64
    base = _base_u(sig, "sigmoid")
    assert (base * 16).floor().long().unique().numel() == 16  # every 1/16 of the range within 64 steps
    torch.manual_seed(1)
    ref = _sigmas(flux_train_utils, _flow_args("sigmoid", sigmoid_scale=1.0), N_REF)
    more = torch.cat([sig, torch.cat([_sigmas(flux_train_utils, args, 1) for _ in range(960)])])
    assert _ks(more, ref) < 0.02


@pytest.mark.parametrize("module,sampling", [(flux_train_utils, s) for s in FLUX_SAMPLINGS]
                         + [(lumina_train_util, s) for s in FLUX_SAMPLINGS + ["nextdit_shift"]])
def test_qmc_uses_the_ddp_rank_on_every_branch(module, sampling, monkeypatch):
    """HEAD: the flux weighting branch ("sigma") and every Lumina QMC call drew rank 0's sequence on every rank."""
    monkeypatch.setattr(module, "PartialState", lambda: types.SimpleNamespace(process_index=1))
    _sigmas(module, _flow_args(sampling, weighting_scheme="logit_normal", qmc_timestep_sampling="sobol", qmc_seed=5), 4)
    keys = set(ctf._QMCSequenceManager._instances)
    assert ("sobol", 5, 1) in keys and ("sobol", 5, 0) not in keys, (module.__name__, sampling, keys)


# ---------------------------------------------------------------------------------------------------------------------
# the default path (no flag) is HEAD bit for bit
# ---------------------------------------------------------------------------------------------------------------------
def _recipe_args():
    import toml

    import anima_train_network

    args = anima_train_network.setup_parser().parse_args([])
    found = [f for f in RECIPE_FILES if os.path.isfile(os.path.join(RECIPE_DIR, f))]
    for name in found:  # only the last --config_file is read; both files carry the same sampling settings
        with open(os.path.join(RECIPE_DIR, name), encoding="utf-8") as f:
            cfg = toml.load(f)
        flat = {}
        for key, value in cfg.items():
            flat.update(value) if isinstance(value, dict) else flat.__setitem__(key, value)
        for key, value in flat.items():
            if hasattr(args, key):
                setattr(args, key, value)
    if not found:  # the recipe's sampling settings, as of 2026-12-03
        args.timestep_sampling, args.sigmoid_scale = "sigmoid", 1.0
    timestep_presets.resolve(args)
    assert args.timestep_sampling == "sigmoid" and float(args.sigmoid_scale) == 1.0
    assert not args.antithetic_timestep_sampling and not args.stratified_timestep_sampling
    assert args.qmc_timestep_sampling is None and timestep_presets.active_sigmoid_preset(args) is None
    return args


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("shape", [(1, 16, 128, 96), (1, 16, 1, 96, 128), (2, 16, 64, 64)])
def test_recipe_sampler_is_head_bit_for_bit(head, shape, dtype):
    """The Anima recipe (config_anima29.toml + config_anima29_const_bcoff.toml: sigmoid, sigmoid_scale 1.0, no
    variance-reduction flag) through the Anima sampler: training draws, validation-style fixed timesteps, is_train=False."""
    args = _recipe_args()
    latents = torch.randn(*shape)
    noise = torch.randn(*shape)
    for kw in (dict(is_train=True), dict(is_train=False), dict(fixed_timesteps=torch.full((shape[0],), 500.0))):
        for seed in range(5):
            outs = []
            for module in (head.flux, flux_train_utils):
                torch.manual_seed(seed)
                out = module.get_noisy_model_input_and_timesteps(args, SCHED, latents, noise, "cpu", dtype, **kw)
                outs.append(out + (torch.rand(3),))  # the RNG stream after the call matches too
            for old, new in zip(*outs):
                assert torch.equal(old, new)


DEFAULT_CASES = [("sigmoid", dict(sigmoid_scale=1.0)), ("sigmoid", dict(sigmoid_scale=1.3)),
                 ("sigmoid", dict(_sigmoid_preset="style")), ("uniform", {}), ("shift", dict(sigmoid_scale=1.3)),
                 ("flux_shift", {}), ("hump", dict(hump_center=0.3)), ("nextdit_shift", {}),
                 ("sigma", dict(weighting_scheme="logit_normal", logit_mean=0.2, logit_std=1.1)),
                 ("sigma", dict(weighting_scheme="mode")), ("sigma", dict(weighting_scheme="uniform"))]


@pytest.mark.parametrize("bsz", [1, 3, 8])
@pytest.mark.parametrize("case", range(len(DEFAULT_CASES)))
@pytest.mark.parametrize("which", ["flux", "lumina"])
def test_default_branches_are_head_bit_for_bit(head, which, case, bsz):
    sampling, kw = DEFAULT_CASES[case]
    if which == "flux" and sampling == "nextdit_shift":
        pytest.skip("Lumina-only sampling")
    if which == "lumina" and "_sigmoid_preset" in kw:
        pytest.skip("presets are flux / Anima / MOSS only")
    new_mod = flux_train_utils if which == "flux" else lumina_train_util
    old_mod = getattr(head, which)
    latents, noise = torch.randn(bsz, 4, 6, 10), torch.randn(bsz, 4, 6, 10)
    for args in (_flow_args(sampling, **kw), _flow_args(sampling, ip_noise_gamma=0.05, **kw)):
        outs = []
        for module in (old_mod, new_mod):
            torch.manual_seed(13)
            outs.append(module.get_noisy_model_input_and_timesteps(args, SCHED, latents, noise, "cpu", torch.float32)
                        + (torch.rand(3),))
        for old, new in zip(*outs):
            assert torch.equal(old, new)


@pytest.mark.parametrize("bsz", [1, 2, 5, 8])
@pytest.mark.parametrize("scheme", ["uniform", "sigmoid", "logit_normal", "mode", "none"])
@pytest.mark.parametrize("antithetic", [False, True])
def test_density_plain_and_antithetic_draws_are_head_bit_for_bit(head, scheme, bsz, antithetic):
    kwargs = dict(weighting_scheme=scheme, batch_size=bsz, logit_mean=0.1, logit_std=0.9, mode_scale=1.29,
                  sigmoid_scale=1.3, antithetic=antithetic)
    torch.manual_seed(21)
    old = (head.ctf.compute_density_for_timestep_sampling(**kwargs), torch.rand(3))
    torch.manual_seed(21)
    new = (ctf.compute_density_for_timestep_sampling(**kwargs), torch.rand(3))
    assert torch.equal(old[0], new[0]) and torch.equal(old[1], new[1])


def _train_util_flow_args(distribution):
    return argparse.Namespace(
        noise_offset=None, noise_offset_random_strength=False, multires_noise_iterations=None,
        multires_noise_discount=0.3, adaptive_noise_scale=None, ip_noise_gamma=None,
        ip_noise_gamma_random_strength=False, min_timestep=None, max_timestep=None, flow_model=True, flow_use_ot=False,
        flow_timestep_distribution=distribution, flow_logit_mean=0.0, flow_logit_std=1.0, flow_mode_scale=1.29,
        antithetic_timestep_sampling=False, stratified_timestep_sampling=False, flow_uniform_shift=False,
        flow_uniform_static_ratio=2.0,
    )


@pytest.mark.parametrize("distribution", ["logit_normal", "uniform", "mode"])
def test_train_util_flow_and_sd3_default_paths_are_head_bit_for_bit(head, distribution, monkeypatch):
    """train_util.get_noise_noisy_latents_and_timesteps (SDXL --flow_model) and sd3_train_utils call the canonical
    density function: with HEAD's version swapped in they give the same tensors as with the fixed one."""
    sched = types.SimpleNamespace(config=types.SimpleNamespace(num_train_timesteps=1000),
                                  alphas_cumprod=torch.ones(1000))
    latents = torch.randn(3, 4, 8, 8)
    runs = []
    for density_module in (head.ctf, ctf):
        monkeypatch.setattr(train_util, "custom_train_functions", density_module)
        torch.manual_seed(31)
        runs.append(train_util.get_noise_noisy_latents_and_timesteps(_train_util_flow_args(distribution), sched,
                                                                     latents) + (torch.rand(3),))
    monkeypatch.undo()
    for old, new in zip(*runs):
        assert torch.equal(old, new)

    sd3_args = argparse.Namespace(weighting_scheme=distribution, logit_mean=0.0, logit_std=1.0, mode_scale=1.29,
                                  min_timestep=None, max_timestep=None, training_shift=1.0)
    runs = []
    for density_module in (head.ctf, ctf):
        monkeypatch.setattr(sd3_train_utils, "custom_train_functions", density_module)
        torch.manual_seed(32)
        runs.append(sd3_train_utils.get_noisy_model_input_and_timesteps(sd3_args, latents, torch.randn_like(latents),
                                                                        "cpu", torch.float32) + (torch.rand(3),))
    for old, new in zip(*runs):
        assert torch.equal(old, new)
