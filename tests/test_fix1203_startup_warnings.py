"""CPU tests: start-up warnings for options that change nothing in the run (fix 2026-12-03, group B). Warnings only:
no option is changed.

a) train_network.batch_one_noop_messages: options that act only between the rows of one forward, set while every
   forward has one row (train_network.max_rows_per_forward over the training datasets' bucket batches). Each listed
   option's premise is checked against the code here, so a library change that makes one of them act at batch 1 fails
   a test instead of leaving a false warning.
b) anima_train_network.anima_ignored_option_messages: loss / noise options of the shared parser the Anima path never
   reads (noise offset / multires noise, zero_terminal_snr, v_parameterization, the DDPM loss weightings, the SD-family
   timestep distribution and Rectified Flow options, min/max_timestep without the adaptive sampler, discrete_flow_shift
   with a timestep_sampling that ignores it).

With the current recipe (config_anima29_const_bcoff.toml as start_hf.ps1 / start_const.ps1 launch it, dataset batch 1)
no new warning fires: AnimaNetworkTrainer.assert_extra_args logs exactly what anima_train_network.py of commit 6b4341ec
logged.

Run: CUDA_VISIBLE_DEVICES=-1 venv_t214/Scripts/python.exe -m pytest -p no:cacheprovider --basetemp=<scratch dir>
     tests/test_fix1203_startup_warnings.py
"""
import argparse
import ast
import copy
import importlib.util
import inspect
import logging
import os
import subprocess
import sys
import textwrap
import types
from typing import NamedTuple

import pytest
import torch

import anima_train_network
import train_network
from library import anchor_loss, custom_train_functions, dist_match, flux_train_utils, train_util

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE_COMMIT = "6b4341ec"  # the trainer before the 12-03 fixes
LAUNCHER = os.environ.get("SD_SCRIPTS_TEST_LAUNCHER", os.path.dirname(os.path.dirname(REPO)))
RECIPE = os.path.join(LAUNCHER, "config_anima29_const_bcoff.toml")
if not os.path.isfile(RECIPE):
    RECIPE = os.path.join(LAUNCHER, "_archive", "configs", os.path.basename(RECIPE))
BASE_CONFIG = os.path.join(LAUNCHER, "config_anima29.toml")
RECIPE_DATA = os.path.join(os.path.dirname(LAUNCHER), "Dconfig", "enaa97_gemini_study_dataset_config.toml")

# a value that would matter on another model, per option of anima_train_network.ANIMA_IGNORED_OPTION_GROUPS
ANIMA_SET_VALUES = {
    "noise_offset": 0.05, "noise_offset_random_strength": True, "adaptive_noise_scale": 0.01,
    "multires_noise_iterations": 6, "multires_noise_discount": 0.5, "zero_terminal_snr": True,
    "v_parameterization": True, "scale_v_pred_loss_like_noise_pred": True, "v_pred_like_loss": 0.1,
    "debiased_estimation_loss": True, "timestep_distribution": "logit_normal", "logit_normal_mean": 0.5,
    "logit_normal_std": 1.0, "flow_model": True, "flow_timestep_distribution": "uniform", "flow_logit_mean": 0.2,
    "flow_logit_std": 1.5, "flow_uniform_shift": True, "flow_uniform_base_pixels": 262144.0,
    "flow_uniform_static_ratio": 2.5,
}


def _load_baseline(name, tmp_path_factory):
    try:
        src = subprocess.run(["git", "show", f"{BASE_COMMIT}:{name}.py"], cwd=REPO, capture_output=True,
                             check=True, env=os.environ.copy()).stdout
    except (OSError, subprocess.CalledProcessError):
        pytest.skip(f"commit {BASE_COMMIT} is not available")
    path = tmp_path_factory.mktemp("baseline") / f"{name}_{BASE_COMMIT}.py"
    path.write_bytes(src)
    spec = importlib.util.spec_from_file_location(f"{name}_{BASE_COMMIT}", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def baseline_anima(tmp_path_factory):
    """anima_train_network.py of BASE_COMMIT (its NetworkTrainer base is the current train_network; assert_extra_args
    does not call it)."""
    return _load_baseline("anima_train_network", tmp_path_factory)


@pytest.fixture(scope="module")
def recipe_args():
    """The parsed launch of the current recipe (start_hf.ps1 without --hf_scale = start_const.ps1 run A)."""
    for path in (RECIPE, BASE_CONFIG, RECIPE_DATA):
        if not os.path.isfile(path):
            pytest.skip(f"recipe file missing: {path}")
    argv = ["anima_train_network.py", "--config_file", BASE_CONFIG, "--dataset_config", RECIPE_DATA,
            "--output_dir", "unused", "--output_name=dry", "--vae_chunk_size=64", "--vae_disable_cache",
            "--max_train_epochs=10", "--lr_warmup_steps=73", "--learning_rate=2e-06", "--config_file=" + RECIPE]
    saved = sys.argv
    sys.argv = argv  # read_config_from_file re-parses sys.argv over the TOML values
    try:
        parser = anima_train_network.setup_parser()
        args = train_util.read_config_from_file(parser.parse_args(argv[1:]), parser)
    finally:
        sys.argv = saved
    assert args.loss_type == "l2" and args.timestep_sampling == "sigmoid" and args.sigmoid_scale == 1.0
    return args


def _recipe_batch_sizes():
    import toml

    with open(RECIPE_DATA, encoding="utf-8") as f:
        config = toml.load(f)
    sizes = [d.get("batch_size", config.get("general", {}).get("batch_size")) for d in config["datasets"]]
    sizes += [s.get("batch_size") for d in config["datasets"] for s in d.get("subsets", []) if "batch_size" in s]
    return sizes


def _warnings(caplog, call):
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        call()
    return [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING]


def _assert_extra_args(module, args):
    group = types.SimpleNamespace(is_text_encoder_output_cacheable=lambda **kwargs: True,
                                  verify_bucket_reso_steps=lambda steps: None, datasets=[])
    module.AnimaNetworkTrainer().assert_extra_args(args, group, None)


# ---------------------------------------------------------------------------------------------------------------------
# the current recipe: no new warning
# ---------------------------------------------------------------------------------------------------------------------


def test_recipe_fires_no_new_warning(recipe_args, baseline_anima, caplog):
    assert all(size == 1 for size in _recipe_batch_sizes()), "the recipe's dataset TOML trains at batch_size 1"
    assert anima_train_network.anima_ignored_option_messages(recipe_args) == []
    assert train_network.batch_one_noop_messages(recipe_args, 1) == []
    for extra in ({}, {"hf_scale": 1.0}):  # start_const.ps1 run A and start_hf.ps1
        args = copy.deepcopy(recipe_args)
        for key, value in extra.items():
            setattr(args, key, value)
        base_args = copy.deepcopy(args)
        now = _warnings(caplog, lambda: _assert_extra_args(anima_train_network, args))
        before = _warnings(caplog, lambda: _assert_extra_args(baseline_anima, base_args))
        assert now == before
        assert vars(args) == vars(base_args), "warnings only: assert_extra_args changes args as before"


# ---------------------------------------------------------------------------------------------------------------------
# b) Anima: options of the shared parser it never reads
# ---------------------------------------------------------------------------------------------------------------------


def _anima_defaults():
    return anima_train_network.setup_parser().parse_args([])


def test_anima_table_matches_the_parser():
    """Every option of the table exists in the Anima parser and its default is one of the values that change nothing
    (so an unset option never warns)."""
    defaults = vars(_anima_defaults())
    names = [name for options, _ in anima_train_network.ANIMA_IGNORED_OPTION_GROUPS for name, _ in options]
    assert sorted(names) == sorted(ANIMA_SET_VALUES)
    for options, _ in anima_train_network.ANIMA_IGNORED_OPTION_GROUPS:
        for name, inert in options:
            assert name in defaults, name
            assert defaults[name] in inert, (name, defaults[name], inert)
    assert anima_train_network.anima_ignored_option_messages(_anima_defaults()) == []


@pytest.mark.parametrize("name", sorted(ANIMA_SET_VALUES) + ["min_timestep", "max_timestep", "discrete_flow_shift"])
def test_each_anima_ignored_option_warns_once(name, recipe_args, baseline_anima, caplog):
    value = {"min_timestep": 100, "max_timestep": 900, "discrete_flow_shift": 3.0}.get(name, ANIMA_SET_VALUES.get(name))
    args = copy.deepcopy(recipe_args)
    setattr(args, name, value)
    before = _warnings(caplog, lambda: _assert_extra_args(baseline_anima, copy.deepcopy(args)))
    now = _warnings(caplog, lambda: _assert_extra_args(anima_train_network, args))
    new = [m for m in now if m not in before]
    assert len(new) == 1 and len(now) == len(before) + 1, now
    assert f"--{name}" in new[0] and "has no effect" in new[0]


def test_anima_group_members_share_one_warning():
    args = _anima_defaults()
    args.noise_offset, args.multires_noise_iterations, args.debiased_estimation_loss = 0.1, 6, True
    messages = anima_train_network.anima_ignored_option_messages(args)
    assert len(messages) == 2
    assert "--noise_offset 0.1 / --multires_noise_iterations 6" in messages[0] and "--debiased_estimation_loss" in messages[1]


def test_anima_conditions_that_do_apply_do_not_warn():
    args = _anima_defaults()
    args.min_timestep, args.max_timestep = 0, 1000  # the full range (the recipe's values)
    args.discrete_flow_shift = 3.0
    for sampling in ("shift", "sigma"):  # these modes apply the shift
        args.timestep_sampling = sampling
        assert anima_train_network.anima_ignored_option_messages(args) == []
    args.timestep_sampling, args.adaptive_timestep_sampling, args.min_timestep = "sigmoid", True, 200
    assert anima_train_network.anima_ignored_option_messages(args) == []  # the adaptive sampler reads min_timestep
    args.adaptive_timestep_sampling = False
    for flag in ("ip_noise_gamma", "min_snr_gamma", "flow_use_ot", "contrastive_flow_matching", "loss_type"):
        assert flag not in " ".join(n for options, _ in anima_train_network.ANIMA_IGNORED_OPTION_GROUPS for n, _ in options)


def test_anima_messages_never_change_args():
    args = _anima_defaults()
    for name, value in ANIMA_SET_VALUES.items():
        setattr(args, name, value)
    args.min_timestep, args.discrete_flow_shift = 100, 3.0
    before = copy.deepcopy(vars(args))
    assert len(anima_train_network.anima_ignored_option_messages(args)) == 8
    assert vars(args) == before


def test_anima_paths_read_none_of_the_ignored_options():
    """The premise, from the source: the Anima trainer and the sampler it uses read none of the table's options (the
    base trainer reads them only in methods Anima overrides: get_noise_pred_and_target, post_process_loss,
    get_noise_scheduler)."""
    names = [name for options, _ in anima_train_network.ANIMA_IGNORED_OPTION_GROUPS for name, _ in options]
    sources = [inspect.getsource(anima_train_network.AnimaNetworkTrainer),
               inspect.getsource(flux_train_utils.get_noisy_model_input_and_timesteps)]
    for name in names:
        for src in sources:
            assert f"args.{name}" not in src and f'"{name}"' not in src, name
    for method in ("get_noise_pred_and_target", "post_process_loss", "get_noise_scheduler"):
        assert method in vars(anima_train_network.AnimaNetworkTrainer), method
    for name in ("min_timestep", "max_timestep"):
        assert f"args.{name}" not in inspect.getsource(flux_train_utils.get_noisy_model_input_and_timesteps)


# ---------------------------------------------------------------------------------------------------------------------
# a) options that do nothing with one row per forward
# ---------------------------------------------------------------------------------------------------------------------


# the options whose batch-1 premise the tests below check
BATCH_ONE_NAMES = ["contrastive_flow_matching", "flow_use_ot", "antithetic_timestep_sampling",
                   "stratified_timestep_sampling", "antithetic_noise_pairing", "anchor_snr_weighting", "adv_snr_weighting"]


def test_batch_one_table():
    assert [name for name, _ in train_network.BATCH_ONE_NOOP_OPTIONS] == BATCH_ONE_NAMES
    for parser in (train_network.setup_parser(), anima_train_network.setup_parser()):
        dests = {action.dest for action in parser._actions}
        assert set(BATCH_ONE_NAMES) <= dests
    defaults = train_network.setup_parser().parse_args([])
    assert train_network.batch_one_noop_messages(defaults, 1) == []  # nothing set, nothing logged


@pytest.mark.parametrize("name", BATCH_ONE_NAMES)
def test_each_batch_one_option_warns_once(name, recipe_args):
    args = copy.deepcopy(recipe_args)
    setattr(args, name, True)  # all store_true flags
    messages = train_network.batch_one_noop_messages(args, 1)
    assert len(messages) == 1 and messages[0].startswith(f"--{name} has no effect with one row per forward")
    assert train_network.batch_one_noop_messages(args, 2) == []
    assert train_network.batch_one_noop_messages(args, 0) == []


class _BBI(NamedTuple):
    bucket_index: int
    bucket_batch_size: int
    batch_index: int


def _dataset(bucket_sizes, batch_size, delegate=False, indices=True):
    buckets = [[f"b{b}_{i}" for i in range(n)] for b, n in enumerate(bucket_sizes)]
    idx = [_BBI(b, batch_size, k) for b, bucket in enumerate(buckets) for k in range(-(-len(bucket) // batch_size))]
    ds = types.SimpleNamespace(batch_buckets=buckets, all_buckets_indices=idx if indices else [],
                               buckets_indices=list(idx) if indices else [], batch_size=batch_size)
    return types.SimpleNamespace(dreambooth_dataset_delegate=ds, batch_size=batch_size) if delegate else ds


def test_max_rows_per_forward():
    args = argparse.Namespace(train_batch_size=1)
    one = types.SimpleNamespace(datasets=[_dataset([5, 3], 1), _dataset([4], 1, delegate=True)])
    assert train_network.max_rows_per_forward(args, one) == 1
    # batch_size 4 but every bucket holds one image: every forward has one row
    assert train_network.max_rows_per_forward(args, types.SimpleNamespace(datasets=[_dataset([1, 1, 1], 4)])) == 1
    assert train_network.max_rows_per_forward(args, types.SimpleNamespace(datasets=[_dataset([1, 3], 4)])) == 3
    assert train_network.max_rows_per_forward(args, types.SimpleNamespace(datasets=[_dataset([9], 4)])) == 4
    mixed = types.SimpleNamespace(datasets=[_dataset([5], 1), _dataset([6], 2, delegate=True)])
    assert train_network.max_rows_per_forward(args, mixed) == 2
    # no bucket batch list (a --dataset_class dataset): its batch_size, at least --train_batch_size
    bare = types.SimpleNamespace(datasets=[_dataset([3], 1, indices=False)])
    assert train_network.max_rows_per_forward(args, bare) == 1
    assert train_network.max_rows_per_forward(argparse.Namespace(train_batch_size=2), bare) == 2


def test_train_logs_the_batch_one_warnings_once_after_the_dataset_checks():
    """NetworkTrainer.train (from its AST): one loop logs batch_one_noop_messages(args, max_rows_per_forward(args,
    train_dataset_group)) with logger.warning, after assert_extra_args and the --step_rows messages."""
    tree = ast.parse(textwrap.dedent(inspect.getsource(train_network.NetworkTrainer.train)))
    loops = [n for n in ast.walk(tree) if isinstance(n, ast.For)
             and ast.unparse(n.iter) == "batch_one_noop_messages(args, max_rows_per_forward(args, train_dataset_group))"]
    assert len(loops) == 1 and [ast.unparse(s) for s in loops[0].body] == ["logger.warning(message)"]
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)]
    line = {ast.unparse(n.func): n.lineno for n in calls}
    assert line["self.assert_extra_args"] < line["micro_batch.step_rows_messages"] < loops[0].lineno
    assert sum(ast.unparse(n.func) == "batch_one_noop_messages" for n in calls) == 1
    tree = ast.parse(textwrap.dedent(inspect.getsource(anima_train_network.AnimaNetworkTrainer.assert_extra_args)))
    assert sum(isinstance(n, ast.Call) and ast.unparse(n.func) == "anima_ignored_option_messages"
               for n in ast.walk(tree)) == 1


# --- the premises: each listed option really does nothing at batch 1 ------------------------------------------------


def _flux_args(**overrides):
    args = anima_train_network.setup_parser().parse_args([])
    for key, value in overrides.items():
        setattr(args, key, value)
    return args


@pytest.mark.parametrize("sampling", ["sigmoid", "uniform", "shift", "flux_shift", "sigma"])
@pytest.mark.parametrize("flags", [("antithetic_timestep_sampling",), ("stratified_timestep_sampling",),
                                   ("antithetic_timestep_sampling", "stratified_timestep_sampling")])
def test_anima_sampler_ignores_antithetic_and_stratified_at_batch_one(flags, sampling):
    """flux_train_utils.get_noisy_model_input_and_timesteps (the Anima / Flux sampler) at one row: bit for bit the plain
    draw of the branch. If this fails, the option acts at batch 1: drop it from train_network.BATCH_ONE_NOOP_OPTIONS."""
    scheduler = anima_train_network.AnimaNetworkTrainer().get_noise_scheduler(_flux_args(), torch.device("cpu"))
    latents, noise = torch.zeros(1, 4, 8, 8), torch.ones(1, 4, 8, 8)
    outs = []
    for on in (False, True):
        args = _flux_args(timestep_sampling=sampling, sigmoid_scale=1.3, discrete_flow_shift=3.0,
                          **{flag: on for flag in flags})
        torch.manual_seed(5)
        outs.append(flux_train_utils.get_noisy_model_input_and_timesteps(args, scheduler, latents, noise, "cpu",
                                                                         torch.float32))
    for plain, flagged in zip(*outs):
        assert torch.equal(plain, flagged)


@pytest.mark.parametrize("scheme", ["uniform", "sigmoid", "logit_normal", "mode"])
def test_density_drops_pairing_and_strata_for_one_row(scheme):
    """custom_train_functions.compute_density_for_timestep_sampling (the SD3 / train_util flow / weighting_scheme
    samplers call it directly): one row is the plain draw."""
    kwargs = dict(weighting_scheme=scheme, batch_size=1, logit_mean=0.0, logit_std=1.0, mode_scale=1.29)
    torch.manual_seed(11)
    plain = custom_train_functions.compute_density_for_timestep_sampling(**kwargs)
    for extra in ({"antithetic": True}, {"stratified": True}, {"antithetic": True, "stratified": True}):
        torch.manual_seed(11)
        assert torch.equal(custom_train_functions.compute_density_for_timestep_sampling(**kwargs, **extra), plain)


@pytest.mark.parametrize("sampling", ["sigmoid", "sigma"])
def test_qmc_acts_at_batch_one(sampling):
    """Why --qmc_timestep_sampling is not in BATCH_ONE_NOOP_OPTIONS: its sequence advances across calls, so at one row
    each step takes the next point (two steps differ from the plain draws and the manager counts the draws)."""
    seed = 9137 + len(sampling)
    key = ("sobol", seed, 0)
    custom_train_functions._QMCSequenceManager._instances.pop(key, None)
    scheduler = anima_train_network.AnimaNetworkTrainer().get_noise_scheduler(_flux_args(), torch.device("cpu"))
    latents, noise = torch.zeros(1, 4, 8, 8), torch.ones(1, 4, 8, 8)
    args = _flux_args(timestep_sampling=sampling, qmc_timestep_sampling="sobol", qmc_seed=seed)
    try:
        draws = [flux_train_utils.get_noisy_model_input_and_timesteps(args, scheduler, latents, noise, "cpu",
                                                                      torch.float32)[1] for _ in range(2)]
        assert key in custom_train_functions._QMCSequenceManager._instances, "a 1-row step must draw a QMC point"
        assert custom_train_functions._QMCSequenceManager._instances[key]._draw_count >= 2
        assert not torch.equal(draws[0], draws[1])
    finally:
        custom_train_functions._QMCSequenceManager._instances.pop(key, None)


def test_noise_pairing_ot_and_cfm_need_two_rows():
    noise = torch.randn(1, 4, 8, 8)
    assert custom_train_functions.apply_antithetic_noise_pairing(noise) is noise
    args = argparse.Namespace(antithetic_noise_pairing=True)
    assert custom_train_functions.maybe_apply_antithetic_noise_pairing(args, noise) is noise
    # cosine OT: every trainer path guards it with more than one row
    for src in (inspect.getsource(anima_train_network.AnimaNetworkTrainer.get_noise_pred_and_target),
                inspect.getsource(train_util.get_noise_noisy_latents_and_timesteps)):
        assert 'getattr(args, "flow_use_ot", False) and' in src and ("latents.size(0) > 1" in src or "b_size > 1" in src)
    # contrastive flow matching: the negatives are rolled rows of the forward
    assert "if args.contrastive_flow_matching and latents.size(0) > 1:" in inspect.getsource(
        train_network.NetworkTrainer.process_batch)


@pytest.mark.parametrize("sigma", [0.0, 0.05, 0.5, 0.93, 0.99])
def test_snr_gates_give_one_row_weight_one(sigma):
    t = torch.tensor([sigma])
    assert torch.equal(anchor_loss.anchor_snr_weights(t, "flow", timesteps_in_sigma=True), torch.ones(1))
    assert torch.equal(dist_match.adv_snr_weights(t, "flow", timesteps_in_sigma=True), torch.ones(1))
