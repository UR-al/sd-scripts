"""CPU tests of train_util.get_optimizer's optimizer_kwargs (fix 2026-12-03, group A).

get_optimizer(args, params, optimizer_kwargs: Dict = {}) wrote the parsed --optimizer_args and the defaults it fills in
(SGDNesterov momentum=0.9, Adafactor relative_step=True) into its shared default dict: the next optimizer built in the
same process without kwargs skipped its own --optimizer_args and got the first one's (seen in the 12-02 dry run that
built optimizers twice; tests/test_optimizer.py::test_all_supported_optimizers failed with AdamWScheduleFree getting
Adafactor's relative_step). It also changed a dict the caller passed. Now: optimizer_kwargs=None, a fresh dict per call.

Run: CUDA_VISIBLE_DEVICES=-1 venv_t214/Scripts/python.exe -B -m pytest tests/test_fix1203_optimizer_kwargs.py -q -p no:cacheprovider
"""
import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")

import inspect

import pytest
import torch

from library import train_util


def _args(*argv):
    from train_network import setup_parser

    return setup_parser().parse_args(list(argv))


def _param():
    return torch.nn.Parameter(torch.zeros(4, 4))


def test_default_is_none():
    assert inspect.signature(train_util.get_optimizer).parameters["optimizer_kwargs"].default is None


@pytest.mark.parametrize("name,arg", [
    ("SGDNesterov", "dampening=0.01"), ("SGDNesterov", "momentum=0.0"),
    ("SGDNesterov", "nesterov=True"), ("SGDNesterov8bit", "dampening=1"),
    ("SGDNesterov8bit", "momentum=1.0"), ("SGDNesterov8bit", "momentum=0"),
    ("SGDNesterov8bit", "weight_decay=-0.01"), ("SGDNesterov", "momentum='bad'"),
])
def test_invalid_nesterov_settings_are_refused_before_loading_weights(name, arg):
    args = _args("--optimizer_type", name, "--optimizer_args", arg)
    with pytest.raises(ValueError, match=arg.split("=")[0]):
        train_util.verify_training_args(args)


@pytest.mark.parametrize("name,opts", [
    ("SGDNesterov", ["dampening=0.0", "momentum=1.0", "weight_decay=0.01"]),
    ("SGDNesterov8bit", ["dampening=0.01", "weight_decay=0.01"]),
    ("torch.optim.SGD", ["dampening=0.1", "momentum=0"]),
])
def test_nesterov_preflight_preserves_supported_options(name, opts):
    args = _args("--optimizer_type", name, "--optimizer_args", *opts)
    train_util.verify_training_args(args)
    assert args.optimizer_args == opts


def test_second_call_parses_its_own_optimizer_args():
    first = _args("--optimizer_type", "AdamW", "--optimizer_args", "weight_decay=0.5", "betas=(0.8,0.9)")
    _, first_args, first_opt = train_util.get_optimizer(first, [_param()])
    assert first_opt.defaults["weight_decay"] == 0.5 and first_opt.defaults["betas"] == (0.8, 0.9)
    assert first_args == "weight_decay=0.5,betas=(0.8, 0.9)"

    second = _args("--optimizer_type", "AdamW")
    _, second_args, second_opt = train_util.get_optimizer(second, [_param()])
    assert second_args == ""
    assert second_opt.defaults["weight_decay"] == 0.01 and second_opt.defaults["betas"] == (0.9, 0.999)

    third = _args("--optimizer_type", "AdamW", "--optimizer_args", "weight_decay=0.25")
    _, third_args, third_opt = train_util.get_optimizer(third, [_param()])
    assert third_args == "weight_decay=0.25" and third_opt.defaults["weight_decay"] == 0.25
    assert third_opt.defaults["betas"] == (0.9, 0.999)


@pytest.mark.parametrize("first_type,leaked", [("SGDNesterov", "momentum"), ("Adafactor", "relative_step")])
def test_filled_in_defaults_do_not_leak_into_the_next_optimizer(first_type, leaked):
    _, first_args, _ = train_util.get_optimizer(_args("--optimizer_type", first_type, "--learning_rate", "1e-3"), [_param()])
    assert leaked in first_args  # the default is still filled in for its own optimizer
    _, second_args, second_opt = train_util.get_optimizer(_args("--optimizer_type", "AdamW"), [_param()])
    assert isinstance(second_opt, torch.optim.AdamW) and second_args == ""


def test_callers_dict_is_left_unchanged():
    given = {"weight_decay": 0.0}
    _, built_args, opt = train_util.get_optimizer(_args("--optimizer_type", "SGDNesterov"), [_param()], given)
    assert given == {"weight_decay": 0.0}
    assert opt.defaults["momentum"] == 0.9 and opt.defaults["nesterov"] is True and opt.defaults["weight_decay"] == 0.0
    assert built_args == "weight_decay=0.0,momentum=0.9"

    given = {"scale_parameter": False, "warmup_init": False}
    _, built_args, opt = train_util.get_optimizer(_args("--optimizer_type", "Adafactor", "--learning_rate", "1e-3"),
                                                  [_param()], given)
    assert given == {"scale_parameter": False, "warmup_init": False}
    assert opt.defaults["relative_step"] is True and "relative_step=True" in built_args


def test_given_kwargs_win_over_optimizer_args_as_before():
    """Unchanged semantics: a non-empty dict from the caller (train_util.prepare_optimizer) is used as given and
    --optimizer_args is not parsed again; an empty one lets get_optimizer parse --optimizer_args."""
    args = _args("--optimizer_type", "AdamW", "--optimizer_args", "weight_decay=0.7")
    _, built_args, opt = train_util.get_optimizer(args, [_param()], {"weight_decay": 0.2})
    assert opt.defaults["weight_decay"] == 0.2 and built_args == "weight_decay=0.2"
    _, built_args, opt = train_util.get_optimizer(args, [_param()], {})
    assert opt.defaults["weight_decay"] == 0.7 and built_args == "weight_decay=0.7"


def test_recipe_came_gets_exactly_the_given_kwargs(monkeypatch):
    """The current recipe's optimizer (config_anima29_const_bcoff.toml: LoraEasyCustomOptimizer.came.CAME, built by
    train_util.prepare_optimizer with its own dict): CAME.__init__ receives exactly those keyword arguments (state on
    the CPU here)."""
    came = pytest.importorskip("LoraEasyCustomOptimizer.came")
    received = []
    original_init = came.CAME.__init__

    def recording_init(self, params, *a, **kw):
        received.append(dict(kw))
        original_init(self, params, *a, **kw)

    monkeypatch.setattr(came.CAME, "__init__", recording_init)
    recipe = [
        "state_storage_device=cpu",  # the recipe has cuda; the test stays on the CPU
        "state_storage_dtype=float32",
        "weight_decay=0.01",
        "weight_decouple=True",
        "fixed_decay=False",
        "update_strategy=cautious",
        "clip_threshold=1.0",
        "eps1=1e-30",
        "eps2=1e-16",
        "betas=(0.9, 0.999, 0.9999)",
        "bias_correction=False",
        "compile_step=True",
        "group_shapes=True",
        "group_shapes_max_numel=4194304",
    ]
    args = _args("--optimizer_type", "LoraEasyCustomOptimizer.came.CAME", "--learning_rate", "2e-6",
                 "--optimizer_args", *recipe)
    kwargs = {}
    for item in recipe:  # what prepare_optimizer builds
        key, value = item.split("=")
        try:
            import ast

            value = ast.literal_eval(value)
        except ValueError:
            pass
        kwargs[key] = value
    snapshot = dict(kwargs)
    for given in (kwargs, None):  # prepare_optimizer's dict, and no dict (get_optimizer parses --optimizer_args)
        if given is None:
            name, built_args, opt = train_util.get_optimizer(args, [_param()])
        else:
            name, built_args, opt = train_util.get_optimizer(args, [_param()], given)
        assert name == "LoraEasyCustomOptimizer.came.CAME"
        assert built_args == ",".join(f"{k}={v}" for k, v in snapshot.items())
        assert received[-1] == dict(snapshot, lr=2e-6)
        assert opt.defaults["lr"] == 2e-6 and opt.defaults["betas"] == (0.9, 0.999, 0.9999)
    assert len(received) == 2
    assert kwargs == snapshot
