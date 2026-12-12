"""Network dataloader and optimizer arguments. No weights or GPU required."""
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch
from library import train_util
import train_network


def parse(*flags):
    return train_network.setup_parser().parse_args(list(flags))


def test_compile_options_reach_accelerate_only_on_request():
    with patch.object(train_util, "Accelerator") as acc:
        train_util.prepare_accelerator(parse("--dynamo_backend=eager"))
        assert acc.call_args.kwargs["dynamo_plugin"] is None
        train_util.prepare_accelerator(parse("--torch_compile"))
        plugin = acc.call_args.kwargs["dynamo_plugin"]
        assert plugin.to_dict()["backend"] == "inductor"
        assert plugin.dynamic and plugin.use_regional_compilation
        assert not plugin.fullgraph and plugin.mode == "default"
        train_util.prepare_accelerator(parse("--torch_compile", "--dynamo_backend=aot_eager"))
        assert acc.call_args.kwargs["dynamo_plugin"].to_dict()["backend"] == "aot_eager"
        train_util.prepare_accelerator(parse("--torch_compile", "--torch_compile_mode=reduce-overhead",
                                            "--torch_compile_fullgraph", "--torch_compile_static",
                                            "--torch_compile_disable_regional"))
        plugin = acc.call_args.kwargs["dynamo_plugin"]
        assert not plugin.dynamic and not plugin.use_regional_compilation
        assert plugin.fullgraph and plugin.mode == "reduce-overhead"


def test_invalid_compile_combination_fails_before_model_load():
    with pytest.raises(ValueError, match="inductor"):
        train_util.verify_training_args(parse("--torch_compile", "--dynamo_backend=eager",
                                             "--torch_compile_mode=max-autotune"))


@pytest.mark.parametrize("module", ["train_network", "train_textual_inversion",
                                    "sdxl_train_textual_inversion", "train_textual_inversion_XTI",
                                    "sdxl_train", "train_db", "moss_train", "anima_train_control_net_lllite"])
def test_loader_controls_shared_by_trainers(module):
    from importlib import import_module

    parser = import_module(module).setup_parser()
    controls = {action.dest for action in parser._actions}
    assert {"pin_memory", "pin_data_loader_memory", "non_blocking_data_transfer",
            "data_loader_prefetch_factor"} <= controls
    assert ("defer_loss_sync" in controls) == (module == "train_network")
    # No real worker is started here.
    args = SimpleNamespace(pin_memory=True, data_loader_prefetch_factor=3)
    loader = torch.utils.data.DataLoader([0], num_workers=2, **train_util.dataloader_transfer_kwargs(args, 2))
    assert loader.pin_memory and loader.prefetch_factor == 3
    assert train_util.dataloader_transfer_kwargs(SimpleNamespace(), 0) == {}


def test_zero_workers_never_uses_persistent_workers_or_prefetch():
    args = parse("--max_data_loader_n_workers=0", "--persistent_data_loader_workers")
    train_util.verify_training_args(args)
    assert not args.persistent_data_loader_workers
    assert not train_util.dataloader_persistent_workers(True, 0, refreshes_dataset=False)
    assert train_util.dataloader_prefetch_kwargs(args, 0) == {}
    loader = torch.utils.data.DataLoader([1, 2], num_workers=0, persistent_workers=args.persistent_data_loader_workers,
                                         **train_util.dataloader_prefetch_kwargs(args, 0))
    assert [int(row.item()) for row in loader] == [1, 2]


def test_network_flags_are_opt_in_and_reach_accelerate():
    args = parse()
    assert not args.non_blocking_data_transfer and args.data_loader_prefetch_factor is None
    assert train_util.dataloader_prefetch_kwargs(args, 1) == {}
    with patch.object(train_util, "Accelerator") as acc:
        train_util.prepare_accelerator(args)
        assert "dataloader_config" not in acc.call_args.kwargs
    for alias in ("--pin_memory", "--pin_data_loader_memory"):
        args = parse("--max_data_loader_n_workers=1", "--data_loader_prefetch_factor=3", alias,
                     "--non_blocking_data_transfer")
        train_util.verify_training_args(args)
        with patch.object(train_util, "Accelerator") as acc:
            train_util.prepare_accelerator(args)
            assert acc.call_args.kwargs["dataloader_config"].non_blocking is True
        loader = torch.utils.data.DataLoader([0], num_workers=1, **train_util.dataloader_prefetch_kwargs(args, 1))
        assert loader.prefetch_factor == 3


@pytest.mark.parametrize("flags, field", [
    (("--max_data_loader_n_workers=-1",), "max_data_loader_n_workers"),
    (("--max_data_loader_n_workers=0", "--data_loader_prefetch_factor=1"), "data_loader_prefetch_factor"),
    (("--data_loader_prefetch_factor=0",), "data_loader_prefetch_factor"),
    (("--non_blocking_data_transfer",), "pin_memory"),
])
def test_bad_dataloader_settings_fail_before_model_load(flags, field):
    with pytest.raises(ValueError, match=field):
        train_util.verify_training_args(parse(*flags))


def test_invalid_prefetch_in_native_toml():
    for value in (True, 1.5, "2"):
        with pytest.raises(ValueError, match="data_loader_prefetch_factor"):
            train_util.dataloader_prefetch_kwargs(SimpleNamespace(data_loader_prefetch_factor=value), 2)


@pytest.mark.parametrize("item, expected", [
    ("foo=left=right", ("foo", "left=right")),
    ("state_storage_device=cuda:0", ("state_storage_device", "cuda:0")),
    ("  compile_step = false", ("compile_step", False)),
    ("group_shapes=TRUE", ("group_shapes", True)),
    ("shape=(4, 5)", ("shape", (4, 5))),
    ("update_strategy='cautious'", ("update_strategy", "cautious")),
    ("run_id=001", ("run_id", "001")),
    ("flag='false'", ("flag", "false")),
])
def test_optimizer_and_scheduler_key_values(item, expected):
    assert train_util.parse_key_value_arg(item) == expected


@pytest.mark.parametrize("bad", ["", "not_a_pair", "=True", "  =abc", None])
def test_malformed_key_values(bad):
    with pytest.raises(ValueError, match="key=value"):
        train_util.parse_key_value_arg(bad)


def test_lowercase_false_is_not_truthy_in_adamw():
    args = parse("--optimizer_type=AdamW", "--optimizer_args", "amsgrad=false", "betas=(0.8, 0.95)")
    _, _, opt = train_util.get_optimizer(args, [torch.nn.Parameter(torch.ones(1))])
    assert opt.defaults["amsgrad"] is False
    assert opt.defaults["betas"] == (0.8, 0.95)


@pytest.mark.parametrize("kind", [
    "LoraEasyCustomOptimizer.came.CAME",
    "LoraEasyCustomOptimizer.schedulefree.ADOPTScheduleFree",
    "LoraEasyCustomOptimizer.schedulefree.FADOPTNesterovScheduleFree",
    "LoraEasyCustomOptimizer.radam_schedulefree.RAdamScheduleFree",
    "LoraEasyCustomOptimizer.adamw_schedulefree_plus.AdamWScheduleFreePlus",
    "AdamWScheduleFree",
])
def test_adapter_and_magnitude_resume_from_real_accelerate_state(kind, tmp_path, monkeypatch):
    """Two LR groups, two microbatches per update. No external model or training data."""
    from accelerate import Accelerator
    from pathlib import Path
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "custom_scheduler"))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    class Adapter(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.lokr_w1 = torch.nn.Parameter(torch.tensor([[.2, -.4], [.5, .7]]))
            self.lokr_w2 = torch.nn.Parameter(torch.tensor([[.4, .2], [-.7, -.1]]))
            self.dora_scale = torch.nn.Parameter(torch.tensor([[1.], [1.3], [.9], [.4]]))

        def forward(self):
            w = torch.eye(4) + torch.kron(self.lokr_w1, self.lokr_w2)
            return self.dora_scale * w / w.detach().norm(dim=1, keepdim=True)

    def run(resume):
        accelerator = Accelerator(cpu=True, gradient_accumulation_steps=2)
        args = parse("--optimizer_type", kind, "--learning_rate=0.015", "--save_every_n_steps=3")
        model = Adapter()
        groups = [{"params": [model.lokr_w1, model.lokr_w2], "lr": .015},
                  {"params": [model.dora_scale], "lr": .003}]
        _, _, opt = train_util.get_optimizer(args, groups)
        model, opt = accelerator.prepare(model, opt)
        if resume:
            args.resume = str(tmp_path)
            accelerator.load_state(args.resume)
        mode = train_util.OptimizerOutputMode(opt, args)
        for step in range(3 if resume else 0, 6):
            for micro in (0, 1):
                mode.train()
                with accelerator.accumulate(model):
                    loss = (model() - (step + micro + 1) / 10.).square().mean()
                    accelerator.backward(loss)
                    if accelerator.sync_gradients:
                        accelerator.clip_grad_norm_(model.parameters(), 1.)
                    train_util.step_optimizer(opt, accelerator, loss)
                    opt.zero_grad(set_to_none=True)
            mode.for_output(step + 1)
            if step == 2:
                accelerator.save_state(str(tmp_path))
        return model.state_dict()

    uninterrupted, resumed = run(False), run(True)
    for key, expected in uninterrupted.items():
        assert torch.isfinite(expected).all() and not torch.equal(expected, Adapter().state_dict()[key])
        torch.testing.assert_close(resumed[key], expected, rtol=0, atol=0)


def test_output_weights_do_not_swap_on_every_update():
    args = SimpleNamespace(optimizer_type="AdamWScheduleFree", resume="state", sample_at_first=False,
                              sample_every_n_steps=3, sample_every_n_epochs=None,
                              save_every_n_steps=5, save_every_n_epochs=2)
    opt = Mock()
    mode = train_util.OptimizerOutputMode(opt, args)
    for step in range(1, 6):
        mode.train()
        mode.for_output(step)
    mode.for_output(5, epoch=2)
    mode.train()
    mode.for_output(6, epoch=3, final=True)
    assert [call[0] for call in opt.method_calls] == ["train", "eval", "train", "eval", "train", "eval"]
    args.optimizer_type = "LoraEasyCustomOptimizer.came.CAME"
    opt = Mock()
    mode = train_util.OptimizerOutputMode(opt, args)
    mode.for_output(5)
    mode.train()
    mode.for_output(6, final=True)
    assert not opt.method_calls
