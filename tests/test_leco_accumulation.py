"""Exercise LECO accumulation with a real CPU Accelerate optimizer and no checkpoint."""
import argparse
import sys
from unittest.mock import Mock

import pytest
import torch
from accelerate import Accelerator
from accelerate.state import GradientState

from library import leco_train_util as leco


@pytest.mark.parametrize("script", ["train_leco", "sdxl_train_leco"])
@pytest.mark.parametrize("cli", [False, True])
def test_startup_allows_prompt_path_in_toml_and_preserves_cli_precedence(tmp_path, monkeypatch, script, cli):
    import importlib
    trainer = importlib.import_module(script)
    config = tmp_path / "config.toml"
    config.write_text('prompts_file = "file prompts.toml"\noutput_dir = "unused"\n', encoding="utf-8")
    argv = [script, "--config_file", str(config)]
    if cli:
        argv.extend(["--prompts_file", "cli prompts.toml"])
    monkeypatch.setattr(sys, "argv", argv)
    class Parsed(Exception):
        pass
    def stop(args):
        assert args.prompts_file == ("cli prompts.toml" if cli else "file prompts.toml")
        raise Parsed
    monkeypatch.setattr(trainer.train_util, "verify_training_args", stop)
    with pytest.raises(Parsed):
        trainer.main()


@pytest.mark.parametrize("script", ["train_leco", "sdxl_train_leco"])
def test_missing_prompt_fails_before_model_load(monkeypatch, script, capsys):
    import importlib
    trainer = importlib.import_module(script)
    monkeypatch.setattr(sys, "argv", [script, "--output_dir", "unused"])
    monkeypatch.setattr(trainer.train_util, "prepare_accelerator", Mock(side_effect=AssertionError("too late")))
    with pytest.raises(SystemExit):
        trainer.main()
    assert "prompts_file" in capsys.readouterr().err


def test_accumulated_gradient_equals_two_full_batches(monkeypatch):
    # LECO has no DataLoader. Do not inherit an earlier trainer's end-of-loader flag.
    monkeypatch.setattr(GradientState, "_shared_state", {})
    acc = Accelerator(cpu=True, gradient_accumulation_steps=2)
    model = torch.nn.Linear(1, 1, bias=False)
    model.weight.data.fill_(0)
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    scheduler = torch.optim.lr_scheduler.LambdaLR(opt, lambda _: 1.0)
    model, opt, scheduler = acc.prepare(model, opt, scheduler)
    for x, expected in zip((1.0, 3.0, 5.0, 7.0), (0.0, -0.2, -0.2, -0.8)):
        with acc.accumulate(model):
            loss = model(torch.tensor([[x]])).mean()
            leco.backward_and_step(acc, model, opt, scheduler, loss, max_grad_norm=0)
        assert model.weight.item() == pytest.approx(expected)
        assert (model.weight.grad is None) == acc.sync_gradients
    assert scheduler.scheduler.last_epoch == 2


@pytest.mark.parametrize("main", [False, True])
@pytest.mark.parametrize("last", [False, True])
def test_eval_weights_are_saved_only_by_primary_rank(main, last):
    calls = []
    acc = Mock(is_main_process=main)
    optimizer = Mock()
    optimizer.train.side_effect = lambda: calls.append("train")
    optimizer.eval.side_effect = lambda: calls.append("eval")
    args = argparse.Namespace(optimizer_type="DummyScheduleFree")
    def save():
        calls.append("write")
    with leco.evaluation_weights(acc, optimizer, args, last=last):
        if acc.is_main_process:
            save()
    assert calls == ["eval"] + (["write"] if main else []) + ([] if last else ["train"])
    acc.wait_for_everyone.assert_called()
