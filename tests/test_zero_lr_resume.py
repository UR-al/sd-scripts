"""Check the actual LR consumed by each optimizer step, including resumable 2-group schedules."""
import io
import pytest
import torch

from library.train_util import ZeroLRWarmupScheduler


def build(kind, tensor_lr=False):
    p, m = (torch.nn.Parameter(torch.ones(2)) for _ in range(2))
    rate = torch.tensor if tensor_lr else float
    opt = torch.optim.SGD([{"params": [p], "lr": rate(.2)}, {"params": [m], "lr": rate(.03)}])
    inner = (torch.optim.lr_scheduler.ExponentialLR(opt, gamma=.8) if kind == "exponential"
             else torch.optim.lr_scheduler.LambdaLR(opt, lambda step: .8 ** step))
    return opt, ZeroLRWarmupScheduler(opt, inner, warmup_steps=3)


@pytest.mark.parametrize("kind", ["exponential", "lambda"])
@pytest.mark.parametrize("tensor_lr", [False, True])
def test_zero_warmup_measures_actual_optimizer_steps(kind, tensor_lr):
    opt, sched = build(kind, tensor_lr)
    for i in range(7):
        # accelerate can advance _step_count on non-sync microbatches
        sched._step_count += 2
        for group, base in zip(opt.param_groups, [.2, .03]):
            assert isinstance(group["lr"], torch.Tensor) == tensor_lr
            assert float(group["lr"]) == pytest.approx(0. if i < 3 else base * .8 ** i)
        opt.step()
        sched.step()
    assert sched.last_epoch == sched.inner_scheduler.last_epoch == 7


@pytest.mark.parametrize("kind", ["exponential", "lambda"])
@pytest.mark.parametrize("cut", [0, 1, 3, 6])
def test_resume_uses_current_optimizer_and_exact_schedule(kind, cut):
    opt, sched = build(kind)
    for _ in range(cut):
        opt.step()
        sched.step()
    buffer = io.BytesIO()
    torch.save((opt.state_dict(), sched.state_dict()), buffer)
    buffer.seek(0)
    opt_state, sched_state = torch.load(buffer, weights_only=True, map_location="cpu")
    fresh, wrapper = build(kind)
    wrapper.load_state_dict(sched_state)
    fresh.load_state_dict(opt_state)
    assert wrapper.inner_scheduler.optimizer is fresh
    for _ in range(8):
        assert [g["lr"] for g in opt.param_groups] == [g["lr"] for g in fresh.param_groups]
        for o, s in [(opt, sched), (fresh, wrapper)]:
            o.step()
            s.step()
